"""Find the largest available artwork for a Magic card.

Scryfall supplies card data and the reference art. MTGPics often has much larger
art, but its numbering does not always match, so each hit is compared with the
Scryfall art before it is accepted.
"""
import io
import os
import re
import threading
import time
import unicodedata
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import requests
from PIL import Image, ImageFile

API = "https://api.scryfall.com"
MTGPICS = "https://www.mtgpics.com/pics/art/{set}/{num}.jpg"
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff")
MAX_PRINTS = 60
UB_MODES = ["allow", "only if no other art", "only if no other printing", "never"]  # art from Universes Beyond: Marvel, Final Fantasy, Fallout ...


def say(text):
    """Write to the console. If its output goes to a file, Windows may not know every character, e.g. of a signature."""
    try:
        print(text)
    except UnicodeEncodeError:
        print(text.encode("ascii", "replace").decode())


_session = requests.Session()
_session.headers.update({"User-Agent": "MTGPrintArt/1.0", "Accept": "*/*"})
_api_lock = threading.Lock()


def _api(path, **params):
    with _api_lock:
        for wait in (5, 15, 30, 0):
            time.sleep(0.12)  # Scryfall asks for 50-100 ms between requests
            r = _session.get(API + path, params=params, timeout=20)
            if r.status_code != 429 or not wait:
                break
            pause = r.headers.get("Retry-After", "")
            time.sleep(min(int(pause), 60) + 1 if pause.isdigit() else wait)  # too many requests, e.g. from a long list
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return r.json()


def _download(url, keep=None):
    """Load a picture. With `keep`, the unedited file is stored there and used again next time."""
    if keep and os.path.isfile(keep):
        return Image.open(keep).convert("RGB")
    r = _session.get(url, timeout=60)
    r.raise_for_status()
    image = Image.open(io.BytesIO(r.content)).convert("RGB")
    if keep:
        os.makedirs(os.path.dirname(keep), exist_ok=True)
        with open(keep + ".part", "wb") as f:
            f.write(r.content)
        os.replace(keep + ".part", keep)
    return image


def _remote_size(url):
    """Read only as much of the file as is needed to know its dimensions."""
    try:
        with _session.get(url, timeout=20, stream=True) as r:
            if r.status_code != 200 or not r.headers.get("content-type", "").startswith("image/"):
                return None
            parser = ImageFile.Parser()
            for chunk in r.iter_content(8192):
                parser.feed(chunk)
                if parser.image:
                    return parser.image.size
    except (requests.RequestException, OSError):
        pass
    return None


def same_artwork(a, b):
    """True if both images show the same picture, allowing for crop and scale."""
    def features(im):
        g = im.convert("L")
        g.thumbnail((700, 700))
        return cv2.SIFT_create(2000).detectAndCompute(np.asarray(g), None)

    ka, da = features(a)
    kb, db = features(b)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return False
    pairs = cv2.BFMatcher().knnMatch(da, db, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < 15:
        return False
    src = np.float32([ka[m.queryIdx].pt for m in good])
    dst = np.float32([kb[m.trainIdx].pt for m in good])
    _, inliers = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=6)
    return inliers is not None and int(inliers.sum()) >= 15


def cut_bars(im):
    """Cut off plain black or white bars, e.g. the credit line below some wallpapers. Returns (image, was cut)."""
    a = np.asarray(im.convert("L"))
    h, w = a.shape

    def bar(rows):
        """Height of a bar at the start of the rows. It must end abruptly; dark paint fades."""
        n = len(rows)
        for plain in (rows < 12, rows > 243):
            share = plain.mean(1)
            inside = share[:n // 4] >= 0.55  # credits may be written in the bar
            k = len(inside) if inside.all() else int(inside.argmin())
            if n * 0.012 <= k < n // 4 and share[:3].min() > 0.95 and share[k + 3:k + 8].max() < 0.35:
                return k + round(n * 0.027)  # the line or emblem on the edge of the bar goes too
        return 0

    top, bottom, left, right = bar(a), bar(a[::-1]), bar(a.T), bar(a.T[::-1])
    if not any((top, bottom, left, right)):
        return im, False
    return im.crop((left, top, w - right, h - bottom)), True


def resolve_name(name):
    card = _api("/cards/named", fuzzy=name)
    if card is None:  # also accept printed names in other languages
        hits = _api("/cards/search", q=f'lang:any "{name}"', unique="cards")
        card = hits["data"][0] if hits and hits.get("data") else None
    if card is None:
        raise ValueError(f"Scryfall does not know a card called '{name}'. Check the spelling.")
    return card


def list_prints(card, set_code, number):
    q = f'oracleid:{card["oracle_id"]}' if card.get("oracle_id") else f'!"{card["name"]}"'
    if set_code:
        q += f" set:{set_code}"
    if number:
        q += f' cn:"{number}"'
    res = _api("/cards/search", q=q, unique="prints", order="released")
    if not res or not res.get("data"):
        raise ValueError(f"No printing of '{card['name']}' matches set '{set_code}' number '{number}'.")
    return res["data"]


def is_beyond(card):
    """Scryfall marks every printing with art from another universe, also single cards in a Secret Lair."""
    return "universesbeyond" in (card.get("promo_types") or [])


def face_for(card, wanted):
    """The face (or whole card) that carries the picture."""
    if card.get("image_uris"):
        return card
    faces = [f for f in card.get("card_faces", []) if f.get("image_uris")]
    if not faces:
        return None
    return next((f for f in faces if wanted.lower() in f["name"].lower()), faces[0])


def _slug(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def list_images(folder):
    """All pictures in the folder and its subfolders."""
    return [os.path.join(root, f) for root, _, files in os.walk(folder)
            for f in files if f.lower().endswith(IMAGE_EXTS)]


def _local_images(folder, names, set_code="", number=""):
    """Pictures named like the card. If a printing is wanted, those named after it if there are any, and none named after another one."""
    keys = {_slug(n) for n in names}

    def matches(path):
        stem = re.sub(r"(?<=\)) *(MTGPics|Scryfall)$", "", _stem(path), flags=re.IGNORECASE)  # a copy from the download folder
        # Additions such as "(WOE)", "[artist]", "{210}", "-01" or "_x4" may follow the card name.
        bare = re.sub(r"\([^)]*\)|\[[^\]]*\]|\{[^}]*\}", " ", stem)
        bare = re.sub(r"([-_ ]+(x?\d{1,2}|x\d+))+\s*$", "", bare.rstrip())
        return _slug(stem) in keys or _slug(bare) in keys

    found = [(f, printing_in(f)) for f in list_images(folder) if matches(f)]
    wanted = set_code.lower(), number.lower()
    found = [(f, p) for f, p in found if not any(w and h and w != h for w, h in zip(wanted, p))]
    exact = [f for f, p in found if wanted[0] and p[0]]
    return exact or [f for f, _ in found]


def _stem(path):
    if path.startswith(("http://", "https://")):
        path = urllib.parse.unquote(urllib.parse.urlsplit(path).path)
    return os.path.splitext(os.path.basename(path))[0]


def printing_in(path):
    """(set, number) in the name of a picture: "Swamp [ISD] {258}", "Swamp (ISD 258)" like the downloads, or "Swamp (ISD)". Empty if not given."""
    m = re.search(r"\[(\w{2,6})\]\s*\{([^}]+)\}", _stem(path))
    if m:
        return m[1].lower(), m[2].strip().lower()
    for m in re.finditer(r"\((\w{2,6})(?:\s+([^\s()]*\d[^\s()]*))?\)", _stem(path)):
        if m[1].lower() in _known_sets():  # not "(copy 2)" or an artist
            return m[1].lower(), (m[2] or "").lower()
    return "", ""


def named_details(path):
    """Set, number and artist from a picture named like the finished cards: "Anger [LTC] {210} (Henry Peters).png"."""
    # Behind it a number may follow: ours ("-02"), or the one of an upload or a copy (" (1)").
    m = re.fullmatch(r".+?\s*\[([^\]]+)\]\s*\{([^}]+)\}\s*\((.+?)\)(\s*\(\d+\)|-\d+|_x4.*)*\s*", _stem(path))
    return {"set": m[1].strip().lower(), "num": m[2].strip(), "artist": m[3].strip()} if m else {}


_illustrations = {}


def same_illustration(path, info):
    """Whether a finished card has the artwork that was found, by Scryfall's number for each artwork. None: not known.
    Pictures can't tell: the Swamps ISD 258 and SOI 290 show the same graveyard, painted again years later."""
    done = named_details(path)
    if not done or info["set"] == "own":
        return None
    if (done["set"], done["num"].lower()) == (info["set"].lower(), info["num"].lower()):
        return True
    if not info["illustration"]:
        return None
    key = (done["set"], done["num"], info["name"])
    if key not in _illustrations:
        try:
            card = _api(f"/cards/{urllib.parse.quote(done['set'])}/{urllib.parse.quote(done['num'])}")
        except requests.RequestException:
            return None
        face = card and face_for(card, info["name"])
        _illustrations[key] = face and (face.get("illustration_id") or card.get("illustration_id"))
    return _illustrations[key] == info["illustration"] if _illustrations[key] else None


LIST_HEADERS = {"about", "deck", "commander", "companion", "sideboard", "maybeboard"}


def parse_list(text):
    """Cards of a list, one per line, as (name, set, number). Also reads deck exports, "1 Sol Ring (C21) 263 *F*",
    and names like those of the finished cards, "Swamp [ISD] {258}" with or without "(Artist)"."""
    cards = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "//")) or line.rstrip(":").lower() in LIST_HEADERS:
            continue
        line = re.sub(r"^\d{1,2}x?\s+", "", line)
        m = re.match(r"(.+?)\s+[(\[](\w{2,6})[)\]](?:\s*\{\s*([^{}]+?)\s*\}(?:\s*\(.*\))?(?:-\d+)?|\s+([^\s*{}]+))?(?:\s+\*.*)?$", line)
        card = (m[1], m[2], m[3] or m[4] or "") if m else (line, "", "")
        if card not in cards:
            cards.append(card)
    return cards


_sets = {}


def _known_sets():
    if not _sets:
        _sets.update({s["code"].lower(): s["name"].lower() for s in _api("/sets")["data"]})
    return _sets


def set_codes(text):
    """The sets meant by a text like "SLZ, The Zeta Set (SLZ), Secret Lair Drop", as (codes, parts Scryfall does not know)."""
    parts = [p.strip() for p in re.split(r"[,;\n]+", text) if p.strip()]
    if parts:
        _known_sets()
    codes, unknown = set(), []
    for part in parts:
        m = re.search(r"[(\[]\s*(\w{2,6})\s*[)\]]\s*$", part)
        key = (m[1] if m else part).lower()
        hits = [key] if key in _sets else [c for c, n in _sets.items() if n == key]
        codes.update(hits)
        if not hits:
            unknown.append(part)
    return codes, unknown


def find_art(name, set_code="", number="", own_image="", local_folder="", use_mtgpics=True, download_folder="", universes_beyond=UB_MODES[0],
             exclude_sets=""):
    """Return (PIL image, info dict, log text).

    universes_beyond, "only if no other art": first all other art on MTGPics, then Universes Beyond, then Scryfall's small pictures.
    "only if no other printing": rather a small picture from Scryfall, except for cards that exist only as Universes Beyond.
    "never": these cards stop with a message.
    exclude_sets: art from these sets is not used. A card that is in no other set stops with a message."""
    log = []
    name = name.strip()
    if not name:
        raise ValueError("Enter a card name.")
    card = resolve_name(name)
    prints = list_prints(card, set_code.strip().lower(), number.strip())
    codes, unknown = set_codes(exclude_sets)
    if unknown:
        log.append("exclude_sets: Scryfall knows no set " + ", ".join(f"'{u}'" for u in unknown))

    def allowed(p):
        return p["set"] not in codes

    def wanted(p):
        return allowed(p) and not (universes_beyond in UB_MODES[2:] and is_beyond(p))

    chosen = f"{set_code.strip().upper()} {number.strip()}".strip()
    if chosen and not any(map(wanted, prints)):
        every = list_prints(card, "", "")
        # Better a printing that meets all wishes, else at least one that is not left out.
        if any(map(wanted, every)) or (any(map(allowed, every)) and not any(map(allowed, prints))):
            log.append(f"{chosen} is {'Universes Beyond' if any(map(allowed, prints)) else 'left out'}: other printings are used instead")
            prints = every
    left = [p for p in prints if allowed(p)]
    if len(left) < len(prints):
        log.append(f"Left out: {len(prints) - len(left)} of {len(prints)} printings, exclude_sets "
                   + ", ".join(sorted({p["set"].upper() for p in prints if not allowed(p)})))
    prints = left or prints  # if nothing is left, an own picture still needs the card data

    entries = []
    for p in prints:
        face = face_for(p, name)
        if face:
            entries.append({
                "set": p["set"], "num": p["collector_number"], "set_name": p["set_name"],
                "artist": face.get("artist") or p.get("artist", ""),
                "illustration": face.get("illustration_id") or p.get("illustration_id") or p["id"],
                "crop": face["image_uris"]["art_crop"],
                "hires": bool(p.get("highres_image")),
                "beyond": is_beyond(p),
                "name": face["name"],
                "type_line": face.get("type_line") or p.get("type_line", ""),
                "flavor": face.get("flavor_text", ""),
            })
    if not entries:
        raise ValueError(f"Scryfall has no picture for '{card['name']}'.")
    log.append(f"{card['name']}: {len(entries)} printings, "
               f"{len({e['illustration'] for e in entries})} different artworks")

    others = [e for e in entries if not e["beyond"]]
    if universes_beyond != "allow" and len(others) < len(entries):
        log.append(f"Universes Beyond: {len(entries) - len(others)} of {len(entries)} printings, setting \"{universes_beyond}\"")

    def result(image, entry, source):
        image, cut = cut_bars(image)
        if cut:
            log.append("plain bar at the edge cut off")
        info = dict(entry, source=source, width=image.width, height=image.height)
        log.append(f"USED: {source} {image.width}x{image.height} | "
                   f"{entry['set'].upper()} #{entry['num']} | art by {entry['artist']}"
                   + (" | Universes Beyond" if entry.get("beyond") and not source.startswith(("own", "local")) else ""))
        return image, info, "\n".join(log)

    def kept(e, source):
        """File name in the download folder, e.g. "Sol Ring (C21 263) MTGPics.jpg"."""
        if not download_folder:
            return None
        name = re.sub(r'[<>:"/\\|?*]+', "_", f"{e['name']} ({e['set'].upper()} {e['num']}) {source}.jpg")
        return os.path.join(download_folder, name)

    # 1. The user's own picture always wins.
    def mine(path):
        """Data of an own picture. Its file name may say which printing it shows."""
        set_, num = printing_in(path)
        hits = [e for e in entries if e["set"] == set_ and num in ("", e["num"].lower())]
        entry = hits[0] if len(hits) == 1 else dict(entries[0], set="own", num="image", set_name="", artist="unknown (own picture)", illustration=None)
        return dict(entry, **named_details(path))

    own = own_image.strip().strip('"')
    if own:
        image = _download(own) if own.startswith(("http://", "https://")) else Image.open(own).convert("RGB")
        return result(image, mine(own), "own image")
    local = _local_images(local_folder, [name, card["name"], entries[0]["name"]], set_code.strip(), number.strip())
    if local:
        images = [(Image.open(f).convert("RGB"), f) for f in local]
        image, file = max(images, key=lambda i: i[0].width * i[0].height)
        return result(image, mine(file), "local folder")

    if not left:
        raise ValueError(f"'{card['name']}' exists only in the sets left out by exclude_sets. Remove the set there or use an own picture.")
    if universes_beyond == "never" and not others:
        raise ValueError(f"'{card['name']}' exists only as Universes Beyond{', apart from the sets left out' if codes else ''}. Set universes_beyond to \"{UB_MODES[2]}\" or use an own picture.")
    if universes_beyond in UB_MODES[2:]:
        entries = others or entries

    # 2. Large scans, biggest first, each checked against the Scryfall art.
    groups = [entries] if universes_beyond != UB_MODES[1] else [others, [e for e in entries if e["beyond"]]]
    for group in filter(None, groups if use_mtgpics else []):
        def probe(e):
            num = e["num"].zfill(3) if e["num"].isdigit() else e["num"]
            url = MTGPICS.format(set=e["set"], num=num)
            file = kept(e, "MTGPics")
            return e, url, Image.open(file).size if file and os.path.isfile(file) else _remote_size(url)

        with ThreadPoolExecutor(4) as pool:
            found = [x for x in pool.map(probe, group[:MAX_PRINTS]) if x[2]]
        found.sort(key=lambda x: x[2][0] * x[2][1], reverse=True)
        log.append(f"MTGPics: {len(found)} candidates" + (" from Universes Beyond" if len(groups) > 1 and group[0]["beyond"] else ""))
        for e, url, size in found:
            if size[0] < 700:
                break
            try:
                image = _download(url, kept(e, "MTGPics"))
                ref = _download(e["crop"], kept(e, "Scryfall"))
            except (requests.RequestException, OSError) as err:
                log.append(f"  skipped {url}: {err}")
                continue
            if same_artwork(image, ref):
                return result(image, e, "MTGPics")
            log.append(f"  rejected {url} {size[0]}x{size[1]}: not the same artwork")

    # 3. Scryfall's own crop. Prefer a good scan; entries are newest first.
    unique = {}
    for e in entries if universes_beyond == "allow" else others or entries:
        if e["illustration"] not in unique or (e["hires"] and not unique[e["illustration"]]["hires"]):
            unique[e["illustration"]] = e
    e = next((x for x in unique.values() if x["hires"]), next(iter(unique.values())))
    image = _download(e["crop"], kept(e, "Scryfall"))
    dx, dy = round(image.width * 0.012), round(image.height * 0.012)  # cut frame remnants
    return result(image.crop((dx, dy, image.width - dx, image.height - dy)), e, "Scryfall")
