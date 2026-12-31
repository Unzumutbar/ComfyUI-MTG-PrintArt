"""Choose between drafts, check finished cards, repair a spot, and styles for finished pictures."""
import json
import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from aiohttp import web
from PIL import Image, ImageDraw, ImageFont, ImageOps
from PIL.PngImagePlugin import PngInfo

import comfy.model_management
import comfy.utils
import folder_paths
import nodes
from comfy_execution.graph_utils import ExecutionBlocker
from comfy_extras.nodes_controlnet import ControlNetInpaintingAliMamaApply
from server import PromptServer

from . import (CATEGORY, DEFAULT_LLM, FILE_PARTS, PICTURE_TYPES, bland_bottom, copied_parts, doubled, download_folder, finished_cards, flaw_score,
               next_to, post_job, post_pictures, safe_name, to_pil, to_tensor, upscale_to)
from .finder import resolve_name
from .highlight import COLORS, color_name, highlight, parse_colors, pick_hue, small, to_lab
from .lines import AMOUNTS, remove_lines
from .oil import black_oil
from .marks import AVOID, FILL, Detector
from .styles import ink, match, parchment, sharpen, two_tone

SHARPEN = {"off": 0.0, "light": 0.5, "strong": 1.0}
NAMES = {}


def node(title):
    def add(cls):
        NAMES[cls.__name__] = (cls, title)
        cls.CATEGORY = CATEGORY
        cls.FUNCTION = "run"
        return cls
    return add


# --- Choose first, then upscale -------------------------------------------------------------------

def drafts_folder():
    return os.path.join(folder_paths.get_output_directory(), "MTG_drafts")


def draft_path(name):
    """Folder of a draft. Only plain names, so that no request can reach other folders."""
    path = os.path.join(drafts_folder(), name)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or not os.path.isfile(os.path.join(path, "draft.json")):
        raise ValueError(f"The draft '{name}' does not exist any more.")
    return path


def read_draft(name):
    with open(os.path.join(draft_path(name), "draft.json"), encoding="utf8") as f:
        return json.load(f)


def write_draft(name, draft):
    path = os.path.join(drafts_folder(), name, "draft.json")
    with open(path + ".tmp", "w", encoding="utf8") as f:
        json.dump(draft, f)
    os.replace(path + ".tmp", path)


def finishing_job(prompt, node_id, name, pick):
    """The part of the workflow after the choice. Everything before it is replaced by the stored draft."""
    def linked(v):
        return isinstance(v, list) and len(v) == 2 and str(v[0]) in prompt

    def sources(key, seen):
        for v in prompt[key]["inputs"].values():
            if linked(v) and v[0] not in seen:
                seen.add(v[0])
                sources(v[0], seen)
        return seen

    after = {key for key in prompt if node_id in sources(key, set())}
    ports = ["image", "art", "layout", "card_info", "file_name"]
    given = {tuple(prompt[node_id]["inputs"][p]): i for i, p in enumerate(ports)}
    job = {node_id: {"class_type": "MTGOpenDraft", "inputs": {"draft": name, "pick": pick}}}

    def add(key):
        if key in job:
            return
        inputs = dict(prompt[key]["inputs"])
        job[key] = {"class_type": prompt[key]["class_type"], "inputs": inputs}
        for k, v in inputs.items():
            if linked(v):
                if key in after and tuple(v) in given:
                    inputs[k] = v = [node_id, given[tuple(v)]]
                add(v[0])

    for key in after:
        if getattr(nodes.NODE_CLASS_MAPPINGS.get(prompt[key]["class_type"]), "OUTPUT_NODE", False):
            add(key)
    return job


@node("MTG Choose a Version")
class MTGChooseVersion:
    """One version goes straight on. Several are kept as drafts, and the one that is clicked gets upscaled and saved."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "art": ("IMAGE",),
            "layout": ("MTG_LAYOUT",),
            "card_info": ("STRING", {"forceInput": True}),
            "file_name": ("STRING", {"forceInput": True}),
        }, "hidden": {"prompt": "PROMPT", "node_id": "UNIQUE_ID", "workflow": "EXTRA_PNGINFO"}}

    RETURN_TYPES = ("IMAGE", "IMAGE", "MTG_LAYOUT", "STRING", "STRING")
    RETURN_NAMES = ("image", "art", "layout", "card_info", "file_name")

    def run(self, image, art, layout, card_info, file_name, prompt=None, node_id=None, workflow=None):
        if len(image) == 1:
            return image, art, layout, card_info, file_name
        name = time.strftime("%Y%m%d-%H%M%S-") + safe_name(file_name)[:60]
        path = os.path.join(drafts_folder(), name)
        os.makedirs(path)
        files = []
        for n in range(len(image)):
            files.append(f"{file_name}_x4_v{n + 1}.png")  # this pattern counts as "already exists" for card lists
            to_pil(image[n:n + 1]).save(os.path.join(path, files[-1]), compress_level=4)
        to_pil(art).save(os.path.join(path, "art.png"), compress_level=4)
        clean = {k: {"class_type": n["class_type"], "inputs": {i: v for i, v in n["inputs"].items() if is_plain(v)}}
                 for k, n in prompt.items()}
        write_draft(name, {"title": json.loads(card_info)["name"], "files": files, "picked": [], "layout": layout, "card_info": card_info,
                           "file_name": file_name, "prompt": clean, "node_id": node_id, "workflow": workflow or {}})
        print(f"[MTG Print Art] {len(files)} versions to choose from: {path}")
        stop = ExecutionBlocker(None)
        return {"ui": {"draft": [name]}, "result": (stop,) * 5}


def is_plain(value):
    try:
        json.dumps(value)
        return True
    except TypeError:
        return False


@node("MTG Open Draft")
class MTGOpenDraft:
    """Used by the job that a click on a version starts."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"draft": ("STRING", {"default": ""}), "pick": ("INT", {"default": 1, "min": 1, "max": 16})}}

    @classmethod
    def IS_CHANGED(cls, **_):
        return float("nan")  # choosing the same version again saves it again

    RETURN_TYPES = MTGChooseVersion.RETURN_TYPES
    RETURN_NAMES = MTGChooseVersion.RETURN_NAMES

    def run(self, draft, pick):
        d, path = read_draft(draft), draft_path(draft)
        image, art = (to_tensor(Image.open(os.path.join(path, f))) for f in (d["files"][pick - 1], "art.png"))
        return image, art, d["layout"], d["card_info"], d["file_name"]


# --- Check finished cards --------------------------------------------------------------------------

def letters(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())


def art_files(name):
    """Source pictures whose file name fits the card."""
    root, key, found = folder_paths.get_input_directory(), letters(name), []
    for folder in (download_folder(), os.path.join(root, "mtg_art"), root):
        if os.path.isdir(folder):
            for f in os.listdir(folder):
                # "tam3.jpg" is a candidate for "Tam, the Possibility". Whether it really is the art is checked in the picture.
                plain = letters(re.sub(r"\s*\(.*", "", os.path.splitext(f)[0])).rstrip("0123456789")
                if f.lower().endswith(PICTURE_TYPES) and "_x4" not in f and len(plain) > 2 and (plain.startswith(key) or key.startswith(plain)):
                    found.append(os.path.join(folder, f))
    return found


def find_rect(card, art):
    """Where the art lies in the finished card, as fractions, or None."""
    def features(im, size):
        g = im.convert("L")
        g.thumbnail((size, size))
        g = np.asarray(g)
        return g, *cv2.SIFT_create(2500).detectAndCompute(g, None)

    (ga, ka, da), (gc, kc, dc) = features(art, 700), features(card, 1100)
    if da is None or dc is None or len(ka) < 8 or len(kc) < 8:
        return None
    good = [p[0] for p in cv2.BFMatcher().knnMatch(da, dc, k=2) if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < 20:
        return None
    move, inliers = cv2.estimateAffinePartial2D(np.float32([ka[m.queryIdx].pt for m in good]),
                                                np.float32([kc[m.trainIdx].pt for m in good]), ransacReprojThreshold=4)
    if move is None or inliers.sum() < 20 or abs(move[0, 1]) > 0.02 * abs(move[0, 0]):
        return None
    h, w = ga.shape
    x0, y0 = move[:, 2]
    x1, y1 = move @ np.array([w, h, 1])
    x0, x1 = (float(np.clip(v / gc.shape[1], 0, 1)) for v in (x0, x1))
    y0, y1 = (float(np.clip(v / gc.shape[0], 0, 1)) for v in (y0, y1))
    return (x0, y0, x1 - x0, y1 - y0) if x1 - x0 > 0.3 and y1 - y0 > 0.15 else None


def empty_edge(im):
    """Name of an edge with a wide strip without any drawing, or None. Black is reported by bland_bottom."""
    g = np.asarray(im.convert("L").resize((384, 512), Image.BOX), np.float32)
    for name, a in (("top", g), ("bottom", g[::-1]), ("left", g.T), ("right", g.T[::-1])):
        strip = a[:round(0.07 * len(a))]
        if strip.mean() > 25 and strip.std() < 3:
            return name
    return None


def check_card(path):
    """(problems, True if the original art is known) of one finished card."""
    card = Image.open(path)
    info = dict(card.info)
    card = card.convert("RGB")
    card.thumbnail((1152, 1536), Image.LANCZOS)
    rect = None
    if "Layout" in info:
        rect = tuple(json.loads(info["Layout"])["rect"])
    else:
        name = info.get("Title") or FILE_PARTS.fullmatch(os.path.splitext(os.path.basename(path))[0])["name"]
        for file in art_files(name):
            try:
                rect = find_rect(card, Image.open(file).convert("RGB"))
            except OSError:
                continue
            if rect and rect[2] * rect[3] < 0.97:
                break
            rect = None
    problems = []
    if side := empty_edge(card):
        problems.append(f"empty strip ({side})")
    if bland_bottom(card):
        problems.append("dark, empty bottom")
    if rect:
        if doubled(card, rect):
            problems.append("art painted twice")
        elif copied_parts(card, rect):
            problems.append("parts painted again")
        if not problems and flaw_score(card, rect) >= 0.75:
            problems.append("hard line or frame")
    return problems, rect is not None


@node("MTG Check Finished Cards")
class MTGCheckCards:
    """Look through finished cards for copied parts, empty strips, dark bottoms and hard lines."""

    VERSION = 1  # raise it when the checks change, then all cards are checked again

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "folder": ("STRING", {"default": "MTG", "tooltip": "Inside the output folder, or a full path."}),
            "subfolders": ("BOOLEAN", {"default": True, "tooltip": "Also look in subfolders like _done. Folders ending in _test are left out."}),
            "ask_ollama": ("BOOLEAN", {"default": False, "tooltip":
                           "Also let the vision model judge whether the bottom looks like another picture. Some seconds more per card."}),
            "ollama_model": ("STRING", {"default": DEFAULT_LLM}),
            "ollama_url": ("STRING", {"default": "http://127.0.0.1:11434"}),
        }}

    @classmethod
    def IS_CHANGED(cls, **_):
        return float("nan")

    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("pictures", "report", "card_list")
    OUTPUT_NODE = True

    def run(self, folder, subfolders, ask_ollama, ollama_model, ollama_url):
        root = os.path.join(folder_paths.get_output_directory(), folder.strip().strip('"'))
        if not os.path.isdir(root):
            raise ValueError(f"The folder '{root}' does not exist.")
        files = []
        for path, folders, names in os.walk(root):
            folders[:] = sorted(d for d in folders if subfolders and not d.lower().endswith("_test"))
            files += [os.path.join(path, n) for n in sorted(names) if n.lower().endswith(PICTURE_TYPES)]
        if not files:
            raise ValueError(f"There are no pictures in '{root}'.")

        store = os.path.join(folder_paths.get_user_directory(), "mtg_check.json")
        try:
            with open(store, encoding="utf8") as f:
                known = json.load(f)
        except (OSError, ValueError):
            known = {}
        key = lambda f: f"{self.VERSION}|{f}|{os.path.getmtime(f)}"
        todo = [f for f in files if key(f) not in known]
        bar = comfy.utils.ProgressBar(len(todo) + 1)

        def work(file):
            comfy.model_management.throw_exception_if_processing_interrupted()
            try:
                result = check_card(file)
            except (OSError, ValueError, cv2.error) as e:
                result = [f"could not be read: {e}"[:80]], False
            bar.update(1)
            return result

        with ThreadPoolExecutor(4) as pool:
            for file, (problems, located) in zip(todo, pool.map(work, todo)):
                known[key(file)] = {"problems": problems, "located": located}
        if ask_ollama:
            open_cards = [f for f in files if "cut" not in known[key(f)]]
            if open_cards:
                with Detector(ollama_model, ollama_url) as detector:
                    for file in open_cards:
                        comfy.model_management.throw_exception_if_processing_interrupted()
                        im = Image.open(file).convert("RGB")
                        im.thumbnail((1152, 1536), Image.LANCZOS)
                        known[key(file)]["cut"] = detector.hard_cut(im)
        with open(store, "w", encoding="utf8") as f:
            json.dump(known, f)

        bad = []
        for file in files:
            entry = known[key(file)]
            problems = entry["problems"] + (["bottom looks like another picture"] if ask_ollama and entry.get("cut") else [])
            if problems:
                bad.append((file, problems))
        lines, again, own = [], [], []
        for file, problems in bad:
            lines.append(f"{os.path.relpath(file, root)}: {', '.join(problems)}")
            info = Image.open(file).info
            title, source = info.get("Title"), info.get("Source", "")
            if m := re.fullmatch(r"(?:MTGPics|Scryfall) (\w+) #(\S+)", source):
                again.append(f"{title} ({m[1]}) {m[2]}")
            elif title and source.startswith("local folder"):
                again.append(title)
            else:
                own.append(os.path.basename(file))
        again = list(dict.fromkeys(again))
        blind = sum(not known[key(f)]["located"] for f in files)
        report = f"{len(files)} cards checked, {len(bad)} look suspicious.\n"
        if blind:
            report += f"For {blind} of them the original art was not found, so copied parts could not be checked there.\n"
        report += "\n" + "\n".join(lines)
        if own:
            report += "\n\nMade from your own picture, so not in the card list:\n" + "\n".join(own)
        print("[MTG Print Art] " + report)
        return {"ui": {"text": ["\n".join(again)]}, "result": (contact_sheets(bad), report, "\n".join(again))}


def contact_sheets(bad, columns=4, rows=2):
    """Pages with the suspicious cards and what is wrong with them."""
    w, h, line = 420, 560, 64
    pages = []
    for start in range(0, max(len(bad), 1), columns * rows):
        page = Image.new("RGB", (columns * (w + 10), rows * (h + line + 10)), (28, 28, 32))
        d = ImageDraw.Draw(page)
        for i, (file, problems) in enumerate(bad[start:start + columns * rows]):
            x, y = i % columns * (w + 10) + 5, i // columns * (h + line + 10) + 5
            im = ImageOps.contain(Image.open(file).convert("RGB"), (w, h))
            page.paste(im, (x, y))
            d.text((x, y + h + 4), os.path.basename(file)[:42], font=ImageFont.load_default(19), fill="white")
            d.text((x, y + h + 30), ", ".join(problems)[:44], font=ImageFont.load_default(19), fill=(255, 170, 80))
        if not bad:
            d.text((40, 40), "Nothing suspicious found.", font=ImageFont.load_default(40), fill="white")
        pages.append(to_tensor(page))
    return torch.cat(pages)


# --- Repair one spot -------------------------------------------------------------------------------

def picture_file(text):
    lines = [t for t in text.splitlines() if t.strip()]
    if len(lines) != 1:
        raise ValueError("Enter one picture.")
    return post_pictures(lines[0])[0]


def paint_mask(strokes, w, h):
    """The brush strokes from the browser as mask. Positions and radius are fractions of the picture width."""
    mask = np.zeros((h, w), np.uint8)
    for s in json.loads(strokes or "[]"):
        points = [(round(x * w), round(y * w)) for x, y in s["p"]]
        r = max(round(s["r"] * w), 1)
        for a, b in zip(points, points[1:] or points):
            cv2.line(mask, a, b, 255, 2 * r)
        for p in points:
            cv2.circle(mask, p, r, 255, -1)
    return mask


@node("1. MTG Picture to Repair")
class MTGRepairPicture:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "picture": ("STRING", {"default": "", "placeholder": "Card name (its newest picture), file name or full path", "tooltip":
                        "Or drop a picture on this node. Then paint over the spot."}),
            "strokes": ("STRING", {"default": "[]"}),
        }}

    @classmethod
    def IS_CHANGED(cls, picture, strokes):
        try:
            file = picture_file(picture)
            return f"{file} {os.path.getmtime(file)} {strokes}"
        except ValueError:
            return float("nan")

    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("image", "mask", "picture_info")

    def run(self, picture, strokes):
        file = picture_file(picture)
        im = Image.open(file)
        info = {"file": file, "dpi": round(float(im.info.get("dpi", (300, 300))[0])) or 300,
                "text": {k: str(im.info[k]) for k in ("Title", "Author", "Copyright", "Source", "Layout") if k in im.info}}
        im = ImageOps.exif_transpose(im).convert("RGB")
        mask = paint_mask(strokes, *im.size)
        if not mask.any():
            raise ValueError("Paint over the spot that should be repaired first.")
        return to_tensor(im), torch.from_numpy(mask.astype(np.float32) / 255)[None], json.dumps(info)


@node("2. MTG Repair Spot")
class MTGRepairSpot:
    """Repaint only the marked spots. Everything else stays exactly as it was."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "mask": ("MASK",),
            "model": ("MODEL",),
            "clip": ("CLIP",),
            "vae": ("VAE",),
            "control_net": ("CONTROL_NET",),
            "upscale_model": ("UPSCALE_MODEL",),
            "what_should_be_there": ("STRING", {"default": "", "multiline": True, "placeholder":
                                     "Empty = remove it and continue the surroundings.\nOr for example: a hand with five fingers holding a staff"}),
            "seed": ("INT", {"default": 1, "min": 0, "max": 2**32 - 1, "control_after_generate": True}),
            "steps": ("INT", {"default": 4, "min": 1, "max": 50}),
            "cfg": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 10.0, "step": 0.1}),
        }}

    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("image", "before_after")

    def run(self, image, mask, model, clip, vae, control_net, upscale_model, what_should_be_there, seed, steps, cfg):
        wish = what_should_be_there.strip()
        text = (f"{wish}. Part of a larger fantasy painting, with the same brushwork, colors, light and texture as its surroundings, "
                "clean and finished.") if wish else FILL
        encode = nodes.CLIPTextEncode()
        positive = encode.encode(clip, text)[0]
        negative = encode.encode(clip, "text, signature, watermark, frame, blurry, deformed" if wish else AVOID)[0]
        im = np.asarray(to_pil(image), np.float32).copy()
        before = im.copy()
        marked = (mask[0].cpu().numpy() > 0.5).astype(np.uint8)
        h, w = marked.shape
        # Spots close to each other are painted together.
        near = cv2.dilate(cv2.resize(marked, (w // 8, h // 8), interpolation=cv2.INTER_AREA) | cv2.resize(
            marked, (w // 8, h // 8), interpolation=cv2.INTER_NEAREST), np.ones((25, 25), np.uint8))
        count, labels = cv2.connectedComponents(near)
        views = []
        for n in range(1, count):
            spot = marked * (cv2.resize((labels == n).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST))
            ys, xs = np.nonzero(spot)
            if not len(ys):
                continue
            x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            # A square with enough surroundings, so that the model sees what it has to continue.
            side = int(min(max(max(x1 - x0, y1 - y0) * 2.4, 0.3 * w), w, h))
            x = int(np.clip((x0 + x1) / 2 - side / 2, 0, w - side))
            y = int(np.clip((y0 + y1) / 2 - side / 2, 0, h - side))
            work = 1024
            part = (slice(y, y + side), slice(x, x + side))
            grown = cv2.dilate(spot[part], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * (side // 80) + 1,) * 2))
            pixels = torch.from_numpy(cv2.resize(im[part], (work, work), interpolation=cv2.INTER_AREA) / 255)[None]
            m = torch.from_numpy((cv2.resize(grown.astype(np.float32), (work, work), interpolation=cv2.INTER_AREA) > 0.3).astype(np.float32))[None]
            cond = ControlNetInpaintingAliMamaApply.execute(positive, negative, control_net, vae, pixels, m, 1.0, 0.0, 1.0)
            latent = {"samples": vae.encode(pixels), "noise_mask": m[:, None]}
            out = nodes.common_ksampler(model, (seed + n - 1) % 2**32, steps, cfg, "euler", "simple", cond[0], cond[1], latent)[0]
            px = vae.decode(out["samples"])
            px = px.reshape(-1, *px.shape[-3:]).cpu().float()
            new = upscale_to(upscale_model, px, side, side)
            alpha = cv2.GaussianBlur(cv2.dilate(spot[part], np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), max(side / 260, 1.5))[..., None]
            im[part] = im[part] * (1 - alpha) + new * alpha
            views.append(np.concatenate([cv2.resize(v[part], (768, 768), interpolation=cv2.INTER_AREA) for v in (before, im)], 1))
        print(f"[MTG Print Art] repaired {len(views)} spot(s)" + (f": {wish}" if wish else ""))
        return (torch.from_numpy(im.clip(0, 255) / 255)[None],
                torch.from_numpy(np.stack(views).clip(0, 255) / 255))


@node("3. MTG Save Repaired")
class MTGSaveRepaired:
    """Saves next to the original under the next free number. The original stays."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",), "picture_info": ("STRING", {"forceInput": True})}}

    RETURN_TYPES = ()
    OUTPUT_NODE = True

    def run(self, image, picture_info):
        info, output = json.loads(picture_info), folder_paths.get_output_directory()
        folder, name = os.path.split(info["file"])
        inside = os.path.normcase(os.path.abspath(folder)).startswith(os.path.normcase(os.path.abspath(output)))
        folder = folder if inside else os.path.join(output, "MTG")
        os.makedirs(folder, exist_ok=True)
        file = next_to(folder, name)
        text = PngInfo()
        for key, value in info["text"].items():
            text.add_itxt(key, value)
        to_pil(image).save(os.path.join(folder, file), dpi=(info["dpi"],) * 2, compress_level=4, pnginfo=text)
        print(f"[MTG Print Art] saved {os.path.join(folder, file)}")
        return {"ui": {"images": [{"filename": file, "subfolder": os.path.relpath(folder, output), "type": "output"}]}}


# --- Styles for finished pictures ------------------------------------------------------------------

MANA = {"W": "gold", "U": "blue", "B": "purple", "R": "red", "G": "green"}


def card_colors(picture_info):
    """Color names for the mana colors of the card, empty for colorless cards."""
    info = json.loads(picture_info)
    name = info["text"].get("Title") or FILE_PARTS.fullmatch(os.path.splitext(os.path.basename(info["file"]))[0])["name"].replace("_", " ")
    card = resolve_name(name)
    mana = card.get("colors") or (card.get("card_faces") or [{}])[0].get("colors") or card.get("color_identity") or []
    return card["name"], [MANA[m] for m in mana if m in MANA]


@node("2. MTG Style")
class MTGPostStyle:
    STYLES = ["highlight color", "black oil", "two-tone", "ink drawing", "parchment", "match reference", "none"]

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "style": (cls.STYLES, {"tooltip": "none: only sharpen."}),
            "color": ("STRING", {"default": "", "placeholder": "empty = automatic, card = mana color, or red, gold ...", "tooltip":
                      "For highlight color, black oil and two-tone. Empty: chosen for each picture. card: the mana color of the card. Otherwise "
                      + ", ".join(COLORS) + ", a code like #c01020 or a hue from 0 to 360. Several are possible: blue, orange"}),
            "reference": ("STRING", {"default": "", "placeholder": "for match reference: card name or file", "tooltip":
                          "All pictures take over the color mood of this one."}),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 1.0, "step": 0.05, "tooltip":
                         "Below 1 the original shows through. For match reference, 0.6 to 0.8 is often enough."}),
            "sharpen": (list(SHARPEN), {"tooltip": "For art that looks muddy. Done before the style."}),
            "color_range": ("INT", {"default": 20, "min": 5, "max": 90, "tooltip":
                            "For highlight color and black oil: how far neighboring colors are kept too. 20: red without orange. 35: red to orange."}),
            "ignore_pale": ("FLOAT", {"default": 0.06, "min": 0.0, "max": 0.3, "step": 0.01, "tooltip":
                            "For highlight color and black oil: colors paler than this are not kept. Raise it to lose skin tones."}),
            "color_strength": ("FLOAT", {"default": 1.15, "min": 0.5, "max": 2.0, "step": 0.05, "tooltip": "For highlight color and black oil."}),
            "gray_contrast": ("FLOAT", {"default": 1.1, "min": 0.7, "max": 1.6, "step": 0.05, "tooltip": "For highlight color."}),
        }, "optional": {
            "picture_info": ("STRING", {"forceInput": True, "tooltip": "Needed for the color 'card'."}),
            "oil_thickness": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip":
                              "For black oil. 0.2: a thin wet film, every detail is visible. 1: detail drowns and the oil runs down everywhere."}),
        }}

    @classmethod
    def IS_CHANGED(cls, style="", reference="", **_):
        if style == "match reference":
            try:
                file = picture_file(reference)
                return f"{file} {os.path.getmtime(file)}"
            except ValueError:
                return float("nan")
        return ""

    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("image", "label", "log")

    def run(self, image, style, color, reference, strength, sharpen, color_range, ignore_pale, color_strength, gray_contrast, picture_info=None, oil_thickness=0.5):
        rgb = image[0, ..., :3].cpu().float().numpy()
        log, label = [], []
        if SHARPEN[sharpen]:
            rgb = globals()["sharpen"](rgb, SHARPEN[sharpen])
            log.append(f"Sharpened ({sharpen}).")
            label = ["sharp"] if style == "none" else []
        from_card = color.strip().lower() == "card" and style in ("highlight color", "black oil", "two-tone")
        if from_card:
            if not picture_info:
                raise ValueError("For the color 'card', connect picture_info.")
            name, found = card_colors(picture_info)
            log.append(f"{name}: " + (", ".join(found) if found else "colorless, so the color is chosen automatically") + ".")
            # Leaves and vines are closer to lime than to pure green.
            color = ", ".join("green, lime" if c == "green" and style != "two-tone" else c for c in found)

        if style in ("highlight color", "black oil"):
            def look(color):
                pale = max(ignore_pale, 0.001)
                if style == "black oil":
                    return black_oil(rgb, color, color_range, pale, color_strength, oil_thickness)
                return highlight(rgb, color, color_range, pale, color_strength, gray_contrast)
            out, colors, kept = look(color)
            if from_card and color and kept < 0.0005:
                log.append(f"There is almost no {' or '.join(found)} in this picture, so the color is chosen automatically.")
                out, colors, kept = look("")
                color = ""
            names = found if from_card and color else list(dict.fromkeys(n for n, _ in colors))
            if names:
                log.append(f"Kept {', '.join(names)}{' (the card color)' if from_card and color else '' if color.strip() else ' (chosen automatically)'} in {kept:.2%} of the picture.")
                if kept < 0.0005:
                    log.append("That is almost nothing: try a lower ignore_pale (0.02) for pale shades, or another color.")
            else:
                log.append("No color found, " + ("everything is covered in oil." if style == "black oil" else "the picture is plain grayscale."))
            rgb = rgb * (1 - strength) + out * strength
            label = ["oil", *names] if style == "black oil" else names or ["gray"]
        elif style == "two-tone":
            colors = parse_colors(color)
            if not colors:
                hue = pick_hue(to_lab(small(rgb)), 26, 0.06)
                colors = [(color_name(hue), hue)] if hue is not None else [("blue", 255.0)]
            rgb = two_tone(rgb, colors[:2], strength)
            names = list(dict.fromkeys(n for n, _ in colors[:2]))
            log.append("Two-tone: " + ", ".join(names) + ".")
            label = ["twotone", *names]
        elif style == "ink drawing":
            rgb, label = ink(rgb, strength), ["ink"]
            log.append("Ink drawing.")
        elif style == "parchment":
            rgb, label = parchment(rgb, strength), ["parchment"]
            log.append("Parchment.")
        elif style == "match reference":
            file = picture_file(reference)
            ref = Image.open(file).convert("RGB")
            ref.thumbnail((900, 1200), Image.BOX)
            rgb, label = match(rgb, np.asarray(ref, np.float32) / 255, strength), ["matched"]
            log.append(f"Colors matched to {os.path.basename(file)}.")
        text = " ".join(log) or "Nothing changed: choose a style or sharpen."
        print("[MTG Print Art] " + text)
        return torch.from_numpy(rgb.astype(np.float32).clip(0, 1))[None], "_".join(label) or "copy", text


@node("2. MTG Remove Lines")
class MTGRemoveLines:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "amount": (list(AMOUNTS), {"tooltip": "strong: also removes the darkest lines. normal: gentler, if parts of the drawing get lost."}),
            "direction": (["horizontal", "vertical"], {"tooltip": "How the lines run."}),
            "line_spacing": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 40.0, "step": 0.5, "tooltip":
                             "0: measured. Otherwise the distance from line to line in pixels."}),
        }}

    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("image", "label", "log")

    def run(self, image, amount, direction, line_spacing):
        rgb, log = remove_lines(image[0, ..., :3].cpu().float().numpy(), amount, line_spacing, direction == "vertical")
        print("[MTG Print Art] " + log)
        return torch.from_numpy(rgb.astype(np.float32))[None], "no_lines", log


# --- For the browser part --------------------------------------------------------------------------

def routes(server):
    def answer(fn):
        async def handle(request):
            try:
                data = await request.json() if request.method == "POST" else dict(request.query)
                result = await server.loop.run_in_executor(None, fn, data)
                return result if isinstance(result, web.Response) else web.json_response(result)
            except (ValueError, KeyError, OSError, IndexError, RuntimeError) as e:
                return web.json_response({"error": str(e)}, status=400)
        return handle

    def drafts(_):
        found = []
        for name in sorted(os.listdir(drafts_folder()), reverse=True) if os.path.isdir(drafts_folder()) else []:
            try:
                d = read_draft(name)
            except (ValueError, OSError):
                continue
            # Finished choices tidy themselves up after a day.
            if d["picked"] and time.time() - os.path.getmtime(os.path.join(draft_path(name), "draft.json")) > 86400:
                shutil.rmtree(draft_path(name), ignore_errors=True)
                continue
            found.append({"id": name, "title": d["title"], "files": d["files"], "picked": d["picked"]})
        return found

    def pick(data):
        d, n = read_draft(data["id"]), int(data["n"])
        if not 1 <= n <= len(d["files"]):
            raise ValueError("There is no such version.")
        post_job(finishing_job(d["prompt"], d["node_id"], data["id"], n), d["workflow"], d["title"], data.get("client_id"))
        d["picked"] = sorted({*d["picked"], n})
        write_draft(data["id"], d)
        return {"ok": True}

    def remove(data):
        shutil.rmtree(draft_path(data["id"]))
        return {"ok": True}

    def picture(data):
        import io
        file = picture_file(data.get("name", ""))
        im = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
        im.thumbnail((1200, 1600), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=90)
        return web.Response(body=buf.getvalue(), content_type="image/jpeg", headers={"X-File": re.sub(r"[^ -~]", "?", os.path.basename(file)), "Cache-Control": "no-store"})

    server.routes.get("/mtg/drafts")(answer(drafts))
    server.routes.post("/mtg/pick")(answer(pick))
    server.routes.post("/mtg/remove_draft")(answer(remove))
    server.routes.get("/mtg/picture")(answer(picture))


if getattr(PromptServer, "instance", None) is not None:
    routes(PromptServer.instance)
