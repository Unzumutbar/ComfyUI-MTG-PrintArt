"""MTG Print Art: card name in, print-ready 3:4 artwork out."""
import base64
import copy
import glob
import io
import json
import math
import os
import random
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import requests
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps
from PIL.PngImagePlugin import PngInfo

import comfy.model_management
import comfy.sample
import comfy.samplers
import folder_paths
import nodes
from comfy_execution.graph_utils import ExecutionBlocker
from comfy_extras.nodes_edit_model import ReferenceLatent
from comfy_extras.nodes_flux import EmptyFlux2LatentImage, Flux2Scheduler
from comfy_extras.nodes_controlnet import ControlNetInpaintingAliMamaApply
from comfy_extras.nodes_upscale_model import ImageUpscaleWithModel
from server import PromptServer

from .finder import UB_MODES, find_art, list_images, parse_list, same_illustration, say
from .highlight import COLORS, highlight
from .faces import find_faces, put_back, spots
from .marks import Detector, find_marks, repaint
from .scene import FLAT, KLEIN_LOWER, NEAR, QWEN_FLOW, STRIP_START, STRIP_WHAT, body_text, find_cuts, what_is_below
from .mirror import framed, match_edges, mirrored, seam
from .sketch import blurry_ground, ground_sketch, strokes
from .styles import sharpen as sharpen_picture

CATEGORY = "MTG Print Art"
# Card Conjurer's borderless frame, as fractions of the 63 x 88 mm card.
CARD_RATIO = 63 / 88
FRAME = {"title": (0.0500, 0.0410, 0.9500, 0.1129), "type": (0.0500, 0.5552, 0.9500, 0.6250),
         "rules": (0.0650, 0.6250, 0.9350, 0.9270), "window": (0.1129, 0.5552), "black_from": 0.9270}
CONJURER_CARD = (2010, 2814)  # its canvas in pixels
LAYOUTS = ["borderless card", "centred"]
DEFAULT_LLM = "gemma4:12b"


def to_tensor(im):
    return torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0)[None]


def to_pil(t):
    return Image.fromarray((t[0, ..., :3].cpu().float().numpy() * 255.0).round().clip(0, 255).astype(np.uint8))


def safe_name(name):
    """Letters and digits only, accents removed, everything else becomes "_"."""
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Za-z0-9]+", "_", plain).strip("_") or "card"


def print_name(info):
    """File name of a card: Card Name [SET] {number} (Artist). Own pictures: only the card name, unless their file name has the rest."""
    def clean(text):  # without the characters Windows does not allow
        text = re.sub(r"\s*//\s*", " & ", text)
        text = re.sub(r"\s*:\s*", " - ", text).replace('"', "'")
        text = re.sub(r"[<>?*\x00-\x1f]", "", re.sub(r"[/\\|]", "-", text))
        return re.sub(r"\s+", " ", text).strip()

    name = clean(info["name"]) or "card"
    if info["set"] == "own":
        return name
    return f"{name} [{clean(info['set']).upper()}] {{{clean(info['num'])}}} ({clean(info['artist']) or 'unknown'})"


# "Anger [LTC] {210} (Henry Peters)-02" as well as the older "Anger-02_x4"
FILE_PARTS = re.compile(r"(?P<name>.+?)(?P<details> \[[^\]]+\] \{[^}]+\} \(.*\))?(?P<n>-\d+)?(?P<end>_x4.*)?", re.IGNORECASE)


def next_file(folder, stem, old=False):
    """First unused name: "Name.png", "Name-02.png" ... With old: Name-01_x4.png, for copies of files named like that."""
    n = 1
    while True:
        file = f"{stem}-{n:02}_x4.png" if old else f"{stem}-{n:02}.png" if n > 1 else f"{stem}.png"
        if not os.path.exists(os.path.join(folder, file)):
            return file
        n += 1


def next_to(folder, file):
    """First unused name for another version of a finished file."""
    m = FILE_PARTS.fullmatch(os.path.splitext(file)[0])
    return next_file(folder, m["name"] + (m["details"] or ""), old=bool(m["end"]))


SKIP_MODES = ["off", "same card", "same artwork"]


def finished_cards(folder, stem):
    """Pictures of this card in the output folder and its subfolders, except those ending in "_test".
    stem: the card name or a file name without its ending, in the new or the old way of writing."""
    found, wanted = [], safe_name(stem).lower()

    def fits(file):
        base, ext = os.path.splitext(file)
        m = FILE_PARTS.fullmatch(base) if ext.lower() in (".png", ".jpg", ".jpeg", ".webp") else None
        # With the number too: it can be meant, or belong to the card name.
        return m and any(safe_name(m["name"] + d + n).lower() == wanted for d in {"", m["details"] or ""} for n in {"", m["n"] or ""})

    for root, folders, files in os.walk(folder):
        folders[:] = [d for d in folders if not d.lower().endswith("_test")]
        found += [os.path.join(root, f) for f in files if fits(f)]
    return sorted(found)


def shows_art(card, art):
    """True if the finished card was made from this art, wherever and in whatever size it was placed on it."""
    width = 240
    page = np.asarray(card.convert("L").resize((width, round(card.height / card.width * width)), Image.BOX), np.float32)
    small = art.convert("L")
    best = 0.0
    for share in np.arange(0.36, 1.0, 0.02):
        w = round(share * width)
        h = round(w * art.height / art.width)
        if h > page.shape[0]:
            break
        piece = np.asarray(small.resize((w, h), Image.BOX), np.float32)
        # Without the outermost edge, which is cropped or repainted.
        piece = piece[h // 16:h - h // 16, w // 16:w - w // 16]
        best = max(best, float(cv2.matchTemplate(page, piece, cv2.TM_CCOEFF_NORMED).max()))
    return best > SAME_ART


SAME_ART = 0.75


def output_folder(prompt):
    """The folder the save node of this workflow writes to."""
    sub = next((n["inputs"].get("subfolder", "") for n in (prompt or {}).values() if n["class_type"] == "MTGSavePrint"), "")
    if isinstance(sub, list):  # linked to the settings node, which has one output per option
        sub = prompt[sub[0]]["inputs"].get(list(MTGSettings.OPTIONS)[sub[1]], "")
    return os.path.join(folder_paths.get_output_directory(), sub if isinstance(sub, str) else "")


NO_UPLOAD = "none"


def art_folder_path(text):
    """The chosen folder, or ComfyUI/input/mtg_art if none is given."""
    path = text.strip().strip('"')
    if path and not os.path.isdir(path):
        raise ValueError(f"The art folder '{path}' does not exist.")
    return path or os.path.join(folder_paths.get_input_directory(), "mtg_art")


def download_folder():
    """Downloaded art is kept here unedited and used again."""
    return os.path.join(folder_paths.get_input_directory(), "mtg_downloads")


def file_times(paths):
    return str([(f, os.path.getmtime(f)) for f in sorted(paths) if os.path.isfile(f)])


class MTGCardList:
    """Optional: many cards in one go, and the folder that is searched for art before the web."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "card_list": ("STRING", {"default": "", "multiline": True, "placeholder":
                          "One card per line. Empty = only the card in CARD NAME HERE.\n\nYenna, Redtooth Regent\nSol Ring (C21) 263\nSwamp [ISD] {258}"}),
            "art_folder": ("STRING", {"default": "", "tooltip":
                           "Searched first, with subfolders, for pictures named like the card. "
                           "Empty = ComfyUI/input/mtg_art. Do not use the folder the finished cards are saved in."}),
            "skip_existing": (SKIP_MODES, {"default": "same artwork", "tooltip":
                              "For lists: leave out cards that are already in the output folder or its subfolders. "
                              "same card: any picture of that card counts, fastest. same artwork: another artwork of the card is still made."}),
        }}

    @classmethod
    def IS_CHANGED(cls, card_list, art_folder, skip_existing="off"):
        """Run again when art was added or replaced. A list always runs, or its other cards would not be queued."""
        return float("nan") if len(parse_list(card_list)) > (skip_existing == "off") else file_times(list_images(art_folder_path(art_folder)))

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("card_list", "art_folder", "skip_existing")
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, card_list, art_folder, skip_existing="off"):
        return card_list, art_folder, skip_existing


def post_job(job, workflow, name, client_id=None):
    """Put a job into the queue of this ComfyUI."""
    server = PromptServer.instance
    body = {"prompt": job, "extra_data": {"extra_pnginfo": workflow or {}}}
    if client_id or server.client_id:
        body["client_id"] = client_id or server.client_id
    r = requests.post(f"http://127.0.0.1:{server.port}/prompt", json=body, timeout=60)
    if not r.ok:
        raise RuntimeError(f"Could not queue '{name}': {r.text[:300]}")


def queue_job(prompt, node_id, changes, workflow, name):
    """Queue this workflow again with other inputs in one node."""
    # Only these two keys: ComfyUI adds cache marks to a running job that are not valid JSON.
    job = {k: {"class_type": n["class_type"], "inputs": copy.deepcopy(n["inputs"])} for k, n in prompt.items()}
    job[node_id]["inputs"].update(changes)
    post_job(job, workflow, name)


def random_seed():
    return random.SystemRandom().randint(1, 2**31 - 1)


def roll_redraw_seed(prompt, again=False):
    """Redraw seed 0 means a new one for every run. It goes only into the redraw node: a change in the settings node
    would make everything run again, also the search and the questions to Ollama. again: also replace an earlier roll."""
    settings = [n["inputs"] for n in prompt.values() if n.get("class_type") == "MTGSettings"]
    for n in prompt.values():
        if n.get("class_type") != "MTGRedraw":
            continue
        seed = n["inputs"].get("redraw_seed")
        if isinstance(seed, list):
            source = prompt.get(str(seed[0]), {})
            wanted = (source.get("class_type") == "MTGSettings" and source["inputs"].get("redraw_seed") == 0
                      and source["inputs"].get("redraw") != MTGRedraw.MODES[0])
        else:
            wanted = seed == 0 or (again and any(i.get("redraw_seed") == 0 for i in settings))
        if wanted:
            n["inputs"]["redraw_seed"] = random_seed()


def before_queue(data):
    if isinstance(data.get("prompt"), dict):
        roll_redraw_seed(data["prompt"])
    return data


def queue_cards(cards, prompt, node_id, workflow, skip_existing="off"):
    """One job per card: each is saved when it is done, and a misspelled name stops only its own job."""
    for name, set_code, number in cards:
        prompt = {k: {"class_type": n["class_type"], "inputs": copy.deepcopy(n["inputs"])} for k, n in prompt.items()}
        roll_redraw_seed(prompt, again=True)
        queue_job(prompt, node_id, dict(
            card_name=name, set_code=set_code, collector_number=number, own_image="", own_picture=NO_UPLOAD, hints="",
            skip_existing=skip_existing, card_list=name + (f" ({set_code}) {number}" if set_code else "")), workflow, name)


class MTGArtFinder:
    @classmethod
    def INPUT_TYPES(cls):
        root = folder_paths.get_input_directory()
        files = [f.name for f in os.scandir(root) if f.is_file()]
        pictures = sorted(folder_paths.filter_files_content_types(files, ["image"]))
        return {"required": {
            "card_name": ("STRING", {"default": "Shivan Dragon"}),
            "set_code": ("STRING", {"default": "", "tooltip": "Optional, e.g. m20. Empty = search all printings."}),
            "collector_number": ("STRING", {"default": "", "tooltip": "Optional, picks one exact printing."}),
            "own_image": ("STRING", {"default": "", "tooltip": "Optional file path or image URL. Skips the search."}),
            "use_mtgpics": ("BOOLEAN", {"default": True}),
            # Last, because the canvas adds an upload button behind it (only for required inputs).
            "own_picture": ([NO_UPLOAD] + pictures, {"image_upload": True, "tooltip":
                            "Your own picture instead of the search. Choose \"none\" to search again."}),
        }, "optional": {
            "card_list": ("STRING", {"forceInput": True, "tooltip": "If filled, used instead of the fields below."}),
            "art_folder": ("STRING", {"forceInput": True}),
            "skip_existing": ("STRING", {"forceInput": True, "tooltip": "From the card list node. Only used for lists."}),
            "hints": ("STRING", {"default": "", "multiline": True, "placeholder":
                      "Hints for this card (optional), separated by commas.\n\nfemale, vampire, red lips, visible fangs, night sky, flying",
                      "tooltip": "Help for the prompts: what the figure is and does, and how the scenery goes on. "
                                 "Details of the figure only change the art itself when it is redrawn. Not used for card lists."}),
            "universes_beyond": (UB_MODES, {"forceInput": True, "tooltip": "From the settings node."}),
            "exclude_sets": ("STRING", {"forceInput": True, "tooltip": "From the settings node."}),
        }, "hidden": {"prompt": "PROMPT", "workflow": "EXTRA_PNGINFO", "node_id": "UNIQUE_ID"}}

    @classmethod
    def IS_CHANGED(cls, own_image="", own_picture=NO_UPLOAD, card_list=None, **_):
        """Run again when a picture file was replaced or added. A card from a list always runs, to see if it exists by now."""
        if card_list:
            return float("nan")
        paths = [own_image.strip().strip('"'), folder_paths.get_annotated_filepath(own_picture)]
        return file_times(paths + list_images(art_folder_path("")))

    RETURN_TYPES = ("IMAGE", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("art", "card_info", "file_name", "log")
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, card_name, set_code, collector_number, own_image, use_mtgpics, own_picture=NO_UPLOAD,
            card_list="", art_folder="", hints="", skip_existing="off",
            universes_beyond=UB_MODES[0], exclude_sets="", prompt=None, workflow=None, node_id=None):
        if hints == "image":  # value of the upload button, in workflows saved before the hints existed
            hints = ""
        folder = art_folder_path(art_folder)
        cards = parse_list(card_list)
        total, left_out = len(cards), []
        if not cards:
            skip_existing = "off"

        def existing(stem):
            """Finished cards, and drafts that wait for a choice."""
            drafts = os.path.join(folder_paths.get_output_directory(), "MTG_drafts")
            return finished_cards(output_folder(prompt), stem) + finished_cards(drafts, stem)

        def nothing_to_do(text):
            say("[MTG Print Art]\n" + text)
            stop = ExecutionBlocker(None)  # the other nodes of this job do nothing, without an error
            return stop, stop, stop, text

        if skip_existing == "same card":
            left_out = [c for c in cards if existing(safe_name(c[0]))]
            cards = [c for c in cards if c not in left_out]
            if not cards:
                return nothing_to_do("Skipped, already finished: " + ", ".join(c[0] for c in left_out))
        if cards:
            queue_cards(cards[1:], prompt, node_id, workflow, skip_existing)
            card_name, set_code, collector_number = cards[0]
            own_image, own_picture, hints = "", NO_UPLOAD, ""
        if own_picture != NO_UPLOAD:
            own_image = folder_paths.get_annotated_filepath(own_picture)
        image, info, log = find_art(card_name, set_code, collector_number, own_image, folder, use_mtgpics,
                                    download_folder(), universes_beyond, exclude_sets)
        if total > 1:
            log = (f"List of {total} cards: this is the first, {len(cards) - 1} more queued"
                   + (f", {len(left_out)} skipped because they exist: " + ", ".join(c[0] for c in left_out) if left_out else "") + "\n" + log)
        if skip_existing != "off":
            # Also for "same card": only now the English name is known, if the list had another language.
            for file in existing(safe_name(info["name"])):
                same = True if skip_existing == "same card" else same_illustration(file, info)
                if same or (same is None and shows_art(Image.open(file), image)):
                    return nothing_to_do(f"Skipped, already finished: {info['name']} ({os.path.basename(file)})\n" + log)
        say("[MTG Print Art]\n" + log)
        info["hints"] = ", ".join(h.strip() for h in re.split(r"[,\n]+", hints) if h.strip())
        info["from_list"] = total > 0
        return to_tensor(image), json.dumps(info, ensure_ascii=False), print_name(info), log


MOTIF_KEYS = ["motif", "style", "setting", "above", "below", "sides", "cut_off"]
MOTIF_KINDS = ["single figure", "pair", "group", "scene or object"]
SCHEMA = {
    "type": "object",
    "properties": {
        **{k: {"type": "string"} for k in MOTIF_KEYS},
        "motif_box": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4},
        "motif_kind": {"type": "string", "enum": MOTIF_KINDS},
        "cut_off_at_bottom": {"type": "boolean"},
    },
    "required": MOTIF_KEYS + ["motif_box", "motif_kind", "cut_off_at_bottom"],
}

# The answers must not name figures: whatever the prompt mentions is painted again in the new areas.
INSTRUCTION = """This is the artwork of the fantasy trading card "{name}" ({type_line}).
The picture will be extended beyond all four edges with more of its background. All people and creatures are already in the picture. Look closely and answer in English as JSON:
- motif: the main subject, in a few words.
- motif_box: bounding box of the main subject as [ymin, xmin, ymax, xmax], each 0-1000.
- style: medium, brushwork, palette and lighting. Do not mention any subject.
- setting: the place and background only, in one sentence, as if nobody were there. If the name of the card is a kind of place, like a marsh, a desert or a coast, that is the place.
- above: 10 to 20 words on the scenery that continues beyond the top edge, for example sky, clouds, ceiling, treetops, light.
- below: 10 to 20 words on the scenery that continues beyond the bottom edge, for example ground, stones, grass, water, mist, shadow.
- sides: 10 to 20 words on the scenery that continues beyond the left and right edges.
- motif_kind: "single figure" if one person or creature dominates, even with others in the background, "pair" for two, "group" if several are equally important or it is a crowd or battle, otherwise "scene or object".
- cut_off: only for a single figure or a pair: which parts of the bodies, wings, clothing or weapons are cut off by the edge of the picture, at which edge, and how they continue there, also for people behind them, for example "the knight's hips, legs and cloak continue below the bottom edge". Otherwise an empty string.
- cut_off_at_bottom: true if the body of the main figure is cut off by the bottom edge.
In style, setting, above, below and sides, name only landscape, architecture, weather, light and texture, never people, creatures, armies, battles, body parts, clothing or weapons. Describe only things that fit the existing picture, no text or frames."""


# Kept apart, because figures in the scenery prompt would be painted again in the new areas.
HINTS = """

The person who ordered the picture gave these hints about it: {hints}
They are true, so rely on them when the picture is unclear. Use the ones about the main subject, its looks and what it does only in motif and cut_off. Use the ones about place, sky, time of day, weather and light in setting, above, below and sides.
- scenery_hints: only the hints about place, sky, time of day, weather and light, in their own words. Never people, creatures, bodies, clothing or actions. Empty if there are none."""


BOTTOM_SCHEMA = {
    "type": "object",
    "properties": {"at_edge": {"type": "string"}, "answer": {"type": "string", "enum": ["body", "ground"]}},
    "required": ["at_edge", "answer"],
}
BOTTOM = """This is a painting. Look at its bottom edge. What is painted directly at the bottom edge below the main figure?
- at_edge: what touches the bottom edge there, in a few words.
- answer: "body" if the torso, legs, robe or tail of the main figure itself runs out of the picture through the bottom edge, "ground" if ground, water, rocks, plants, smoke, bones or other things lie between the figure and the edge, or the figure ends or rises out of them above the edge."""


FEET_SCHEMA = {
    "type": "object",
    "properties": {"main_figure": {"type": "string"}, "lowest_visible_part": {"type": "string"},
                   "feet": {"type": "string", "enum": ["visible", "hidden behind something in the picture", "outside the picture", "no figure"]}},
    "required": ["main_figure", "lowest_visible_part", "feet"],
}
FEET = """This is a painting. Look at the person or creature that is the main figure, or the largest one near the bottom edge. Answer in English as JSON:
- main_figure: who or what it is, in a few words. "none" if the picture shows only a place or things.
- lowest_visible_part: the lowest part of its body or clothing that you can really see, for example "hips", "knees", "hem of the robe", "boots", and whether it touches the bottom edge of the picture.
- feet: "visible" if you see where its feet, paws, tail or the hem of its robe end and stand on the ground or float in the air, "hidden behind something in the picture" if ground, water, rocks, plants, smoke or things cover them, "outside the picture" if the bottom edge of the picture cuts through its body, legs or robe, "no figure" if there is none."""


# How much of a standing person one sees if this is the lowest part in the picture.
SEEN = {"chest": 0.30, "waist": 0.42, "hips": 0.52, "thighs": 0.64, "knees": 0.75, "shins": 0.88, "other": 0}
BODY_SCHEMA = {
    "type": "object",
    "properties": {"figure": {"type": "string"},
                   "pose": {"type": "string", "enum": ["standing or walking person", "sitting, kneeling, riding, lying or flying", "creature or other"]},
                   "lowest_part": {"type": "string", "enum": list(SEEN)}},
    "required": ["figure", "pose", "lowest_part"],
}
BODY = """This is a painting. The bottom edge cuts through the body of its main figure. Answer in English as JSON:
- figure: who it is, in a few words.
- pose: "standing or walking person" if it is a person or a being with two human legs that stands or walks upright.
- lowest_part: the part of the body that lies at the bottom edge. Judge by the length of the body, not by the clothing: under a long robe it may be the thighs or the knees."""


STRIP_KEYS = ["surface", "colours", "flow"]
STRIP_SCHEMA = {"type": "object", "properties": {"objects": {"type": "array", "items": {"type": "string"}},
                                                 **{k: {"type": "string"} for k in STRIP_KEYS}}, "required": ["objects"] + STRIP_KEYS}
# The objects are asked for first, so that they don't end up in the surface: a "pool" there means a second pool in the picture.
STRIP = """This is the lowest part of a painting. {start} The things that are already in the painting must not be painted a second time. Answer in English as JSON:
- objects: everything here that exists only once or stands on its own: people, creatures, pools, wells, fountains, altars, statues, buildings, stairs, vehicles, weapons, big trees, lamps, signs. Only their names.
- surface: 10 to 20 words on {what}: its material, how rough or smooth it is, its pattern or structure. Name plants, stones or other small things only if you really see many of them there. Never name anything from objects, nothing that exists only once, no water inside a pool. Leave out specks, flecks, sparkles and highlights. If that is not visible, say what plainly continues there, for example dark rock, mist, clouds, waves or shadow.
- colours: its two or three main colours and how bright or dark it is, in up to 12 words.
- flow: up to 12 words on the direction in which its lines, slopes, waves or brushstrokes run.
Never mention people, creatures, faces, bodies, armour, weapons, text or the sky in surface, colours and flow."""


class UnreadableAnswer(RuntimeError):
    pass


class MTGMotifPrompt:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "art": ("IMAGE",),
            "card_info": ("STRING", {"forceInput": True}),
            "ollama_model": ("STRING", {"default": DEFAULT_LLM, "tooltip": "Must be a vision model."}),
            "ollama_url": ("STRING", {"default": "http://127.0.0.1:11434"}),
            "extra_prompt": ("STRING", {"default": "", "multiline": True,
                                        "tooltip": "Optional wishes, added to the end of the prompt."}),
            # Not named "seed": the extra control the canvas adds would shift the saved values.
            "prompt_seed": ("INT", {"default": 1, "min": 0, "max": 2**31 - 1}),
        }}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("prompt", "motif")
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, art, card_info, ollama_model, ollama_url, extra_prompt, prompt_seed):
        info = json.loads(card_info)
        im = to_pil(art)
        im.thumbnail((1024, 1024), Image.LANCZOS)
        # Ollama and ComfyUI share the GPU, so free it before and after the call.
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()

        def ask(text, schema, picture=im):
            # Now and then an answer never ends or breaks off. Then another seed helps.
            for more in range(3):
                try:
                    answer = ask_once(text, schema, picture, prompt_seed + 1000 * more)
                    if all(k in answer for k in schema["required"]):
                        return answer
                except ValueError:
                    pass
                say("[MTG Print Art] unreadable answer of the language model, asked again")
            raise UnreadableAnswer("The language model gave no readable answer three times. Run the card again.")

        def ask_once(text, schema, picture, seed):
            buf = io.BytesIO()
            picture.save(buf, "JPEG", quality=92)
            try:
                r = requests.post(ollama_url.rstrip("/") + "/api/chat", timeout=300, json={
                    "model": ollama_model, "stream": False, "format": schema, "keep_alive": "1m",
                    "think": False, "options": {"temperature": 0.2, "seed": seed, "num_ctx": 8192, "num_predict": 1500},
                    "messages": [{"role": "user", "images": [base64.b64encode(buf.getvalue()).decode()], "content": text}],
                })
            except requests.ConnectionError as e:
                raise RuntimeError(f"Ollama is not reachable at {ollama_url}. Start the Ollama app and try again.") from e
            if not r.ok:
                raise RuntimeError(f"Ollama error {r.status_code}: {r.text[:300]}")
            return json.loads(r.json()["message"]["content"])

        try:
            question, schema, hints = INSTRUCTION.format(**info), SCHEMA, info.get("hints", "")
            if hints:
                question += HINTS.format(hints=hints)
                schema = {**SCHEMA, "properties": {**SCHEMA["properties"], "scenery_hints": {"type": "string"}},
                          "required": SCHEMA["required"] + ["scenery_hints"]}
            data, seen = ask(question, schema), 0
            # A body that can't be there makes the model paint frames, a body that is forgotten gets its knees twice. The first
            # answer is unreliable here, so three other questions decide by majority. Alone, each is wrong now and then.
            if data["motif_kind"] in MOTIF_KINDS[:2]:
                feet = [ask(FEET, FEET_SCHEMA, p) for p in (im, im.crop((0, int(im.height * 0.4), im.width, im.height)))]
                votes = [f["feet"].startswith("outside") for f in feet] + [ask(BOTTOM, BOTTOM_SCHEMA)["answer"] == "body"]
                if sum(votes) >= 2:
                    if not data["cut_off_at_bottom"] or not data["cut_off"].strip():
                        data["cut_off"] = f"the rest of the body, legs and clothing of {feet[0]['main_figure'].strip().rstrip('.')} continues below the bottom edge"
                    data["cut_off_at_bottom"] = True
                    data["motif_box"][2] = max(data["motif_box"][2], 980)
                    body = ask(BODY, BODY_SCHEMA)
                    seen = SEEN[body["lowest_part"]] if body["pose"] == "standing or walking person" else 0
                elif data["cut_off_at_bottom"]:
                    data.update(cut_off="", cut_off_at_bottom=False)
            try:
                cuts = find_cuts(ask, im)
            except UnreadableAnswer:
                cuts = []
            cuts = [c for c in cuts if c["edge"] != "bottom" or data["motif_kind"] not in MOTIF_KINDS[:2]]
            if any(c["edge"] == "bottom" for c in cuts):
                # Groups and scenes: only if it is certain, since most of them stand on some ground.
                feet = [ask(FEET, FEET_SCHEMA, p) for p in (im, im.crop((0, int(im.height * 0.4), im.width, im.height)))]
                if not all(f["feet"].startswith("outside") for f in feet):
                    cuts = [c for c in cuts if c["edge"] != "bottom"]
            try:
                kind, under = what_is_below(ask, im, info["name"])
            except UnreadableAnswer:
                kind, under = "ground", {"runs_through_edge": "", "further_down": ""}
            strip = ask(STRIP.format(start=STRIP_START[kind], what=STRIP_WHAT[kind]), STRIP_SCHEMA, im.crop((0, int(im.height * 0.7), im.width, im.height)))
        finally:
            try:
                requests.post(ollama_url.rstrip("/") + "/api/generate", json={"model": ollama_model, "keep_alive": 0}, timeout=30)
            except requests.RequestException:
                pass

        def s(key):
            return data[key].strip().rstrip(".")

        y0, x0, y1, x1 = data["motif_box"]
        # The model likes to call a motif in the middle of the picture cut off.
        if min(y0, x0) > 30 and max(y1, x1) < 970:
            data["cut_off"] = ""
        if y1 < 900:
            data["cut_off_at_bottom"] = False
        # Naming new things for the bottom gives a second scene with its own horizon, so go on with what is there.
        surface, colours, flow = (strip[k].strip().rstrip(".") for k in STRIP_KEYS)
        through = under["runs_through_edge"].strip().rstrip(".")
        through = "" if through.lower() in ("", "none", "nothing", "empty") else f"Running on down to the bottom edge: {through}. "
        if kind == "depth" and under["further_down"].strip():
            surface = f"{under['further_down'].strip().rstrip('.')}. {surface}"
        below = (f"The lower part of the picture is the direct continuation of what lies above it: {surface}. {colours}. "
                 f"{flow}{QWEN_FLOW[kind]}. {through}Same loose brushwork and same soft edges everywhere. ")
        whole = "One seamless continuous full-bleed painting, consistent perspective, lighting and brushwork."
        standing = True
        wish = data.get("scenery_hints", "").strip().rstrip(".")
        wish = f"The surroundings: {wish}. " if wish else ""
        # For the painter that works from a sketch. It needs to know what lies where, or the ground frames the picture.
        ground = f"Above the finished part: {s('above')}. To its left and right: {s('sides')}. Below it: {surface}. {colours}. {through}"
        around = f"At the top of the picture: {s('above')}. At the left and right: {s('sides')}. "
        feet_fit = False
        if data["cut_off_at_bottom"] and s("cut_off") and data["motif_kind"] in MOTIF_KINDS[:2]:
            # A person whose whole body fits on the canvas gets feet to stand on, instead of legs that run out of the picture.
            room = place(im.size, data["motif_box"])[1]
            tall = (y1 - max(y0, 0)) / 1000 * room[3]  # of the visible part, as a fraction of the canvas
            feet_fit = 0 < seen < 1 and room[1] + min(y1 / 1000, 1) * room[3] + tall * (1 / seen - 1) < 0.93
            cuts.append({"edge": "bottom", "figure": "the main figure", "missing": s("cut_off"), "runs_on": True, "feet": feet_fit})
        if cuts and (len(cuts) > 1 or cuts[0]["edge"] != "bottom" or data["motif_kind"] not in MOTIF_KINDS[:2]):
            # The painter that completes bodies needs to hear about each of them, and nothing about empty scenery.
            standing = False
            bottom = any(c["edge"] == "bottom" for c in cuts)
            low = "The bodies run on down to the bottom edge of the picture, nothing is in front of them. " if bottom and not feet_fit else below
            prompt = (f"{s('style')}. {s('motif')}. {body_text(cuts)}{s('setting')}. Behind and around the bodies, at the top: {s('above')}. "
                      f"At the left and right: {s('sides')}. {low}No one else is there. {whole}")
        elif s("cut_off") and data["motif_kind"] in MOTIF_KINDS[:2]:
            # Without the figure in the prompt, scenery is painted over the place where its body should go on.
            # A ground in the prompt would hide the legs, so it is only named if the figure doesn't reach the bottom edge.
            if feet_fit:
                data["cut_off"] = "seen as a full figure from head to toe. " + body_text(cuts).strip()
            low = ("The bodies fill the lower part of the picture and run on down to its bottom edge, nothing is in front of them. "
                   if data["cut_off_at_bottom"] and not feet_fit else below)
            if data["cut_off_at_bottom"]:
                standing = False  # the painter with the sketch cannot go on with a body
            prompt = (f"{s('style')}. {s('motif')}, {s('cut_off')}{'' if feet_fit else ', complete and unbroken'}. {s('setting')}. {around}{low}"
                      f"No one else is there. {whole}")
        else:
            prompt = (f"{s('style')}. {s('setting')}. {around}{below}"
                      "Around the original picture there is only quiet, uninhabited scenery; whatever its edges cut off is completed "
                      f"naturally. {whole}")
        ground += wish
        if wish:
            prompt += " " + wish.strip()
        if extra_prompt.strip():
            prompt += " " + extra_prompt.strip()
        found = ", ".join(f"{c['edge']}: {c['figure']} ({c['missing']})" for c in cuts) or "no body"
        say(f"[MTG Print Art] motif: {data['motif']} {data['motif_box']}\ncut off by an edge: {found}\nbelow the art: {kind}\n{prompt}")
        return prompt, json.dumps({"motif": data["motif"], "box": data["motif_box"], "below": ground if standing else "", "ground": ground,
                                   "cuts": cuts, "below_kind": kind}, ensure_ascii=False)


def place(size, box, print_height_mm=88.0, dpi=1200, min_sides_percent=10.0, min_top_bottom_percent=20.0, bleed_mm=3.0,
          motif_position=LAYOUTS[0], max_shrink_percent=20.0):
    """Where the art goes on the canvas: final size, place of the art and of the card, both as fractions of the canvas."""
    height_mm = print_height_mm + 2 * bleed_mm
    unit = math.ceil(height_mm / 25.4 * dpi / 4)
    final_w, final_h = unit * 3, unit * 4
    sw, sh = size
    side, top = min_sides_percent / 100, min_top_bottom_percent / 100
    # Fractions of the canvas, so work and final size share one layout.
    scale = min(final_w / (1 + 2 * side) / sw, final_h / (1 + 2 * top) / sh)
    fw, fh = sw * scale / final_w, sh * scale / final_h

    # The card inside the picture: centred, with bleed around it.
    card_h = print_height_mm / height_mm
    card_w = min(card_h * CARD_RATIO / 0.75, 1.0)
    card = ((1 - card_w) / 2, (1 - card_h) / 2, card_w, card_h)

    y0, x0, y1, x1 = box
    if not 0 <= y0 < y1 <= 1000:
        y0, y1 = 0, 1000
    if not 0 <= x0 < x1 <= 1000:
        x0, x1 = 0, 1000
    x0, x1, y0, y1 = x0 / 1000, x1 / 1000, y0 / 1000, y1 / 1000

    def keep(pos, size, least):
        return min(max(pos, least * size), 1 - (1 + least) * size)

    if motif_position == LAYOUTS[0]:
        gap = 0.012  # air between motif and frame
        lo, hi = (card[1] + v * card_h for v in FRAME["window"])
        lo, hi = lo + gap, hi - gap
        shrink = min(max((hi - lo) / ((y1 - y0) * fh), 1 - max_shrink_percent / 100), 1)
        fw, fh = fw * shrink, fh * shrink
        # A motif that still does not fit keeps its upper part, where the head is, in view.
        fy = max((lo + hi) / 2 - (y0 + y1) / 2 * fh, lo - y0 * fh)
    else:
        fy = 0.5 - (y0 + y1) / 2 * fh
    fx = keep(0.5 - (x0 + x1) / 2 * fw, fw, side)
    fy = keep(fy, fh, top)
    return (final_w, final_h), (fx, fy, fw, fh), card


class MTGCanvas:
    """Place the art on a 3:4 canvas so that the motif lands near the middle."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "art": ("IMAGE",),
            "motif": ("STRING", {"forceInput": True}),
            "print_height_mm": ("FLOAT", {"default": 88.0, "min": 20.0, "max": 1000.0, "step": 0.5,
                                          "tooltip": "Height after cutting. 88 mm = card."}),
            "dpi": ("INT", {"default": 1200, "min": 150, "max": 2400, "step": 50}),
            "min_sides_percent": ("FLOAT", {"default": 10.0, "min": 0.0, "max": 100.0, "step": 0.5,
                                            "tooltip": "Least new picture left and right, each, in % of the art's width."}),
            "work_height": ("INT", {"default": 1536, "min": 768, "max": 2048, "step": 64,
                                    "tooltip": "Canvas height while outpainting."}),
            # Last, so that workflows saved before this setting existed keep their values.
            "min_top_bottom_percent": ("FLOAT", {"default": 20.0, "min": 0.0, "max": 100.0, "step": 0.5,
                                                 "tooltip": "Least new picture on top and bottom, each, in % of the art's height."}),
            "bleed_mm": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 20.0, "step": 0.5,
                                   "tooltip": "Extra picture above and below the cut line. The sides get a bit more (3:4)."}),
            "motif_position": (LAYOUTS, {"tooltip": "borderless card: motif between title bar and type line."}),
            "max_shrink_percent": ("FLOAT", {"default": 20.0, "min": 0.0, "max": 60.0, "step": 1.0,
                                             "tooltip": "How much smaller the art may get so that a tall motif fits the visible window."}),
        }, "optional": {
            "faces": ("STRING", {"forceInput": True, "tooltip": "From the node that keeps the faces, for the upscaler."}),
        }}

    RETURN_TYPES = ("IMAGE", "MASK", "MTG_LAYOUT", "STRING")
    RETURN_NAMES = ("canvas", "outpaint_mask", "layout", "info")
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, art, motif, print_height_mm, dpi, min_sides_percent, work_height, min_top_bottom_percent,
            bleed_mm=3.0, motif_position=LAYOUTS[0], max_shrink_percent=20.0, faces=""):
        size, rect, card = place(art.shape[2:0:-1], json.loads(motif)["box"], print_height_mm, dpi, min_sides_percent, min_top_bottom_percent,
                                 bleed_mm, motif_position, max_shrink_percent)
        (final_w, final_h), (fx, fy, fw, fh) = size, rect
        card_h, height_mm = card[3], print_height_mm + 2 * bleed_mm
        layout = {"final": (final_w, final_h), "rect": (fx, fy, fw, fh), "dpi": dpi, "card": card, "faces": json.loads(faces or "[]"), "below": json.loads(motif).get("below", ""),
                  "ground": json.loads(motif).get("ground", ""),
                  "cuts": json.loads(motif).get("cuts", []), "below_kind": json.loads(motif).get("below_kind", "ground"),
                  # Free space above the main figure: only this may be used for the sketch, or its hair is painted twice.
                  "headroom": min(max(json.loads(motif)["box"][0] / 1000 - 0.01, 0.015), 0.10)}

        work_w = work_height * 3 // 4 // 16 * 16
        x, y, w, h = rect_px(layout, work_w, work_height)
        im = to_pil(art).resize((w, h), Image.LANCZOS)
        # Fill the new area with blurred, stretched edge colours as a starting point.
        a = np.asarray(im)
        filled = np.pad(a, ((y, work_height - y - h), (x, work_w - x - w), (0, 0)), mode="edge")
        canvas = Image.fromarray(filled).filter(ImageFilter.GaussianBlur(24))
        canvas.paste(im, (x, y))
        mask = torch.ones((1, work_height, work_w))
        inset = 8  # let the model repaint a thin rim, which hides the seam
        mask[:, y + inset:y + h - inset, x + inset:x + w - inset] = 0
        info = (f"Final {final_w}x{final_h} px at {dpi} DPI = {final_w / dpi * 25.4:.1f} x "
                f"{final_h / dpi * 25.4:.1f} mm. Original art covers {fw * fh * 100:.0f}% of it. "
                f"Added to the art: left {fx / fw * 100:.0f}%, right {(1 - fx - fw) / fw * 100:.0f}%, "
                f"top {fy / fh * 100:.0f}%, bottom {(1 - fy - fh) / fh * 100:.0f}%.")
        # Same numbers with and without Card Conjurer's 1/8 inch margin.
        zoom = math.ceil(CONJURER_CARD[1] / (card_h * final_h) * 1000) / 1000
        info += (f"\nCard Conjurer, Art tab: X {round((CONJURER_CARD[0] - final_w * zoom) / 2)}, "
                 f"Y {round((CONJURER_CARD[1] - final_h * zoom) / 2)}, Scale {zoom * 100:.1f}")
        say("[MTG Print Art] " + info)
        return to_tensor(canvas), mask, layout, info


def flaw_score(im, rect, plain=False):
    """plain: the scene has an even background, so even areas are no mistake.

    How much the new areas look like a blank page, a frame or a second picture: 0 to 1, fine below 0.75."""
    g = np.asarray(im.convert("L").resize((384, 512), Image.BOX), np.float32)
    x, y, w, h = rect  # the original art, as fractions; lines through it belong to the picture
    score = 0.0
    for a, start, size in ((g, y, h), (g.T, x, w)):
        n = len(a)
        lo, hi = round(start * n) - 2, round((start + size) * n) + 2
        d = a[3:] - a[:-3]
        line = np.maximum((d > 12).mean(1), (d < -12).mean(1))
        pos = np.arange(len(d)) + 1.5
        score = max(score, line[(pos < lo) | (pos > hi)].max(initial=0))
        pos = np.arange(n)
        blank = (a.std(1) < 5) & (a.mean(1) > 140) & ((pos < lo) | (pos > hi))
        if blank.mean() > 0.04:
            score = 1.0
    if plain:
        return float(score)
    # A dark empty page: many small squares of one single tone in the new areas.
    k = 8
    b = np.asarray(im.convert("RGB").resize((384, 512), Image.BOX), np.float32).reshape(64, k, 48, k, 3)
    tone = b.mean((1, 3, 4))
    flat = (b.std((1, 3)).max(-1) < 1.2) & (tone > 14)
    art = np.zeros_like(flat)
    art[round(y * 64):round((y + h) * 64), round(x * 48):round((x + w) * 48)] = True
    steps = np.round(tone / 4)
    for v in np.unique(steps[flat & ~art]):
        same = flat & (np.abs(steps - v) <= 1)
        # Art with a plain background of that tone may go on with it.
        if (same & ~art).mean() > 0.12 and (same & art).sum() < 0.08 * art.sum():
            score = 1.0
    return float(score)


def agreement(art, area):
    """How well a supposed copy of the art inside another area agrees with it when laid over it: 1 = the same, 0 = there is none."""
    def features(im):
        g = im.convert("L")
        g.thumbnail((700, 700))
        g = np.asarray(g)
        return g, *cv2.SIFT_create(2000).detectAndCompute(g, None)

    ga, ka, da = features(art)
    gb, kb, db = features(area)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return 0.0
    good = [p[0] for p in cv2.BFMatcher().knnMatch(da, db, k=2) if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < 15:
        return 0.0
    move, inliers = cv2.estimateAffinePartial2D(np.float32([ka[m.queryIdx].pt for m in good]),
                                                np.float32([kb[m.trainIdx].pt for m in good]), ransacReprojThreshold=6)
    if move is None or inliers.sum() < 15 or abs(np.linalg.det(move[:, :2])) < 0.01:
        return 0.0
    # Stars look alike everywhere, so matching points alone prove nothing.
    back, size = cv2.invertAffineTransform(move), ga.shape[::-1]
    over = cv2.warpAffine(gb.astype(np.float32), back, size)
    there = cv2.warpAffine(np.ones(gb.shape, np.float32), back, size) > 0.99
    if there.mean() < 0.15:
        return 0.0
    a, b = (cv2.GaussianBlur(v.astype(np.float32), (0, 0), 4)[there] for v in (ga, over))
    return float(np.nan_to_num(np.corrcoef(a, b)[0, 1]))


def doubled(im, rect):
    """True if the art was painted a second time above or below itself."""
    x, y, w, h = (round(v * s) for v, s in zip(rect, im.size * 2))
    art = im.crop((x, y, x + w, y + h))
    return any(b - a > 0.3 * h and agreement(art, im.crop((0, a, im.width, b))) > 0.6 for a, b in ((0, y), (y + h, im.height)))


def copied_parts(im, rect, width=432, p=36, step=14):
    """How much of the art appears again in the new areas on any side, in the same size or larger. 0 = nothing worth mentioning.

    Counts patches of the art that are found again, moved and enlarged in the same way as their neighbors."""
    height = round(im.height / im.width * width)
    g = cv2.GaussianBlur(np.asarray(im.convert("L").resize((width, height), Image.LANCZOS), np.float32), (0, 0), 1)
    detail = g - cv2.GaussianBlur(g, (0, 0), 12)
    strength = np.sqrt(cv2.GaussianBlur(detail * detail, (0, 0), 12))
    detail /= strength + 4
    x0, y0 = round(rect[0] * width), round(rect[1] * height)
    x1, y1 = round((rect[0] + rect[2]) * width), round((rect[1] + rect[3]) * height)
    patches = []
    for y in range(y0, y1 - p + 1, step):
        for x in range(x0, x1 - p + 1, step):
            if strength[y:y + p, x:x + p].mean() >= 5:
                dy, dx = np.gradient(detail[y:y + p, x:x + p])
                low, high = np.linalg.eigvalsh(np.cov(dx.ravel(), dy.ravel()))
                patches.append((x, y, low / high))

    def search(scale):
        q = round(p * scale)
        o = round(0.3 * q)  # a copy may reach a little into the art
        strips = [s for s in ((0, 0, width, y0 + o), (0, y1 - o, width, height), (0, 0, x0 + o, height), (x1 - o, 0, width, height))
                  if s[2] - s[0] >= q and s[3] - s[1] >= q]
        hits = []
        for x, y, corners in patches:
            piece = cv2.resize(detail[y:y + p, x:x + p], (q, q), interpolation=cv2.INTER_LINEAR)
            best = (0.5, None)
            for a, b, c, d in strips:
                _, value, _, (bx, by) = cv2.minMaxLoc(cv2.matchTemplate(detail[b:d, a:c], piece, cv2.TM_CCOEFF_NORMED))
                if value > best[0]:
                    best = (value, (bx + a, by + b))
            if best[1]:
                hits.append((x, y, *best[1], corners))
        h = np.array(hits, np.float32).reshape(-1, 5)
        move = h[:, 2:4] - scale * h[:, :2]
        groups = [h[(np.abs(move - m) <= 7).all(1) & (np.abs(h[:, :2] - a[:2]) <= 80).all(1)] for a, m in zip(h, move)]
        # Folds of cloth and other parallel lines look alike everywhere. Only shapes with corners prove a copy.
        return [g for g in groups if len(g) >= 5 and np.median(g[:, 4]) > 0.3]

    with ThreadPoolExecutor(4) as pool:
        groups = sorted((g for found in pool.map(search, (0.8, 0.9, 1, 1.12, 1.25, 1.4, 1.6)) for g in found), key=len, reverse=True)
    if not groups or len(groups[0]) < 14:
        return 0
    places, total = [], 0
    for g in groups:
        place = np.median(g[:, 2:4], axis=0)
        if all(np.abs(place - other).max() > 50 for other in places):
            places.append(place)
            total += len(g)
    return total if total >= 32 else 0


def bland_bottom(im):
    """True if the lowest quarter is nothing but dark, even ground."""
    g = np.asarray(im.convert("L").resize((384, 512), Image.BOX), np.float32)[384:]
    return float(np.percentile(g, 95)) < 30 and float(g.std()) < 8


def without_thin_frame(image, rect, share=0.012):
    """Push the outermost strip out of the picture by stretching the new areas a little. The original art stays as it is."""
    h, w = image.shape[1:3]
    b = max(round(share * h), 2)

    def source(n, start, size):
        # From which pixel each of the n pixels is taken.
        first, last = start * n, min((start + size) * n, n - 1)
        return np.interp(np.arange(n), [0, max(first, 1), last, n - 1] if last < n - 1 else [0, max(first, 1), n - 1],
                         [b, max(first, 1), last, n - 1 - b] if last < n - 1 else [b, max(first, 1), n - 1 - b])

    ys, xs = np.meshgrid(source(h, rect[1], rect[3]), source(w, rect[0], rect[2]), indexing="ij")
    grid = torch.from_numpy(np.stack((xs / (w - 1), ys / (h - 1)), -1) * 2 - 1).to(image)[None]
    out = torch.nn.functional.grid_sample(image.movedim(-1, 1), grid.expand(len(image), -1, -1, -1), mode="bicubic",
                                          padding_mode="border", align_corners=True)
    return out.movedim(1, -1).clamp(0, 1)


def matched(image, rect, rim):
    """match_edges for a picture as a tensor."""
    return torch.from_numpy(match_edges(image[0, ..., :3].float().cpu().numpy(), rect, rim))[None].to(image)


class KleinPainter:
    """FLUX.2 Klein works out a sketch of the new areas. It goes on with ground and brushwork best, but cannot complete figures.

    The models are loaded when they are needed for the first time, so nothing has to be connected."""

    FILES = {"diffusion_models": "flux-2-klein-4b-fp8.safetensors", "text_encoders": "qwen_3_4b.safetensors", "vae": "flux2-vae.safetensors"}
    PROMPT = ("The areas around the finished part of this fantasy painting are only a smeared, blurry sketch. Repaint these areas in full "
              "detail, so that the scene simply continues to the edges of the canvas, without frame or border: in the lower part {lower}, "
              "the same light, colours and painterly brushwork as the finished part. {below}{never} Clean, unsigned "
              "painting. Keep the finished part exactly as it is.")

    def __init__(self):
        self.parts = None

    @classmethod
    def available(cls):
        return all(folder_paths.get_full_path(folder, name) for folder, name in cls.FILES.items())

    def paint(self, canvas, mask, seed, rect, below="", kind="ground", **sketch):
        if self.parts is None:
            unet, clip, vae = self.FILES.values()
            self.parts = (nodes.UNETLoader().load_unet(unet, "default")[0], nodes.CLIPLoader().load_clip(clip, "flux2")[0],
                          nodes.VAELoader().load_vae(vae)[0])
        model, clip, vae = self.parts
        picture = (canvas[0, ..., :3].cpu().numpy() * 255 + 0.5).astype(np.uint8)
        rough = torch.from_numpy(ground_sketch(picture, rect, seed % 2**32, kind=kind, **sketch).astype(np.float32) / 255)[None]
        latent = vae.encode(rough)
        lower, never = KLEIN_LOWER[kind]
        cond = ReferenceLatent.execute(nodes.CLIPTextEncode().encode(clip, self.PROMPT.format(below=below, lower=lower, never=never))[0], {"samples": latent})[0]
        # The art is pinned, otherwise it is painted larger or moved. The model works in blocks of 16 pixels.
        wide = torch.nn.functional.max_pool2d(mask[:, None].float(), 17, 1, 8)
        sigmas = Flux2Scheduler.execute(4, canvas.shape[2], canvas.shape[1])[0]
        out = comfy.sample.sample_custom(model, comfy.sample.prepare_noise(latent, seed), 1.0, comfy.samplers.sampler_object("euler"),
                                         sigmas, cond, cond, latent, noise_mask=wide, seed=seed)
        return vae.decode(out).to(canvas)


CHOOSE = ["off", "on"]


class MTGOutpaint:
    """Paint the new areas, check the result for blank areas or frames and try again with another seed if needed."""

    LIMIT = 0.75

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "positive": ("CONDITIONING",),
            "negative": ("CONDITIONING",),
            "control_net": ("CONTROL_NET",),
            "vae": ("VAE",),
            "canvas": ("IMAGE",),
            "outpaint_mask": ("MASK",),
            "layout": ("MTG_LAYOUT",),
            "seed": ("INT", {"default": 1, "min": 0, "max": 2**64 - 1}),
            "steps": ("INT", {"default": 4, "min": 1, "max": 50}),
            "cfg": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 10.0, "step": 0.1}),
            "start_noise": ("FLOAT", {"default": 0.985, "min": 0.9, "max": 1.0, "step": 0.005, "round": 0.001, "tooltip":
                            "Just below 1, a trace of the art's edge colours guides the new areas. "
                            "Tries 2 and 3 use 1 instead. 0.965 and less gives blurry areas."}),
            "tries": ("INT", {"default": 4, "min": 1, "max": 8, "tooltip":
                      "Most attempts when a blank area, frame or split picture is found. The best one is used."}),
        }, "optional": {
            "reject_new_figures": ("BOOLEAN", {"default": True, "tooltip":
                                   "Look for people and creatures the model added outside the original art and try again."}),
            "ollama_model": ("STRING", {"default": DEFAULT_LLM}),
            "ollama_url": ("STRING", {"default": "http://127.0.0.1:11434"}),
            "growth": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip":
                       "Above 1: always paint the bottom in stages, each this many times higher than the one before. 0: only from the third try on."}),
            "choose": (CHOOSE, {"default": "off", "tooltip": "Paint several versions to choose from. Only the chosen one is upscaled."}),
            "versions": ("INT", {"default": 4, "min": 2, "max": 8}),
            "card_info": ("STRING", {"forceInput": True, "tooltip": "Not used any more."}),
        }}

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "log")
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, choose="off", versions=4, card_info=None, **given):
        if choose == "off":
            return self.paint_one(**given)
        images, logs = [], []
        # The person looks at them anyway, so only the quick checks are done, without the vision model.
        given.update(reject_new_figures=False, tries=min(given["tries"], 3))
        first, klein = given.pop("seed"), KleinPainter()
        for n in range(versions):
            image, log = self.paint_one(seed=(first + 1000 * n) % 2**64, klein=klein, **given)
            images.append(image.cpu())
            logs.append(f"version {n + 1}: {log}")
        return torch.cat(images), "\n".join(logs)

    def lower_part(self, image, canvas, mask, layout, klein, seed, ollama_model, ollama_url):
        """The painter that completes bodies gets lost further away from the art. So its picture is kept over the full width down to the
        feet, or to the lower edge of the art if the body is not cut off there. The painter with the sketch goes on from that line, as if
        everything above were the art. Keeping only the body would leave a visible box around it."""
        x, y, w, h = layout["rect"]
        kind = layout.get("below_kind", "ground")
        height, width = image.shape[1:3]
        line, top = y + h, max(y + h - 0.08, 0)
        standing = not any(c["edge"] != "bottom" for c in layout.get("cuts", []))  # the body goes on below the art
        pic = to_pil(image)
        with Detector(ollama_model, ollama_url) as detector:
            box = detector.body(pic.crop((0, round(top * height), width, height))) if standing else None
            others = detector.bottoms(pic)
        if not standing and any(y0 < line - 0.03 and y1 > line + 0.03 for y0, y1 in others):
            return image, "figures go on below the art, picture left as it is"
        if standing:
            if box is None:
                return image, "body below the art not found, picture left as it is"
            end = top + box[3] * (1 - top)
            for y0, y1 in sorted(others):  # the line must not cut through anyone else
                if y0 < end + 0.035 and y1 > end:
                    end = y1
            # A body that leaves the picture at a side, like an arm, has no feet to stand on.
            if end > 0.88 or end < line or box[0] < 0.02 or box[2] > 0.98:
                return image, "the figure fills the bottom, picture left as it is"
            line = end + 0.035  # with some ground under the feet, or a second pair is painted below them
        start = round(line * height)
        rect = (0, 0, 1, start / height)
        below = torch.zeros_like(mask)
        below[:, start - 8:] = 1
        image = image.to(canvas)
        if not standing:
            # The first painter often starts something new right at this line. So the art itself reaches down to it, and beside the art
            # its last rows are left out: the ones above are stretched over them and painted again.
            image, a, b = image.clone(), round(x * width), round((x + w) * width)
            image[:, start - 24:start, a + 8:b - 8] = canvas[:, start - 24:start, a + 8:b - 8]
            lost = round(0.03 * height)
            for part in (slice(0, a + 8), slice(b - 8, width)):
                if part.stop - part.start > 1:
                    rows = image[:, start - 2 * lost:start - lost, part].movedim(-1, 1)
                    image[:, start - 2 * lost:start, part] = torch.nn.functional.interpolate(
                        rows, size=(2 * lost, rows.shape[-1]), mode="bilinear").movedim(1, -1)
                    below[:, start - 2 * lost:, part] = 1
        spare = self.smeared(pic, rect, kind), None, 0  # the clearest of the smeared ones is better than nothing
        for n in range(5):
            s = (seed + 50 + n) % 2**64
            # As little of the rim as with the art alone, otherwise the ground looks mirrored in water.
            result = klein.paint(image, below, s, rect, layout["ground"], kind=kind, strip=0.10 * h / rect[3])
            result = matched(result, rect, 14)
            pic = to_pil(result)
            if (flaw_score(pic, rect, kind in ("air", "backdrop")) >= 0.99 or doubled(pic, layout["rect"]) or copied_parts(pic, layout["rect"])
                    or kind in NEAR and bland_bottom(pic) or seam(np.asarray(pic), rect) > 0.25):
                continue
            with Detector(ollama_model, ollama_url) as detector:
                if detector.bodies(pic, rect[3] + 0.01):
                    continue  # a second foot
            smeared = self.smeared(pic, rect, kind)
            if smeared:
                if smeared < spare[0] and not standing:
                    spare = smeared, result, s
                continue
            with Detector(ollama_model, ollama_url) as detector:
                if standing:
                    again = detector.body(pic.crop((0, round(top * height), width, height)))
                    if again is None or top + again[3] * (1 - top) > line + 0.015:
                        continue  # legs below the feet
                if detector.new_figures(pic, (0, 0, width, start)) or kind in FLAT and detector.floor(pic) or detector.hard_cut(pic):
                    continue
            return result, f"{'below the feet' if standing else 'below the art'}: FLUX.2 Klein from a sketch, seed {s}"
        if spare[1] is not None:
            return spare[1], f"below the art: FLUX.2 Klein from a sketch, a little smeared, seed {spare[2]}"
        return image, "nothing better found for the lower part, picture left as it is"

    @staticmethod
    def smeared(pic, rect, kind):
        """0 if the area below the art is painted well, otherwise how much is missing, up to 1. Mist and depth are soft by nature."""
        pic = np.asarray(pic)
        detail, painted = (0.15 if kind in NEAR else 0.07), (0.25 if kind in ("air", "depth") else 0.7)
        return max(1 - blurry_ground(pic, rect) / detail, 1 - strokes(pic, rect) / painted, 0)

    def paint_one(self, model, positive, negative, control_net, vae, canvas, outpaint_mask, layout, seed, steps, cfg, start_noise, tries,
            reject_new_figures=True, ollama_model=DEFAULT_LLM, ollama_url="http://127.0.0.1:11434", growth=0.0, klein=None):
        sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), "simple", steps)

        def paint(pixels, mask, start, s):
            cond = ControlNetInpaintingAliMamaApply.execute(positive, negative, control_net, vae, pixels, mask, 1.0, 0.0, 1.0)
            latent = comfy.sample.fix_empty_latent_channels(model, vae.encode(pixels))
            # With many steps the second value may already lie above start_noise.
            sigmas[0] = max(start, float(sigmas[1]) + 0.0005)
            out = comfy.sample.sample_custom(model, comfy.sample.prepare_noise(latent, s), cfg, comfy.samplers.sampler_object("euler"),
                                             sigmas, cond[0], cond[1], latent, noise_mask=mask[:, None], seed=s)
            px = vae.decode(out)
            return px.reshape(-1, *px.shape[-3:])

        height = canvas.shape[1]
        y, h = layout["rect"][1], layout["rect"][3]
        # Heights to paint one after the other: each new strip is too low for a second picture.
        def plan(growth):
            stages = [round((y + growth * h) * height / 16) * 16]
            while stages[-1] < height - 64:
                stages.append(min(round(stages[-1] * growth / 16) * 16, height))
            stages[-1] = height  # the last one may be a little higher, never shorter than the canvas
            return stages

        best, log, crowded = None, [], False
        cuts, kind = layout.get("cuts", []), layout.get("below_kind", "ground")
        klein, copies = klein or KleinPainter(), 0
        # The painter with the sketch neither repeats the art nor adds scenes, so it starts. It cannot go on with a figure
        # that is cut off by the bottom edge: "below" is empty then, and the other painter does it.
        use_klein = bool(layout.get("below")) and klein.available()
        by_klein = False
        for n in range(tries):
            # The trace of colour saves dark edges but hurts bright ones, so take turns.
            m = 0 if use_klein else n  # tries of the first painter
            start = 1.0 if m in (1, 2) else start_noise
            s = (seed + max(m, 0) // 2) % 2**64
            # Lower strips leave no room for new figures.
            stages = plan(growth if growth > 1.05 else 1.2 if crowded else 1.4)
            staged = (m >= 2 or crowded or growth > 1.05) and len(stages) > 1
            by_klein = use_klein and n != 2  # the other painter gets one try, it repeats the art more often
            if not use_klein and n >= 2 and best[0] >= 0.9 and (kind in FLAT or all(c["edge"] == "bottom" for c in cuts)) and layout.get("ground") and klein.available():
                by_klein = True  # better ground below a cut-off body than a frame or a second picture
            staged = staged and not by_klein
            if by_klein:
                s = (seed + n) % 2**64
                image = klein.paint(canvas, outpaint_mask, s, layout["rect"], layout["ground"], headroom=layout.get("headroom", 0.10), kind=kind)
            elif staged:
                image = paint(canvas[:, :stages[0]], outpaint_mask[:, :stages[0]], start, s).to(canvas)
                for done, end in zip(stages, stages[1:]):
                    rest = image[:, -8:].mean(1, keepdim=True).expand(-1, end - done, -1, -1)
                    mask = torch.zeros_like(outpaint_mask[:, :end])
                    mask[:, done - 16:] = 1
                    image = paint(torch.cat((image, rest), 1), mask, start, s).to(canvas)
            else:
                image = paint(canvas, outpaint_mask, start, s)
            image = matched(image, layout["rect"], 14 if by_klein else 6)
            note = ""

            def rate(image):
                pic = to_pil(image)
                flaw = flaw_score(pic, layout["rect"], kind in ("air", "backdrop"))
                # A sketch leaves no room for frames and second pictures. What looks like one is a floor or a wall of the scene.
                return pic, min(flaw, 0.7) if by_klein and flaw < 0.99 else flaw

            def look(pic):
                with Detector(ollama_model, ollama_url) as detector:
                    x0, y0, w0, h0 = rect_px(layout, *pic.size)
                    return detector.new_figures(pic, (x0, y0, x0 + w0, y0 + h0), [c["edge"] for c in cuts])

            pic, score = rate(image)
            if score >= self.LIMIT:
                trimmed = without_thin_frame(image, layout["rect"])
                pic2, score2 = rate(trimmed)
                if score2 < self.LIMIT:
                    image, pic, score, note = trimmed, pic2, score2, ", thin frame removed"
            result = "fine" if score < self.LIMIT else "blank area, frame or second picture"
            if score < self.LIMIT and reject_new_figures:
                figures = look(pic)
                # One or two added figures: paint scenery over them instead of starting again.
                for again in range(0 if by_klein else 2):  # the other painter would not match, the next seed is better
                    if not figures or len(figures) > 3 or sum(f[1] for f in figures) > 0.25:
                        break
                    ax, ay, aw, ah = rect_px(layout, *pic.size)
                    if any(min(b[2], ax + aw) - max(b[0], ax) > 0 and min(b[3], ay + ah) - max(b[1], ay) > 0.1 * (b[3] - b[1])
                           for _, _, b in figures):
                        break  # grown together with the art: painting over it would leave half a body
                    mask = torch.zeros_like(outpaint_mask)
                    mh, mw = mask.shape[-2:]
                    for _, _, (x0, y0, x1, y1) in figures:
                        px, py = 0.25 * (x1 - x0) + 0.02 * pic.width, 0.08 * (y1 - y0) + 0.01 * pic.height
                        mask[..., max(int((y0 - py) / pic.height * mh), 0):int((y1 + 2 * py) / pic.height * mh) + 1,
                             max(int((x0 - px) / pic.width * mw), 0):int((x1 + px) / pic.width * mw) + 1] = 1
                    mask = mask * (outpaint_mask > 0.5)  # never touch the original art
                    # Fill the spot with its surroundings first: starting just below 1, their colours guide the new scenery.
                    hole = (mask[0].cpu().numpy() > 0.5).astype(np.uint8)
                    small = (hole.shape[1] // 4, hole.shape[0] // 4)
                    rgb = cv2.inpaint(cv2.resize(np.asarray(pic.resize(hole.shape[::-1])), small, interpolation=cv2.INTER_AREA),
                                      cv2.dilate(cv2.resize(hole, small, interpolation=cv2.INTER_NEAREST), np.ones((5, 5), np.uint8)),
                                      5, cv2.INPAINT_TELEA)
                    filled = torch.from_numpy(cv2.resize(rgb, hole.shape[::-1]).astype(np.float32) / 255).to(image)[None]
                    filled = torch.where(mask[..., None].to(image) > 0.5, filled, image)
                    painted = paint(filled, mask, 0.98 - 0.01 * again, (s + 1000 + again) % 2**64).to(image)
                    new_pic, new_score = rate(painted)
                    if new_score >= self.LIMIT:
                        continue
                    left = look(new_pic)
                    if sum(f[1] for f in left) < sum(f[1] for f in figures):
                        note += ", painted over: " + ", ".join(f[0] for f in figures)
                        image, pic, score, figures = painted, new_pic, new_score, left
                if figures:
                    # Worse than a clean picture, better than a broken one.
                    crowded, score = True, 0.76 + 0.2 * min(sum(f[1] for f in figures), 1)
                    result = "new figures: " + ", ".join(f[0] for f in figures)
            if score < self.LIMIT and reject_new_figures:
                with Detector(ollama_model, ollama_url) as detector:
                    if detector.hard_cut(pic):
                        score, result = 0.758, "hard cut below the art"
            # The painter that completes bodies knows by itself what fits below them.
            if score < self.LIMIT and reject_new_figures and by_klein and kind in FLAT:
                with Detector(ollama_model, ollama_url) as detector:
                    if detector.floor(pic):
                        score, result = 0.756, "a floor where there is none"
            if score < 0.99:
                folded = {e: v[0] for e, v in mirrored(np.asarray(pic), layout["rect"]).items() if v[0] > 0.3}
                if folded and score < self.LIMIT:
                    score, result = 0.753 + 0.002 * max(folded.values()), "mirrored rim: " + ", ".join(folded)
                if framed(np.asarray(pic), layout["rect"]):
                    score, result = 0.97, "a frame around the picture"
                edge = seam(np.asarray(pic), layout["rect"])
                if edge > 0.25:
                    score, result = max(score, 0.80 + 0.15 * edge), "the art stands out as a rectangle"
                copies = 400 if doubled(pic, layout["rect"]) else copied_parts(pic, layout["rect"])
                if copies:
                    # The more was copied, the worse, so that the least bad try is used in the end.
                    result = "parts of the art painted again" + (", " + result if score >= self.LIMIT else "")
                    score = max(score, 0.76 + min(copies, 400) / 2000)
            replaced = not by_klein and cuts and klein.available() and all(c["edge"] != "bottom" for c in cuts)  # see lower_part
            if score < self.LIMIT and kind not in ("depth", "air", "backdrop") and not replaced and bland_bottom(pic):
                # Better than added figures or frames, but worth another try.
                score, result = 0.755, "dark, empty bottom"
            if by_klein and score < self.LIMIT and (smear := self.smeared(pic, layout["rect"], kind)):
                score, result = 0.752 + 0.002 * smear, "smeared bottom"
            result += note
            log.append(f"try {n + 1}, seed {s}, {'FLUX.2 Klein from a sketch' if by_klein else f'start {start:g}'}{f', in {len(stages)} stages' if staged else ''}: {result} ({score:.2f})")
            if best is None or score < best[0]:
                best = score, image, n, by_klein
            if score < self.LIMIT:
                break
        if len(log) > 1:
            log.append(f"used: try {best[2] + 1}")
        edges = {c["edge"] for c in cuts} or {"bottom"}
        # Cut off at the bottom and elsewhere, like a hand: nothing can be exchanged without cutting into the body.
        if (not layout.get("below") and layout.get("ground") and klein.available() and not best[3]
                and (edges == {"bottom"} or "bottom" not in edges)):
            image, note = self.lower_part(best[1], canvas, outpaint_mask, layout, klein, seed, ollama_model, ollama_url)
            best = best[0], image, *best[2:]
            log.append(note)
        text = "\n".join(log)
        say("[MTG Print Art] outpaint " + text)
        return best[1], text


def rect_px(layout, w, h):
    fx, fy, fw, fh = layout["rect"]
    x, y = round(fx * w), round(fy * h)
    return x, y, min(round(fw * w), w - x), min(round(fh * h), h - y)


def upscale_to(model, image, w, h):
    """Use the upscale model only while the image is too small, then resize exactly."""
    while image.shape[2] < w * 0.95 or image.shape[1] < h * 0.95:
        before = image.shape[2]
        image = ImageUpscaleWithModel.execute(model, image)[0]
        if image.shape[2] <= before:
            break
    return np.asarray(to_pil(image).resize((w, h), Image.LANCZOS), dtype=np.float32)


SHARPEN = ["off", "light", "strong"]


class MTGFinish:
    """Upscale both layers to print size and lay the real art over the outpainting."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "outpainted": ("IMAGE",),
            "art": ("IMAGE",),
            "layout": ("MTG_LAYOUT",),
            "upscale_model": ("UPSCALE_MODEL",),
            "blend_percent": ("FLOAT", {"default": 2.5, "min": 0.2, "max": 10.0, "step": 0.1,
                                        "tooltip": "Width of the soft transition, in % of the canvas width."}),
            "match_colours": ("BOOLEAN", {"default": True}),
        }, "optional": {
            "sharpen": (SHARPEN, {"tooltip": "For art that looks muddy after upscaling."}),
        }}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, outpainted, art, layout, upscale_model, blend_percent, match_colours, sharpen="off"):
        W, H = layout["final"]
        x, y, w, h = rect_px(layout, W, H)
        top = upscale_to(upscale_model, art, w, h)
        if layout.get("faces"):  # the upscale model paints faces anew, so these are only enlarged
            top, plain = top.copy(), np.asarray(to_pil(art).resize((w, h), Image.LANCZOS), dtype=np.float32)
            for part, a in spots(layout["faces"], w, h):
                top[part] = top[part] * (1 - a) + plain[part] * a
        base = upscale_to(upscale_model, outpainted, W, H)
        if match_colours:
            under = base[y:y + h, x:x + w]
            for c in range(3):
                gain = np.clip(top[..., c].std() / max(under[..., c].std(), 1e-3), 0.85, 1.15)
                base[..., c] = (base[..., c] - under[..., c].mean()) * gain + top[..., c].mean()
        blend = max(W * blend_percent / 100, 1)
        skip = W * 0.004  # leave out the outermost pixels, often soft or framed

        def ramp(n):
            d = np.minimum(np.arange(n), np.arange(n)[::-1]).astype(np.float32)
            t = np.clip((d - skip) / blend, 0, 1)
            return t * t * (3 - 2 * t)

        alpha = (ramp(h)[:, None] * ramp(w)[None, :])[..., None]
        base[y:y + h, x:x + w] = base[y:y + h, x:x + w] * (1 - alpha) + top * alpha
        base = base.clip(0, 255) / 255.0
        if sharpen != "off":
            base = sharpen_picture(base, {"light": 0.5, "strong": 1.0}[sharpen]).clip(0, 1)
        return (torch.from_numpy(base.astype(np.float32))[None],)


class MTGRemoveMarks:
    """Paint over signatures, text and logos. With a layout, only the outpainted area is cleaned."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "model": ("MODEL",),
            "clip": ("CLIP",),
            "vae": ("VAE",),
            "control_net": ("CONTROL_NET",),
            "enabled": ("BOOLEAN", {"default": True}),
            "steps": ("INT", {"default": 4, "min": 1, "max": 50}),
            "cfg": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 10.0, "step": 0.1}),
            "ollama_model": ("STRING", {"default": DEFAULT_LLM, "tooltip": "Must be a vision model."}),
            "ollama_url": ("STRING", {"default": "http://127.0.0.1:11434"}),
            "repaint_seed": ("INT", {"default": 1, "min": 0, "max": 2**31 - 1}),
        }, "optional": {
            "layout": ("MTG_LAYOUT", {"tooltip": "Connect to clean only the outpainted area."}),
        }}

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "log")
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, image, model, clip, vae, control_net, enabled, steps, cfg, ollama_model, ollama_url,
            repaint_seed, layout=None):
        if not enabled:
            return image, "switched off"
        im, original = to_pil(image), None
        if layout:
            x, y, w, h = rect_px(layout, im.width, im.height)
            original = (x, y, x + w, y + h)
        log = []
        for n in range(3):  # painting over a mark sometimes brings new lettering, so look again
            with Detector(ollama_model, ollama_url) as detector:
                boxes, found = find_marks(im, detector, original, edges=n == 0)
            log += [f"check {n + 1}: {line}" if n else line for line in found]
            if not boxes:
                break
            im = repaint(im, boxes, model, clip, vae, control_net, steps, cfg, repaint_seed + n)
        text = "\n".join(log) or "nothing found"
        say("[MTG Print Art] signatures and logos: " + text)
        return to_tensor(im), text


def dot_pattern(im):
    """How far a regular pattern sticks out of the spectrum. Clean art stays below 8.5, print dots are above 9.5, also in dark art."""
    g = np.asarray(im.convert("L"), np.float32)
    even = cv2.GaussianBlur(g, (0, 0), 4)
    g = (g - even) / (even + 12)
    n = 128
    window = np.outer(np.hanning(n), np.hanning(n))
    y, x = np.mgrid[-n // 2:n // 2, -n // 2:n // 2]
    r = np.hypot(y, x)
    band, ring = (r > n * 0.17) & (r < n * 0.5), r.astype(int)
    peaks = []
    for top in range(0, g.shape[0] - n + 1, n // 2):
        for left in range(0, g.shape[1] - n + 1, n // 2):
            f = np.abs(np.fft.fftshift(np.fft.fft2(g[top:top + n, left:left + n] * window)))
            usual = np.array([np.median(f[ring == k]) for k in range(ring.max() + 1)])
            peaks.append(np.sort((f / np.maximum(usual[ring], 1e-6))[band])[-8:].mean())
    return float(np.median(peaks)) if peaks else 0.0


def dot_strength(im):
    """Clean art stays below 2, printed cards are above 2.5."""
    pattern = dot_pattern(im) if max(im.size) <= 1500 else 0
    return max(grain_strength(im), min(pattern / 3.8, 7.9) if pattern >= 9.5 else 0)


def grain_strength(im):
    """Fine grain in the calmest tenth of the picture. Misses print dots in dark art."""
    g = np.asarray(im.convert("L"), np.float32)
    fine = g - np.asarray(im.convert("L").filter(ImageFilter.GaussianBlur(1.2)), np.float32)
    n = 24
    h, w = g.shape[0] // n * n, g.shape[1] // n * n
    tiles = fine[:h, :w].reshape(h // n, n, w // n, n).std(axis=(1, 3))
    return float(np.percentile(tiles, 10))


class MTGRemoveDots:
    """Remove the printing dots of scanned cards: shrink until they melt together, then upscale again."""

    MODES = ["auto", "off", "light", "strong"]

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "upscale_model": ("UPSCALE_MODEL", {"tooltip": "RealESRGAN_x4plus keeps the painted look best."}),
            "mode": (cls.MODES, {"tooltip": "auto: measures the dots, leaves clean art alone."}),
        }}

    RETURN_TYPES = ("IMAGE", "STRING", "BOOLEAN")
    RETURN_NAMES = ("image", "log", "poor_source")
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, image, upscale_model, mode):
        im = to_pil(image)
        dots = dot_strength(im)
        used = mode
        if mode == "auto":
            # Large files are not card scans; there, fine grain is brushwork.
            used = "off" if dots < 2.5 or max(im.size) > 1500 else "strong" if dots >= 8 else "light"
        log = f"dot strength {dots:.1f}: " + {"off": "left as it is"}.get(used, f"print dots removed ({used})")
        say("[MTG Print Art] " + log)
        if used == "off":
            return image, log, max(im.size) < 700
        f = 0.5 if used == "strong" else 0.66
        small = im.resize((round(im.width * f), round(im.height * f)), Image.LANCZOS)
        clean = to_pil(ImageUpscaleWithModel.execute(upscale_model, to_tensor(small))[0])
        return to_tensor(clean.resize((im.width * 2, im.height * 2), Image.LANCZOS)), log, True


def more_vivid(image):
    """Stronger colours, mostly where they are dull, and more contrast."""
    x = image[..., :3].cpu().float()
    lo, hi = np.percentile(x.numpy(), (0.5, 99.5))
    x = x * 0.4 + ((x - lo) / max(hi - lo, 0.2)).clip(0, 1) * 0.6
    x = x * 0.7 + x * x * (3 - 2 * x) * 0.3
    grey = (x * torch.tensor([0.299, 0.587, 0.114])).sum(-1, keepdim=True)
    dull = 1 - (x.amax(-1, keepdim=True) - x.amin(-1, keepdim=True))
    return (grey + (x - grey) * (1 + 0.45 * dull)).clip(0, 1)


def remove_specks(im):
    """Fill small light and dark spots (dust, scratches) that stand out from calm surroundings."""
    x = np.array(im)
    k = im.width / 857
    size = max(3, round(9 * k)) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    light = cv2.cvtColor(x, cv2.COLOR_RGB2LAB)[..., 0]
    spots = np.maximum(cv2.morphologyEx(light, cv2.MORPH_TOPHAT, kernel), cv2.morphologyEx(light, cv2.MORPH_BLACKHAT, kernel))
    f = np.float32(light)
    busy = cv2.GaussianBlur(np.abs(f - cv2.GaussianBlur(f, (0, 0), 6 * k)), (0, 0), 12 * k)
    mask = ((spots > 14) & (busy < 6)).astype("uint8")
    return Image.fromarray(cv2.inpaint(x, cv2.dilate(mask, np.ones((3, 3), "uint8")), 4, cv2.INPAINT_TELEA))


class MTGRedraw:
    """Paint the art anew with FLUX.2 Klein, which sees the original as reference, and make it more vivid."""

    MODES = ["off", "poor scans only", "all cards"]
    # How much noise the redraw starts with; None paints from nothing and only looks at the original.
    # First value for scans with print dots, second for clean art, which hardly changes with the first.
    CLOSENESS = {"faithful": (0.9, 0.97), "balanced": (0.96, 0.985), "free": (None, None)}
    PROMPT = ("Redraw this worn, low quality scan of a printed fantasy card as a clean, high resolution original fantasy painting "
              "with crisp brushwork and rich fine detail{vivid}. Remove all print dots, grain, specks, dust and scratches. "
              "Keep the exact composition, every figure, pose, face, facial expression, gaze and object{colours}. "
              "Do not add or remove anything.{hints}")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "poor_source": ("BOOLEAN", {"forceInput": True}),
            # Lazy: the models are only loaded when something is redrawn.
            "model": ("MODEL", {"lazy": True}),
            "clip": ("CLIP", {"lazy": True}),
            "vae": ("VAE", {"lazy": True}),
            "redraw": (cls.MODES, {"tooltip": "Paints the whole art anew. poor scans only: art with print dots or below 700 px. "
                                              "Small details and faces can change."}),
            "vivid": ("BOOLEAN", {"default": False, "tooltip": "Stronger colours, contrast and light. Also works without redraw."}),
            "redraw_seed": ("INT", {"default": 1, "min": 0, "max": 2**31 - 1, "tooltip": "0: a new random one for every run. Another number: always the same version."}),
            "closeness": (list(cls.CLOSENESS), {"tooltip": "faithful: keeps faces and expressions, softest. balanced: sharper, eyes and "
                                                           "expressions can change. free: sharpest, invents faces it can't make out."}),
        }, "optional": {
            "original": ("IMAGE", {"tooltip": "The art before the print dots were removed."}),
            "upscale_model": ("UPSCALE_MODEL",),
            "card_info": ("STRING", {"forceInput": True, "tooltip": "Carries the hints from CARD NAME HERE."}),
        }}

    RETURN_TYPES = ("IMAGE", "STRING", "BOOLEAN")
    RETURN_NAMES = ("image", "log", "poor_source")
    FUNCTION = "run"
    CATEGORY = CATEGORY

    @classmethod
    def wanted(cls, redraw, poor_source):
        return redraw == cls.MODES[2] or (redraw == cls.MODES[1] and poor_source)

    def check_lazy_status(self, poor_source, redraw, **_):
        return ["model", "clip", "vae"] if self.wanted(redraw, poor_source) else []

    def run(self, image, poor_source, redraw, vivid, redraw_seed, closeness="faithful", original=None, upscale_model=None,
            card_info="", model=None, clip=None, vae=None):
        if not self.wanted(redraw, poor_source):
            log = "not redrawn" + (" (switched off)" if redraw == self.MODES[0] else ", the art is good enough")
            return (more_vivid(image), log + ", colours made more vivid", poor_source) if vivid else (image, log, poor_source)
        im = to_pil(image)
        source = to_pil(original) if original is not None else im
        dotted = dot_strength(source) >= 2.5
        start = self.CLOSENESS[closeness][0 if dotted else 1]
        if start and dotted and poor_source and original is not None and upscale_model is not None:
            # The redraw stays close to its template, so that must be free of dust and dots.
            im = to_pil(MTGRemoveDots().run(to_tensor(remove_specks(source)), upscale_model, "strong")[0]).resize(im.size, Image.LANCZOS)
        scale = math.sqrt(1.6e6 / (im.width * im.height))  # the size the model works best at
        w, h = (round(v * scale / 16) * 16 for v in im.size)
        hints = json.loads(card_info).get("hints", "") if card_info else ""
        ask_vivid = vivid and not start  # close to the original, the colours are made more vivid afterwards instead
        prompt = self.PROMPT.format(vivid=", vivid saturated colours, deep shadows, bright highlights and dramatic light" if ask_vivid else "",
                                    colours="" if ask_vivid else " and the colour scheme",
                                    hints=f" The painting shows: {hints}. Paint these details clearly." if hints else "")
        encoded = vae.encode(to_tensor(im.resize((w, h), Image.LANCZOS)))
        cond = ReferenceLatent.execute(nodes.CLIPTextEncode().encode(clip, prompt)[0],
                                       {"samples": encoded})[0]
        if start:
            latent, sigmas = encoded, torch.tensor([start * v for v in (1, 0.96, 0.88, 0.7, 0)])
        else:
            latent, sigmas = EmptyFlux2LatentImage.execute(w, h)[0]["samples"], Flux2Scheduler.execute(4, w, h)[0]
        out = comfy.sample.sample_custom(model, comfy.sample.prepare_noise(latent, redraw_seed), 1.0, comfy.samplers.sampler_object("euler"),
                                         sigmas, cond, cond, latent, seed=redraw_seed)
        new = to_pil(vae.decode(out)).resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
        log = f"redrawn ({closeness}, {'print dots' if dotted else 'clean art'}{', with hints' if hints else ''}, seed {redraw_seed})" + (", more vivid" if vivid else "")
        say("[MTG Print Art] " + log)
        new = to_tensor(new)
        return more_vivid(new) if vivid and start else new, log, False


class MTGRefine:
    """Very gentle image-to-image pass that turns the leftovers of a poor scan back into clean paint."""

    MODES = ["auto", "always", "off"]
    PROMPT = "Detailed fantasy painting, crisp clean brushwork, fine natural detail."
    AVOID = "print dots, halftone, canvas texture, noise, grain, blurry, jpeg artifacts"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "model": ("MODEL",),
            "clip": ("CLIP",),
            "vae": ("VAE",),
            "poor_source": ("BOOLEAN", {"forceInput": True}),
            "mode": (cls.MODES, {"tooltip": "auto: only for dotted or very small art."}),
            "strength": ("FLOAT", {"default": 0.08, "min": 0.01, "max": 0.5, "step": 0.01,
                                   "tooltip": "0.05 subtle, 0.08 recommended. From about 0.2 on, faces change."}),
            "steps": ("INT", {"default": 3, "min": 1, "max": 30}),
            "cfg": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 10.0, "step": 0.1}),
            "refine_seed": ("INT", {"default": 1, "min": 0, "max": 2**31 - 1}),
        }}

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "log")
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, image, model, clip, vae, poor_source, mode, strength, steps, cfg, refine_seed):
        if mode == "off" or (mode == "auto" and not poor_source):
            return image, "switched off" if mode == "off" else "not needed, the art is good enough"
        im = to_pil(image)
        scale = math.sqrt(1.6e6 / (im.width * im.height))  # the size the model works best at
        if scale < 1:
            return image, "not needed, the art is already large"
        size = [round(v * scale / 16) * 16 for v in im.size]
        pixels = to_tensor(im.resize(size, Image.LANCZOS))
        enc = nodes.CLIPTextEncode()
        out = nodes.common_ksampler(model, refine_seed, steps, cfg, "euler", "simple",
                                    enc.encode(clip, self.PROMPT)[0], enc.encode(clip, self.AVOID)[0],
                                    {"samples": vae.encode(pixels)}, denoise=strength)[0]
        px = vae.decode(out["samples"])
        new = to_pil(px.reshape(-1, *px.shape[-3:]))
        new = new.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
        return to_tensor(new), f"refined at strength {strength:.2f}"


class MTGKeepFaces:
    """Switch: put the faces of the original art back after redraw and refine, and tell the upscaler to leave them alone."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "The art after redraw and refine."}),
            "source": ("IMAGE", {"tooltip": "The art before them. The faces are taken from here."}),
            "keep_faces": ("BOOLEAN", {"forceInput": True}),
            "ollama_model": ("STRING", {"forceInput": True}),
            "ollama_url": ("STRING", {"forceInput": True}),
        }}

    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("image", "faces", "log")
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, image, source, keep_faces, ollama_model, ollama_url):
        if not keep_faces:
            return image, "", "switched off, faces are processed like the rest"
        art = to_pil(source)
        with Detector(ollama_model, ollama_url) as detector:
            found = find_faces(art, detector)
        if not found:
            log = "no face found, the whole art is processed as usual"
        else:
            log = f"{len(found)} left as in the original: " + ", ".join(whose for whose, _ in found)
            size = image.shape[2], image.shape[1]
            old = np.asarray(art.resize(size, Image.LANCZOS))
            image = torch.from_numpy(put_back(np.asarray(to_pil(image)), old, [box for _, box in found]).astype(np.float32) / 255)[None]
        say("[MTG Print Art] faces: " + log)
        return image, json.dumps([box for _, box in found]), log


class MTGFramePreview:
    """Show the picture under a sketched borderless frame. For checking only, never saved."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "layout": ("MTG_LAYOUT",),
            "card_info": ("STRING", {"forceInput": True}),
        }}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, image, layout, card_info):
        info = json.loads(card_info)
        im = to_pil(image)
        im = im.resize((900, 1200), Image.LANCZOS).convert("RGBA")
        cx, cy, cw, ch = (v * s for v, s in zip(layout["card"], (900, 1200, 900, 1200)))

        def box(key):
            a, b, c, d = FRAME[key]
            return cx + a * cw, cy + b * ch, cx + c * cw, cy + d * ch

        top = Image.new("RGBA", im.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(top)
        d.rectangle((0, cy + FRAME["black_from"] * ch, 900, 1200), fill=(0, 0, 0, 215))
        d.rectangle(box("rules"), fill=(20, 20, 24, 170), outline=(225, 200, 120, 255), width=3)
        for key, text in (("title", info["name"]), ("type", info["type_line"].replace("\u2014", "-"))):
            b = box(key)
            d.rounded_rectangle(b, 22, fill=(35, 35, 42, 235), outline=(225, 200, 120, 255), width=3)
            size = 32
            while size > 12 and d.textlength(text, ImageFont.load_default(size)) > b[2] - b[0] - 50:
                size -= 1
            d.text((b[0] + 25, (b[1] + b[3]) / 2), text, font=ImageFont.load_default(size), fill="white", anchor="lm")
        # Shade the bleed and mark the cut line.
        shade = Image.new("L", im.size, 130)
        ImageDraw.Draw(shade).rounded_rectangle((cx, cy, cx + cw, cy + ch), 36, fill=0)
        im.alpha_composite(top)
        im.paste((255, 255, 255, 255), (0, 0), shade)
        ImageDraw.Draw(im).rounded_rectangle((cx, cy, cx + cw, cy + ch), 36, outline=(255, 40, 40, 255), width=2)
        return (to_tensor(im),)


class MTGSavePrint:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "layout": ("MTG_LAYOUT",),
            "file_name": ("STRING", {"forceInput": True}),
            "subfolder": ("STRING", {"default": "MTG"}),
        }, "optional": {
            "card_info": ("STRING", {"forceInput": True, "tooltip": "Stores the artist credit in the file."}),
        }}

    RETURN_TYPES = ()
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY

    def run(self, image, layout, file_name, subfolder, card_info=None):
        im, dpi = to_pil(image), layout["dpi"]
        folder, name, _, sub, _ = folder_paths.get_save_image_path(
            f"{subfolder}/{file_name}", folder_paths.get_output_directory(), im.width, im.height)
        file = next_file(folder, name)
        credit = PngInfo()
        if card_info:
            info = json.loads(card_info)
            credit.add_itxt("Title", info["name"])
            credit.add_itxt("Author", info["artist"])
            credit.add_itxt("Copyright", "Card artwork: Wizards of the Coast LLC and the artist. Extended for private use.")
            credit.add_itxt("Source", f"{info['source']} {info['set'].upper()} #{info['num']}")
        # For the check of finished cards: where the original art lies.
        credit.add_itxt("Layout", json.dumps({"rect": [round(v, 5) for v in layout["rect"]]}))
        im.save(os.path.join(folder, file), dpi=(dpi, dpi), compress_level=4, pnginfo=credit)
        say(f"[MTG Print Art] saved {os.path.join(folder, file)}")
        return {"ui": {"images": [{"filename": file, "subfolder": sub, "type": "output"}]}}


class MTGQuality:
    """One switch for all values that make the big model fast or thorough."""

    #            lora_strength, steps, cfg, start_noise, refine_steps
    VALUES = {"fast": (1.0, 4, 1.0, 0.985, 3), "high (slower)": (0.0, 20, 2.5, 0.99, 5)}
    MODES = list(VALUES)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"quality": (cls.MODES, {"default": "fast"})}}

    RETURN_TYPES = ("FLOAT", "INT", "FLOAT", "FLOAT", "INT")
    RETURN_NAMES = ("lora_strength", "steps", "cfg", "start_noise", "refine_steps")
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, quality):
        return self.VALUES[quality]


class MTGSettings:
    """All useful options in one place. Every option is an output, linked to the nodes that use it."""

    OPTIONS = {
        # name: (type, extra)
        "redraw": (MTGRedraw.MODES, {"default": "poor scans only", "tooltip": "Paint the art anew. poor scans only: art with print dots or below 700 px."}),
        "closeness": (list(MTGRedraw.CLOSENESS), {"default": "balanced", "tooltip": "For redraw. faithful keeps faces, balanced is sharper, free is sharpest but invents details."}),
        "redraw_seed": ("INT", {"default": 1, "min": 0, "max": 2**31 - 1, "tooltip": "For redraw. 0: a new random one for every run and every card. Another number: always the same version. The log shows which one was used."}),
        "vivid": ("BOOLEAN", {"default": False, "tooltip": "Stronger colours and contrast, also without redraw."}),
        "remove_print_dots": (MTGRemoveDots.MODES, {"tooltip": "For scanned cards. auto measures the dots and leaves clean art alone."}),
        "refine": (MTGRefine.MODES, {"tooltip": "Gentle repaint so that details get clear. auto: only for dotted or very small art."}),
        "remove_signatures": ("BOOLEAN", {"default": True, "tooltip": "Paint over signatures, logos and text, in the art and in the new areas."}),
        "reject_new_figures": ("BOOLEAN", {"default": True, "tooltip": "Try again when the model adds people or creatures around the art."}),
        "tries": ("INT", {"default": 4, "min": 1, "max": 8, "tooltip": "Most outpainting attempts per card. More is slower."}),
        "min_sides_percent": ("FLOAT", {"default": 10.0, "min": 0.0, "max": 100.0, "step": 0.5, "tooltip": "Least new picture left and right, each, in % of the art's width."}),
        "min_top_bottom_percent": ("FLOAT", {"default": 20.0, "min": 0.0, "max": 100.0, "step": 0.5, "tooltip": "Least new picture on top and bottom, each, in % of the art's height."}),
        "motif_position": (LAYOUTS, {"tooltip": "borderless card: motif between title bar and type line."}),
        "print_height_mm": ("FLOAT", {"default": 88.0, "min": 20.0, "max": 1000.0, "step": 0.5, "tooltip": "Height after cutting. 88 mm = card."}),
        "bleed_mm": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 20.0, "step": 0.5, "tooltip": "Extra picture above and below the cut line."}),
        "dpi": ("INT", {"default": 1200, "min": 150, "max": 2400, "step": 50}),
        "match_colours": ("BOOLEAN", {"default": True, "tooltip": "Adjust the new areas to the colours of the art."}),
        "use_mtgpics": ("BOOLEAN", {"default": True, "tooltip": "Search MTGPics for larger art. Off: Scryfall only."}),
        "subfolder": ("STRING", {"default": "MTG", "tooltip": "Folder inside the output folder."}),
        "ollama_model": ("STRING", {"default": DEFAULT_LLM, "tooltip": "Must be a vision model."}),
        "ollama_url": ("STRING", {"default": "http://127.0.0.1:11434"}),
        "extra_prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "Optional wishes for the new areas."}),
        # New options go to the end, so that saved workflows keep their values and links.
        "choose": (CHOOSE, {"default": "off", "tooltip": "Paint several versions to choose from. They appear in the box \"Choose a version\". Only the one you click is upscaled and saved. Also for card lists."}),
        "versions": ("INT", {"default": 4, "min": 2, "max": 8, "tooltip": "How many versions to choose from."}),
        "sharpen": (SHARPEN, {"tooltip": "For art that looks muddy after upscaling."}),
        "universes_beyond": (UB_MODES, {"default": UB_MODES[0], "tooltip":
                             "Art from other universes (Marvel, Final Fantasy, Fallout ...). allow: the largest art wins, whatever it shows. "
                             "only if no other art: used when MTGPics has no other art of the card. "
                             "only if no other printing: rather a small picture from Scryfall, except for cards that exist only as Universes Beyond. "
                             "never: these cards stop with a message."}),
        "exclude_sets": ("STRING", {"default": "", "tooltip": "Set codes whose art is not used, separated by commas, e.g. SLZ, SLD. "
                                    "The Zeta Set (SLZ) works too. A card that is in no other set stops with a message."}),
        "keep_faces": ("BOOLEAN", {"default": False, "tooltip": "On: faces stay as in the original art. Redraw, refine and the AI upscaler leave them out. "
                                   "With small art they get softer than the rest."}),
        "quality": (MTGQuality.MODES, {"default": "fast", "tooltip": "How the new areas are painted. fast: 4 steps with the Lightning LoRA. "
                                       "high: 20 steps without it, often closer to the style of the art."}),
    }

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": dict(cls.OPTIONS)}

    RETURN_TYPES = tuple(kind for kind, _ in OPTIONS.values())
    RETURN_NAMES = tuple(OPTIONS)
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, **options):
        return tuple(options[name] for name in self.OPTIONS)


PICTURE_TYPES = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")


def post_pictures(text):
    """The files meant by the lines: a file, a folder, a pattern with *, or the name of a finished card."""
    uploads = os.path.join(folder_paths.get_input_directory(), "mtg_post")
    cards = os.path.join(folder_paths.get_output_directory(), "MTG")
    found, missing = [], []
    for line in text.splitlines():
        line = line.strip().strip('"')
        if not line:
            continue
        files = []
        for path in (os.path.join(uploads, line), os.path.join(cards, line)):  # an absolute line stays as it is
            if os.path.isfile(path):
                files = [path]
            elif os.path.isdir(path):
                files = [os.path.join(path, n) for n in sorted(os.listdir(path))]
            elif "*" in line:
                files = sorted(glob.glob(path.replace("[", "[[]")))  # file names contain [SET]
            files = [p for p in files if os.path.isfile(p) and p.lower().endswith(PICTURE_TYPES)]
            if files:
                break
        if not files and not os.path.isabs(line):
            stem = re.sub(r"\.\w{3,4}$", "", line)
            same = finished_cards(cards, stem)
            files = [max(same, key=os.path.getmtime)] if same else []
        if not files:
            missing.append(line)
        found += [os.path.normpath(p) for p in files if os.path.normpath(p) not in found]
    if missing:
        raise ValueError("No picture found for: " + ", ".join(missing))
    if not found:
        raise ValueError("Choose at least one picture.")
    return found


class MTGPostPictures:
    """Pictures for the post-processing, one job each."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "pictures": ("STRING", {"default": "", "multiline": True, "placeholder":
                         "One per line, or use the button below / drop files here:\n\nAfterlife from the Loam\n"
                         "Jeleva_Nephalia_s_Scourge-04_x4.png\nF:\\Pictures\\art.jpg\nF:\\Pictures\\folder"}),
        }, "hidden": {"prompt": "PROMPT", "node_id": "UNIQUE_ID", "workflow": "EXTRA_PNGINFO"}}

    @classmethod
    def IS_CHANGED(cls, pictures, **_):
        try:
            files = post_pictures(pictures)
        except ValueError:
            return float("nan")
        return float("nan") if len(files) > 1 else file_times(files)

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "picture_info")
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, pictures, prompt=None, node_id=None, workflow=None):
        files = post_pictures(pictures)
        for file in files[1:]:
            queue_job(prompt, node_id, {"pictures": file}, workflow, os.path.basename(file))
        im = Image.open(files[0])
        info = {"file": files[0], "dpi": round(float(im.info.get("dpi", (300, 300))[0])) or 300,
                "text": {k: str(im.info[k]) for k in ("Title", "Author", "Copyright", "Source", "Layout") if k in im.info}}
        say(f"[MTG Print Art] post-processing {files[0]}" + (f", {len(files) - 1} more queued" if len(files) > 1 else ""))
        return to_tensor(ImageOps.exif_transpose(im)), json.dumps(info)


class MTGHighlightColor:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "color": ("STRING", {"default": "", "placeholder": "empty = automatic", "tooltip":
                      "Empty: the color that works best as an accent is chosen for each picture. Otherwise "
                      + ", ".join(COLORS) + ", a code like #c01020 or a hue from 0 to 360. Several are possible: red, gold"}),
            "color_range": ("INT", {"default": 20, "min": 5, "max": 90, "tooltip":
                            "How far neighboring colors are kept too. 10: only that shade. 20: red without orange. 35: red to orange."}),
            "ignore_pale": ("FLOAT", {"default": 0.06, "min": 0.0, "max": 0.3, "step": 0.01, "tooltip":
                            "Colors paler than this turn gray. Raise it to lose skin tones, lower it to keep faint colors."}),
            "color_strength": ("FLOAT", {"default": 1.15, "min": 0.5, "max": 2.0, "step": 0.05, "tooltip": "1 = as in the original."}),
            "gray_contrast": ("FLOAT", {"default": 1.1, "min": 0.7, "max": 1.6, "step": 0.05, "tooltip": "1 = as in the original."}),
        }}

    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("image", "label", "log")
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, image, color, color_range, ignore_pale, color_strength, gray_contrast):
        rgb = image[0, ..., :3].cpu().float().numpy()
        out, colors, kept = highlight(rgb, color, color_range, max(ignore_pale, 0.001), color_strength, gray_contrast)
        names = list(dict.fromkeys(n for n, _ in colors))
        if not names:
            log = "No color found, the picture is plain grayscale."
        else:
            log = f"Kept {', '.join(names)}{'' if color.strip() else ' (chosen automatically)'} in {kept:.2%} of the picture."
            if kept < 0.0005:
                log += " That is almost nothing: try a lower ignore_pale (0.02) for pale shades, or another color."
        say("[MTG Print Art] " + log)
        return torch.from_numpy(out)[None], "_".join(names) or "gray", log


class MTGSavePost:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "picture_info": ("STRING", {"forceInput": True}),
            "label": ("STRING", {"forceInput": True}),
            "subfolder": ("STRING", {"default": "MTG_highlight", "tooltip": "Folder inside the output folder."}),
        }}

    RETURN_TYPES = ()
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY

    def run(self, image, picture_info, label, subfolder):
        info = json.loads(picture_info)
        stem = os.path.splitext(os.path.basename(info["file"]))[0]
        end = "_x4" if stem.endswith("_x4") else ""
        stem = f"{stem.removesuffix('_x4')}_{label}"
        folder, name, _, sub, _ = folder_paths.get_save_image_path(f"{subfolder}/{stem}", folder_paths.get_output_directory())
        file, n = f"{name}{end}.png", 2
        while os.path.exists(os.path.join(folder, file)):
            file, n = f"{name}_{n}{end}.png", n + 1
        text = PngInfo()
        for key, value in info["text"].items():
            text.add_itxt(key, value)
        to_pil(image).save(os.path.join(folder, file), dpi=(info["dpi"],) * 2, compress_level=4, pnginfo=text)
        say(f"[MTG Print Art] saved {os.path.join(folder, file)}")
        return {"ui": {"images": [{"filename": file, "subfolder": sub, "type": "output"}]}}


WEB_DIRECTORY = "./web"
NODE_CLASS_MAPPINGS = {
    "MTGPostPictures": MTGPostPictures,
    "MTGHighlightColor": MTGHighlightColor,
    "MTGSavePost": MTGSavePost,
    "MTGSettings": MTGSettings,
    "MTGCardList": MTGCardList,
    "MTGArtFinder": MTGArtFinder,
    "MTGMotifPrompt": MTGMotifPrompt,
    "MTGCanvas": MTGCanvas,
    "MTGOutpaint": MTGOutpaint,
    "MTGFinish": MTGFinish,
    "MTGSavePrint": MTGSavePrint,
    "MTGRemoveMarks": MTGRemoveMarks,
    "MTGRemoveDots": MTGRemoveDots,
    "MTGFramePreview": MTGFramePreview,
    "MTGRefine": MTGRefine,
    "MTGQuality": MTGQuality,
    "MTGKeepFaces": MTGKeepFaces,
    "MTGRedraw": MTGRedraw,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "MTGPostPictures": "1. MTG Post Pictures",
    "MTGHighlightColor": "2. MTG Highlight Color",
    "MTGSavePost": "3. MTG Save Post-Processed",
    "MTGSettings": "MTG Settings",
    "MTGCardList": "MTG Card List + Art Folder",
    "MTGArtFinder": "1. MTG Art Finder",
    "MTGMotifPrompt": "2. MTG Motif + Prompt (Ollama)",
    "MTGCanvas": "3. MTG 3:4 Canvas",
    "MTGOutpaint": "4. MTG Outpaint",
    "MTGFinish": "5. MTG Upscale + Blend",
    "MTGSavePrint": "6. MTG Save with DPI",
    "MTGRemoveMarks": "MTG Remove Signatures + Logos",
    "MTGRemoveDots": "MTG Remove Print Dots",
    "MTGFramePreview": "MTG Card Frame Preview",
    "MTGRefine": "MTG Refine Poor Scans",
    "MTGQuality": "MTG Quality (fast / high)",
    "MTGKeepFaces": "MTG Keep Faces",
    "MTGRedraw": "MTG Redraw + Vivid",
}

from . import extras  # noqa: E402  (uses the helpers above)

if getattr(PromptServer, "instance", None) is not None:
    PromptServer.instance.add_on_prompt_handler(before_queue)
NODE_CLASS_MAPPINGS.update({key: cls for key, (cls, _) in extras.NAMES.items()})
NODE_DISPLAY_NAME_MAPPINGS.update({key: title for key, (_, title) in extras.NAMES.items()})
