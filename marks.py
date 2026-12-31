"""Find signatures, text and logos with a local vision model and paint over them.

Detection works in two steps, because each fails alone: the whole picture gives
reliable but rough positions, and a magnified crop around each hit gives the exact
position and weeds out false alarms. Faint or stylised text along the top and bottom
of the original art is too small for the first step, so there a magnified search is added.
"""
import base64
import io
import json

import numpy as np
import requests
import torch
from PIL import Image, ImageFilter

import comfy.model_management
import nodes
from comfy_extras.nodes_controlnet import ControlNetInpaintingAliMamaApply

from .scene import FLOOR, FLOOR_SCHEMA, PARTS, PARTS_SCHEMA

SCHEMA = {
    "type": "object",
    "properties": {"marks": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": ["signature", "monogram", "text", "logo", "watermark"]},
            "reads": {"type": "string"},
            "box_2d": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4},
        },
        "required": ["kind", "reads", "box_2d"]}}},
    "required": ["marks"],
}
KINDS = ("artist signature, monogram, initials, date, website address, copyright line, company logo, watermark. ")
FORMAT = ("Give box_2d as [ymin, xmin, ymax, xmax] from 0 to 1000, tight around the mark. Ordinary brushstrokes, grass, "
          "cracks, ornaments and runes in the scene are not marks. If there is none, return an empty list.")
WHOLE = ("Find every mark that was put on top of this painting and is not part of the painted scene: " + KINDS +
         "They are small and often faint, usually near an edge or corner. " + FORMAT)
DETAIL = ("This is a magnified part of a painting. Find every mark that was put on top of this painting and is not part "
          "of the painted scene: " + KINDS + FORMAT)
FILL = ("Seamless continuation of the surrounding painting: the same background, brushwork, colours and texture, "
        "calm empty area without any object")
AVOID = "text, letters, numbers, signature, watermark, logo, symbol, frame, new object, person, blurry"


FIGURE_SCHEMA = {
    "type": "object",
    "properties": {"figures": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "label": {"type": "string"},
            "kind": {"type": "string", "enum": ["person", "creature", "object"]},
            "box_2d": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4},
        },
        "required": ["label", "kind", "box_2d"]}}},
    "required": ["figures"],
}
FIGURES = ("List the people and creatures in this painting that are large or stand on their own, at most 12, the lowest ones in "
           "the picture first. Give each a short label and box_2d as [ymin, xmin, ymax, xmax] from 0 to 1000, tight around the "
           "whole visible body including the legs. Statues, faces in clouds and ghostly giant figures count too. Leave out plants, "
           "rocks, buildings, furniture and tiny figures in the distance.")


CUT_SCHEMA = {
    "type": "object",
    "properties": {
        "what_changes": {"type": "string"},
        "verdict": {"type": "string", "enum": ["continues", "hard cut"]},
        "score": {"type": "integer", "minimum": 0, "maximum": 10},
    },
    "required": ["what_changes", "verdict", "score"],
}
CUT = """The lower part of this picture was painted later, below the original art. A good extension goes on with the same ground, material, colours, light and brushwork, so nobody can tell where it begins. A bad one is a hard cut: a different place, a new horizon line, an empty panel or frame, a second picture, or a clearly different drawing style.
- what_changes: what differs between the middle and the lowest third, in up to 15 words.
- verdict: "continues" or "hard cut".
- score: 0 (obviously another picture) to 10 (seamless)."""


END_SCHEMA = {"type": "object", "properties": {"figure": {"type": "string"}, "box_2d": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4}},
              "required": ["figure", "box_2d"]}
END = ("This is the lower part of a painting. The upper edge cuts through the main person or creature. Give the bounding box of the part of "
       "its body that you see here as box_2d [ymin, xmin, ymax, xmax], each 0-1000, including legs, feet, tail and clothing down to the "
       "lowest hem, but not its shadow, the ground or steps.")


class Detector:
    def __init__(self, model, url):
        self.model, self.url = model, url.rstrip("/")

    def __enter__(self):
        # Ollama and ComfyUI share the GPU.
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()
        return self

    def __exit__(self, *_):
        try:
            requests.post(self.url + "/api/generate", json={"model": self.model, "keep_alive": 0}, timeout=30)
        except requests.RequestException:
            pass

    def chat(self, image, prompt, schema, key, length):
        """Ask about the image and return the list `key` of the answer."""
        im = image.copy()
        s = 1024 / max(im.size)
        im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "PNG")
        try:
            r = requests.post(self.url + "/api/chat", timeout=180, json={
                "model": self.model, "stream": False, "think": False, "format": schema, "keep_alive": "1m",
                "options": {"temperature": 0, "num_ctx": 4096, "num_predict": length},
                "messages": [{"role": "user", "content": prompt,
                              "images": [base64.b64encode(buf.getvalue()).decode()]}]})
        except requests.ConnectionError as e:
            raise RuntimeError(f"Ollama is not reachable at {self.url}. Start the Ollama app and try again.") from e
        if not r.ok:
            raise RuntimeError(f"Ollama error {r.status_code}: {r.text[:300]}")
        try:
            return json.loads(r.json()["message"]["content"])[key]
        except (ValueError, KeyError):
            print("[MTG Print Art] unreadable detection answer, ignored")
            return []

    def new_figures(self, image, rect, cuts=()):
        """(label, share of the picture, box) of the people and creatures that stand (almost) entirely outside `rect`, the original art.

        Not reported: figures that start in the art and go on below it, a row or crowd that goes on to its left and right, and
        bodies that were completed on purpose because the edges in `cuts` cut through them."""""
        reach = 0.03 * image.height

        def completed(x0, y0, x1, y1):
            beside = min(x1, rect[2]) > max(x0, rect[0]), min(y1, rect[3]) > max(y0, rect[1])
            return ("top" in cuts and beside[0] and y0 < rect[1] <= y1 + reach
                    or "left" in cuts and beside[1] and x0 < rect[0] <= x1 + reach or "right" in cuts and beside[1] and x0 - reach <= rect[2] < x1)
        own, out = [], []
        for f in self.chat(image, FIGURES, FIGURE_SCHEMA, "figures", 1000):
            y0, x0, y1, x1 = (v / 1000 * s for v, s in zip(f["box_2d"], (image.height, image.width) * 2))
            area = (x1 - x0) * (y1 - y0)
            if f["kind"] == "object" or area <= 0 or y1 - y0 < 0.1 * image.height:
                continue
            inside = max(0, min(x1, rect[2]) - max(x0, rect[0])) * max(0, min(y1, rect[3]) - max(y0, rect[1]))
            begins_inside = rect[0] <= (x0 + x1) / 2 <= rect[2] and rect[1] <= y0 <= rect[3] - 0.08 * (rect[3] - rect[1])
            if inside < 0.3 * area and not begins_inside and not completed(x0, y0, x1, y1):
                out.append((f["label"][:40], area / (image.width * image.height), (x0, y0, x1, y1)))
            else:
                own.append(y1 - y0)
        if len(own) < 2 or len(own) + len(out) < 4:
            return out

        def in_row(box):
            beside = not rect[0] <= (box[0] + box[2]) / 2 <= rect[2]
            return beside and rect[1] <= box[1] <= rect[3] and box[3] - box[1] <= 1.2 * max(own)
        return [f for f in out if not in_row(f[2])]

    def bottoms(self, image):
        """(top, bottom) of every person and creature, as fractions."""
        return [(f["box_2d"][0] / 1000, f["box_2d"][2] / 1000) for f in self.chat(image, FIGURES, FIGURE_SCHEMA, "figures", 1000)
                if f["kind"] != "object"]

    def body(self, image):
        """Box of the main figure as fractions (x0, y0, x1, y1), or None."""
        box = self.chat(image, END, END_SCHEMA, "box_2d", 300)
        if not isinstance(box, list) or len(box) != 4:
            return None
        y0, x0, y1, x1 = (min(max(v, 0), 1000) / 1000 for v in box)
        return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)

    def bodies(self, image, line):
        """True if a body, a foot or an animal was painted into the area below the row `line` (as a fraction)."""
        strip = image.crop((0, round(line * image.height), image.width, image.height))
        return self.chat(strip, PARTS, PARTS_SCHEMA, "answer", 200) == "body or animal"

    def floor(self, image):
        """True if the lowest part shows a floor or ground."""
        return self.chat(image.crop((0, image.height // 2, image.width, image.height)), FLOOR, FLOOR_SCHEMA, "answer", 200) == "floor"

    def hard_cut(self, image):
        """True if the bottom looks like another picture, both in the whole picture and in its lower part."""
        for part in (image, image.crop((0, int(image.height * 0.4), image.width, image.height))):
            score = self.chat(part, CUT, CUT_SCHEMA, "score", 300)
            if not isinstance(score, int) or score > 3:
                return False
        return True

    def ask(self, image, prompt):
        """Return [(label, (x0, y0, x1, y1))] in pixels of the given image."""
        out = []
        for m in self.chat(image, prompt, SCHEMA, "marks", 600):
            y0, x0, y1, x1 = (min(max(v, 0), 1000) / 1000 for v in m["box_2d"])
            x0, x1, y0, y1 = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)
            # A "mark" that covers much of the picture is a misunderstanding.
            if x1 - x0 < 0.003 or y1 - y0 < 0.003 or (x1 - x0) * (y1 - y0) > 0.15:
                continue
            out.append((f"{m['kind']} '{m['reads'][:40]}'",
                        (x0 * image.width, y0 * image.height, x1 * image.width, y1 * image.height)))
        return out


def square_around(box, side, w, h):
    side = int(min(side, w, h))
    x = int(min(max((box[0] + box[2]) / 2 - side / 2, 0), w - side))
    y = int(min(max((box[1] + box[3]) / 2 - side / 2, 0), h - side))
    return x, y, side


def merge(boxes, gap):
    """Join boxes that touch or nearly touch, e.g. a name and the year below it."""
    boxes = [list(b) for b in boxes]
    i = 0
    while i < len(boxes):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            if a[0] - gap < b[2] and b[0] - gap < a[2] and a[1] - gap < b[3] and b[1] - gap < a[3]:
                boxes[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                del boxes[j]
                i = -1
                break
        i += 1
    return boxes


def edge_tiles(w, h):
    """Overlapping squares along the top and bottom edge."""
    side = round(min(w, h) * 0.42)
    n = -(-(w - side) // round(side * 0.8)) + 1
    return [(round((w - side) * i / (n - 1)), y, side) for y in (0, h - side) for i in range(n)]


def find_marks(image, detector, original=None, edges=True):
    """Exact boxes of all marks. `original` is the rect of the untouched art, which is left out."""
    w, h = image.size
    unit = max(w, h) / 1536
    boxes, log = [], []

    def look_closer(rough, zoom):
        x, y, side = square_around(rough, max(max(rough[2] - rough[0], rough[3] - rough[1]), 110 * unit) * zoom, w, h)
        return [(lb, (x + b[0], y + b[1], x + b[2], y + b[3]))
                for lb, b in detector.ask(image.crop((x, y, x + side, y + side)), DETAIL)]

    for label, rough in detector.ask(image, WHOLE):
        exact = look_closer(rough, 2.2)
        if not exact:
            log.append(f"ignored, not confirmed up close: {label}")
        for lb, b in exact:
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            if original and original[0] < cx < original[2] and original[1] < cy < original[3]:
                continue
            boxes.append(b)
            log.append("removed: " + lb)
    for x, y, side in edge_tiles(w, h) if edges and original is None else []:
        for label, b in detector.ask(image.crop((x, y, x + side, y + side)), DETAIL):
            # Up close, brushstrokes often pass for single letters, so only words count here.
            if sum(c.isalnum() for c in label.split("'", 1)[1]) < 4:
                continue
            rough = (x + b[0], y + b[1], x + b[2], y + b[3])
            cx, cy = (rough[0] + rough[2]) / 2, (rough[1] + rough[3]) / 2
            if any(k[0] < cx < k[2] and k[1] < cy < k[3] for k in boxes):
                continue
            exact = [e for e in look_closer(rough, 1.5) if e[1][0] < rough[2] and rough[0] < e[1][2]
                     and e[1][1] < rough[3] and rough[1] < e[1][3]]
            if exact:
                boxes += [rough] + [e[1] for e in exact]
                log.append("removed: " + label)
    pad = 9 * unit
    boxes = [(max(b[0] - pad, 0), max(b[1] - pad, 0), min(b[2] + pad, w), min(b[3] + pad, h)) for b in boxes]
    return merge(boxes, pad), list(dict.fromkeys(log))


def repaint(image, boxes, model, clip, vae, control_net, steps, cfg, seed):
    enc = nodes.CLIPTextEncode()
    positive, negative = enc.encode(clip, FILL)[0], enc.encode(clip, AVOID)[0]
    w, h = image.size
    for box in boxes:
        x, y, side = square_around(box, max(max(box[2] - box[0], box[3] - box[1]) * 2.6, max(w, h) * 0.28), w, h)
        work = 1024
        crop = image.crop((x, y, x + side, y + side))
        s = work / side
        pixels = torch.from_numpy(np.asarray(crop.resize((work, work), Image.LANCZOS), np.float32) / 255)[None]
        bx = [round((box[0] - x) * s), round((box[1] - y) * s), round((box[2] - x) * s), round((box[3] - y) * s)]
        mask = torch.zeros((1, work, work))
        g = 12  # repaint a little more than is pasted back, so the blend lies on new picture
        mask[:, max(bx[1] - g, 0):bx[3] + g, max(bx[0] - g, 0):bx[2] + g] = 1
        cond = ControlNetInpaintingAliMamaApply.execute(positive, negative, control_net, vae, pixels, mask, 1.0, 0.0, 1.0)
        latent = {"samples": vae.encode(pixels), "noise_mask": mask[:, None]}
        out = nodes.common_ksampler(model, seed, steps, cfg, "euler", "simple", cond[0], cond[1], latent)[0]
        px = vae.decode(out["samples"])
        px = px.reshape(-1, *px.shape[-3:])[0].cpu().float().numpy()
        new = Image.fromarray((px * 255).round().clip(0, 255).astype(np.uint8)).resize((side, side), Image.LANCZOS)
        alpha = Image.new("L", (side, side), 0)
        alpha.paste(255, tuple(round(v / s) for v in bx))
        image.paste(new, (x, y), alpha.filter(ImageFilter.GaussianBlur(max(5 / s, 1))))
    return image
