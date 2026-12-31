"""Grayscale with one highlight color left. Works in OKLab, where equal hue distances look about equal."""
import re

import cv2
import numpy as np

# Hue angles in OKLab, set to how these colors look in paintings rather than on a screen.
COLORS = {"red": 27, "orange": 55, "gold": 80, "yellow": 100, "lime": 122, "green": 145, "teal": 185,
          "cyan": 210, "blue": 255, "purple": 305, "magenta": 335, "pink": 2}
ALIASES = {"crimson": "red", "scarlet": "red", "amber": "gold", "golden": "gold", "turquoise": "teal", "violet": "purple",
           "rot": "red", "gelb": "yellow", "gruen": "green", "grün": "green", "blau": "blue", "lila": "purple",
           "violett": "purple", "türkis": "teal", "tuerkis": "teal", "rosa": "pink"}
# How light a shade is does not matter, only its hue.
SHADES = {"light", "pale", "bright", "dark", "deep", "hell", "dunkel", "helles", "dunkles"}
GRAYS = {"gray", "grey", "grau", "black", "white", "schwarz", "weiss", "weiß"}
FROM_RGB = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                     [0.0883024619, 0.2817188376, 0.6299787005]], np.float32)
TO_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                   [0.0259040371, 0.7827717662, -0.8086757660]], np.float32)
TO_RGB, FROM_LAB = np.linalg.inv(FROM_RGB).astype(np.float32), np.linalg.inv(TO_LAB).astype(np.float32)


def to_lab(rgb):
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4).astype(np.float32)
    return np.cbrt(linear @ FROM_RGB.T) @ TO_LAB.T


def to_rgb(lab):
    linear = np.clip(((lab @ FROM_LAB.T) ** 3) @ TO_RGB.T, 0, 1)
    return np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055).astype(np.float32)


def hue_of(rgb):
    _, a, b = to_lab(np.array([rgb], np.float32))[0]
    return float(np.degrees(np.arctan2(b, a)) % 360)


def distance(a, b):
    return np.abs((a - b + 180) % 360 - 180)


def color_name(hue):
    return min(COLORS, key=lambda n: distance(COLORS[n], hue))


def parse_colors(text):
    """[(name, hue)] from names, #rrggbb or degrees on the usual color wheel (0 red, 120 green, 240 blue)."""
    found = []
    for word in re.split(r"[,;/+\s]+", text.strip().lower()):
        if m := re.fullmatch(r"(?:light|pale|bright|dark|deep|hell|dunkel)-?(\w+)", word):
            word = m[1]  # lightblue, hellblau
        word = ALIASES.get(word, word)
        if not word or word in ("and", "und", "auto") or word in SHADES:
            continue
        if word in GRAYS:
            raise ValueError(f"'{word}' has no hue to keep: everything except the chosen color turns gray anyway. Name the color to keep, like blue.")
        if word in COLORS:
            found.append((word, float(COLORS[word])))
        elif m := re.fullmatch(r"#?([0-9a-f]{6})", word):
            rgb = [int(m[1][i:i + 2], 16) / 255 for i in (0, 2, 4)]
            if max(rgb) - min(rgb) < 0.04:
                raise ValueError(f"'{word}' is a gray, it has no hue to keep.")
            found.append((color_name(hue_of(rgb)), hue_of(rgb)))
        elif m := re.fullmatch(r"(\d{1,3})°?", word):
            rgb = cv2.cvtColor(np.array([[[float(m[1]) % 360, 1, 1]]], np.float32), cv2.COLOR_HSV2RGB)[0, 0]
            found.append((color_name(hue_of(rgb)), hue_of(rgb)))
        else:
            raise ValueError(f"Unknown color '{word}'. Use {', '.join(COLORS)}, a code like #c01020 or a hue from 0 to 360.")
    return found


def ramp(x, low, high):
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def color_mask(lab, hues, spread, threshold):
    """1 where a color is kept, 0 where it turns gray, soft in between."""
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    hue = np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360
    near = np.max([1 - ramp(distance(hue, h), spread * 0.7, spread * 1.3) for h in hues], axis=0)
    return near * ramp(chroma, threshold * 0.6, threshold * 1.4)


def smooth_mask(mask, light, radius):
    """Guided filter: removes speckles but follows the edges of the painting."""
    box = lambda x: cv2.blur(x, (2 * radius + 1, 2 * radius + 1))
    m_light, m_mask = box(light), box(mask)
    a = (box(light * mask) - m_light * m_mask) / (box(light * light) - m_light ** 2 + 1e-3)
    b = m_mask - a * m_light
    return np.clip(box(a) * light + box(b), 0, 1)


def pick_hue(lab, spread, threshold):
    """The hue that works best as an accent: vivid and clearly there, but not the tint of the whole picture."""
    best, choice = 0.0, None
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    hues = np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))
    for hue in range(0, 360, 15):
        # First move to the middle of the nearest color, or only one edge of it would be kept.
        for _ in range(6):
            weight = color_mask(lab, [hue], spread, threshold) * chroma ** 2
            if weight.sum() < 1e-6:
                break
            hue = (hue + float((((hues - hue + 180) % 360 - 180) * weight).sum() / weight.sum())) % 360
        mask = color_mask(lab, [hue], spread, threshold)
        share = float(mask.mean())
        if share < 0.004:
            continue
        # The most colorful tenth counts: a glowing spirit beats a large area of dull color.
        inside = chroma[mask > 0.5]
        vivid = float(np.percentile(inside, 90)) if inside.size else 0.0
        score = vivid * min(share / 0.07, 1) ** 0.5 * (1 - 0.7 * float(ramp(share, 0.25, 0.7)))
        if score > best:
            best, choice = score, float(hue)
    return choice


def pale_shade(lab, hue, spread, threshold):
    """(hue, range, threshold, extra strength) for a named color that is only there in pale shades, or None.

    Next to strong orange a grayish blue looks clearly blue, although its own color is weak."""
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    angle = np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))
    # Up to halfway to the neighboring colors, so that red does not end up as gold.
    offset = (angle - hue + 180) % 360 - 180
    others = [(h - hue + 180) % 360 - 180 for h in COLORS.values()]
    up, down = min(o for o in others if o > 8) / 2, max(o for o in others if o < -8) / 2
    found = (offset > down) & (offset < up) & (chroma > 0.02)
    if found.mean() < 0.002:
        return None
    offset, weight = offset[found], chroma[found]
    strong = float(np.percentile(weight, 90))
    return ((hue + float((offset * weight).sum() / weight.sum())) % 360, max(spread, min(up, -down)), min(threshold, max(0.3 * strong, 0.015)),
            float(np.clip(0.09 / strong, 1, 1.8)))


def small(rgb, side=400):
    k = side / max(rgb.shape[:2])
    return cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else rgb


def find_color(rgb, color="", spread=20, threshold=0.06, boost=1.15):
    """(picture in OKLab, mask of the kept color, color strength, [(name, hue)], share kept)."""
    colors = parse_colors(color)
    named = bool(colors)
    if not named:
        hue = pick_hue(to_lab(small(rgb)), spread * 1.3, threshold)
        colors = [(color_name(hue), hue)] if hue is not None else []
        spread *= 1.3
    kept = 0.0
    lab = to_lab(rgb)
    light = lab[..., 0]
    if colors:
        # Judged on a slightly blurred picture, so that paint grain does not switch the color on and off.
        radius = max(2, round(max(rgb.shape[:2]) / 500))
        soft = lab.copy()
        soft[..., 1:] = cv2.GaussianBlur(lab[..., 1:], (0, 0), radius / 2)
        judge = lambda hues, s, t: smooth_mask(color_mask(soft, hues, s, t), light, radius)
        mask = judge([h for _, h in colors], spread, threshold)
        kept = float(mask.mean())
        if named and kept < 0.005:
            # Almost nothing is vivid enough: look for paler shades of the same colors.
            for name, h in colors:
                if pale := pale_shade(to_lab(small(rgb, 1000)), h, spread, threshold):
                    extra = judge([pale[0]], pale[1], pale[2])
                    # The smoothing must not carry the color over an edge into its opposite.
                    angle = np.degrees(np.arctan2(soft[..., 2], soft[..., 1]))
                    extra = extra * (1 - ramp(distance(angle, pale[0]), 45, 75))
                    if extra.mean() > 2 * kept:
                        mask, boost = np.maximum(mask, extra), boost * pale[3]
            kept = float(mask.mean())
    else:
        mask = np.zeros_like(light)
    return lab, mask, boost, colors, kept


def highlight(rgb, color="", spread=20, threshold=0.06, boost=1.15, contrast=1.1):
    """(picture, [(name, hue)], share kept). rgb is a float array from 0 to 1."""
    lab, mask, boost, colors, kept = find_color(rgb, color, spread, threshold, boost)
    light = lab[..., 0]
    mid = float(light.mean())
    out = lab.copy()
    out[..., 0] = np.clip(mid + (light - mid) * (1 + (contrast - 1) * (1 - mask)), 0, 1)
    out[..., 1:] *= (mask * boost)[..., None]
    return to_rgb(out), colors, kept
