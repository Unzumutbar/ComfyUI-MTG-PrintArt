"""Everything except one highlight color drenched in thick black oil. No AI: the shapes of the painting become the relief of the oil."""
import cv2
import numpy as np

from .highlight import find_color, ramp, smooth_mask, to_rgb
from .styles import blur, even_light, noise


def runs(shape, unit, relief, amount):
    """Height of the oil running down: ropes of different length with a thick drop at the end."""
    h, w = shape
    rng = np.random.default_rng(7)
    out = np.zeros(shape, np.float32)
    # Oil gathers at lower edges of bright shapes and runs down from there.
    step = blur(relief, 5 * unit)
    lip = np.maximum(step - np.roll(step, -max(round(14 * unit), 1), 0), 0)
    lip[-max(round(14 * unit), 1):] = 0
    k = max(round(4 * unit), 1)
    small = cv2.resize(lip, (max(w // k, 1), max(h // k, 1)), interpolation=cv2.INTER_AREA)
    chance = (small ** 1.5 + 1e-5).ravel()
    for spot in rng.choice(chance.size, round(38 * amount * h / w / 1.33), p=chance / chance.sum()):
        y0, x0 = (spot // small.shape[1] + 0.5) * k, (spot % small.shape[1] + 0.5) * k
        radius = rng.uniform(7, 17) * unit
        length = max(rng.gamma(2.5, 70) * unit, 7 * radius)
        top, bottom = int(max(y0 - 3 * radius, 0)), int(min(y0 + length + 3 * radius, h))
        left, right = int(max(x0 - 4 * radius, 0)), int(min(x0 + 4 * radius, w))
        if bottom - top < 3 or right - left < 3:
            continue
        y, x = np.mgrid[top:bottom, left:right].astype(np.float32)
        along = np.clip((y - y0) / max(length, 1), 0, 1)
        sway = 1.2 * radius * np.sin(y / (55 * unit) + rng.uniform(0, 6)) * along
        # Thin in the middle, round and heavy at the lower end.
        wide = radius * (0.6 + 0.9 * (1 - along) ** 4 + 0.5 * ramp(along, 0.65, 1))
        past = np.maximum(y - y0 - length, 0) + np.maximum(y0 - y, 0) * 0.5
        d = ((x - x0 - sway) ** 2 + past ** 2) / wide ** 2
        part = out[top:bottom, left:right]
        np.maximum(part, np.sqrt(np.clip(1 - d, 0, 1)) * wide / unit * ramp(along, 0, 0.6), out=part)
    return blur(out, 1.2 * unit)


def sag(relief, unit, amount):
    """Bright shapes drag a curtain of oil behind them, longer in some places than in others."""
    h, w = relief.shape
    k = max(round(3 * unit), 1)
    low = cv2.resize(relief, (max(w // k, 1), max(h // k, 1)), interpolation=cv2.INTER_AREA)
    rope = noise((1, low.shape[1]), 11 * unit / k, 21)[0] + 0.7 * noise((1, low.shape[1]), 45 * unit / k, 22)[0]
    fall = k / (unit * 150 * amount * np.exp(0.8 * rope))
    out = low.copy()
    for y in range(1, len(out)):
        out[y] = np.maximum(low[y], out[y - 1] - fall)
    return blur(cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC), 2.5 * unit)


def pools(t, unit, thickness):
    """The light and dark of the painting as a few calm tones with clear edges, like oil lying flat on it."""
    h, w = t.shape
    k = max(2 * unit, 1)
    low = cv2.resize(t, (round(w / k), round(h / k)), interpolation=cv2.INTER_AREA)
    for _ in range(3):
        low = cv2.bilateralFilter(low, -1, 0.03 + 0.14 * thickness ** 1.5, 1.5 + 8 * thickness ** 1.5)
    calm = smooth_mask(cv2.resize(low, (w, h), interpolation=cv2.INTER_CUBIC), blur(t, (0.4 + 2 * thickness ** 2) * unit), max(round(2 * unit), 1))
    steps = calm * 6
    whole = np.floor(steps)
    flat = (whole + ramp(steps - whole, 0.15, 0.85)) / 6
    return calm + (flat - calm) * min(0.2 + 0.8 * thickness, 1)


def reflections(height, unit):
    """A wet black surface shows little but reflections: a window from the upper left and a thin light from the right."""
    dy, dx = np.gradient(height, 1 / unit)
    size = np.sqrt(dx * dx + dy * dy + 1)

    def toward(x, y, z):
        return (z - dx * x - dy * y) / size / np.sqrt(x * x + y * y + z * z)

    return ramp(toward(-0.32, -0.55, 0.77), 0.925, 0.97), ramp(toward(0.6, 0.2, 0.7), 0.94, 0.985)


def black_oil(rgb, color="", spread=20, threshold=0.06, boost=1.15, thickness=0.5):
    """(picture, [(name, hue)], share kept)."""
    lab, mask, boost, colors, kept = find_color(rgb, color, spread, threshold, boost)
    h, w = mask.shape
    unit = w / 1500
    t = even_light(lab[..., 0], 0.75)
    m = ramp(mask, 0.15, 0.75)
    # White shine inside the kept color belongs to it, or a pearl would get a black hole.
    around = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(round(14 * unit), 1) + 1,) * 2)
    shine = ramp(lab[..., 0], 0.6, 0.75) * (1 - ramp(np.hypot(lab[..., 1], lab[..., 2]), 0.05, 0.09))
    m = np.maximum(m, blur(cv2.morphologyEx(m, cv2.MORPH_CLOSE, around) * shine, 0.7 * unit))
    tone = pools(t, unit, thickness)
    # The thicker the coat, the more small detail drowns in it.
    fine, broad = blur(t, (1.5 + 4 * thickness) * unit), blur(t, (6 + 14 * thickness) * unit)
    painted = 0.6 * fine + 1.6 * broad + 2.2 * thickness ** 1.5 * sag(broad, unit, 0.4 + 1.2 * thickness)
    dy, dx = np.gradient(painted, 1 / unit)
    # The same, low relief for soft and for hard paintings.
    painted *= 0.27 / max(float(np.percentile(np.hypot(dx, dy)[::5, ::5], 85)), 0.004)
    # Toward the kept color the oil ends in a round rim.
    surface = painted + 5 * np.sqrt(np.clip(1 - blur(m, 4 * unit), 0, 1))
    # Wide blurs come from a smaller copy, and reflections would show its pixels as a comb pattern.
    window, side = reflections(cv2.GaussianBlur(surface, (0, 0), 2.2 * unit), unit)
    lit = 0.4 + 0.6 * fine
    dark = 0.09 + (0.33 - 0.14 * thickness) * tone ** 1.4 + (0.42 * window + 0.10 * side) * lit
    # Runs lie on top: smooth black tongues, each with one long glint.
    drops = runs((h, w), unit, broad, 0.3 + 1.4 * thickness)
    window, side = reflections(1.1 * drops, unit)
    body = ramp(drops, 0.3, 4)
    dark = dark * (1 - 0.6 * body) + body * 0.04 + (0.45 * window + 0.22 * side) * ramp(drops, 0.2, 2) * lit
    # A trace of blue, as on real crude oil.
    out = np.stack([np.clip(dark, 0, 0.95), np.full_like(dark, -0.001), -0.004 - 0.02 * dark], -1).astype(np.float32)
    keep = lab.copy()
    keep[..., 1:] *= boost
    return to_rgb(keep * m[..., None] + out * (1 - m[..., None])), colors, kept
