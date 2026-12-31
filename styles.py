"""Looks for finished pictures, and sharpening. No AI: the drawing itself stays as it is.

All functions take and return float arrays from 0 to 1. Sizes follow the picture width, so small and large versions look alike."""
import cv2
import numpy as np

from .highlight import parse_colors, to_lab, to_rgb


def blur(a, sigma):
    """Gaussian blur; wide ones are done on a smaller copy, which looks the same and is much faster."""
    k = int(sigma // 6)
    if k < 2:
        return cv2.GaussianBlur(a, (0, 0), sigma)
    h, w = a.shape[:2]
    small = cv2.resize(a, (max(w // k, 1), max(h // k, 1)), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(small, (0, 0), sigma / k), (w, h), interpolation=cv2.INTER_CUBIC)


def sharpen(rgb, strength):
    """Clear edges and texture for art that looks muddy after upscaling, without bright rims or stronger grain."""
    unit = rgb.shape[1] / 1500
    lab = to_lab(rgb)
    light = lab[..., 0]
    soft = [light] + [blur(light, s * unit) for s in (0.9, 2.4, 7.0)]
    out = light.copy()
    for a, b, amount, quiet in zip(soft, soft[1:], (1.3, 1.1, 0.35), (0.006, 0.006, 0.004)):
        d = a - b
        out += strength * amount * d * np.abs(d) / (np.abs(d) + quiet)
    # An edge may get as dark and as bright as its surroundings, hardly more. That prevents halos.
    around = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(round(1.6 * unit), 1) + 1,) * 2)
    lab[..., 0] = np.clip(out, cv2.erode(light, around) - 0.025, cv2.dilate(light, around) + 0.025).clip(0, 1)
    return to_rgb(lab)


def even_light(light, amount=0.7):
    """Lightness from 0 to 1 that uses the whole range, also for very dark paintings."""
    low, high = np.percentile(light[::7, ::7], (1, 99))
    t = np.clip((light - low) / max(high - low, 0.05), 0, 1).astype(np.float32)
    grid = cv2.createCLAHE(2.0, (6, 8)).apply((t * 65535).astype(np.uint16)).astype(np.float32) / 65535
    return t * (1 - amount) + grid * amount


def noise(shape, size, seed):
    """Soft random spots of about `size` pixels, average 0, spread 1."""
    h, w = shape
    small = np.random.default_rng(seed).normal(0, 1, (int(h / size) + 3, int(w / size) + 3)).astype(np.float32)
    a = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    return a / max(float(a.std()), 1e-6)


def tint(light, stops):
    """Color for every lightness: stops are (position, L, a, b)."""
    pos = [s[0] for s in stops]
    return np.stack([np.interp(light, pos, [s[i] for s in stops]).astype(np.float32) for i in (1, 2, 3)], -1)


def polar(light, chroma, hue):
    return light, chroma * np.cos(np.radians(hue)), chroma * np.sin(np.radians(hue))


def two_tone(rgb, colors, strength=1.0):
    """Shadows in the first color, lights in the second. With one color: black, that color, nearly white."""
    t = even_light(to_lab(rgb)[..., 0], 0.5)
    first = colors[0][1]
    if len(colors) > 1:
        second = colors[1][1]
        stops = [(0, *polar(0.13, 0.05, first)), (0.4, *polar(0.42, 0.15, first)),
                 (0.72, *polar(0.76, 0.14, second)), (1, *polar(0.97, 0.04, second))]
    else:
        stops = [(0, *polar(0.10, 0.02, first)), (0.5, *polar(0.52, 0.18, first)), (1, *polar(0.98, 0.02, first))]
    return mix(rgb, to_rgb(tint(t, stops)), strength)


def ink(rgb, strength=1.0):
    """Pen drawing: dark contours, hatching in the shadows, paper in the lights."""
    h, w = rgb.shape[:2]
    unit = w / 1500
    t = even_light(to_lab(rgb)[..., 0], 0.75)
    a, b = blur(t, 1.1 * unit), blur(t, 1.8 * unit)
    lines = np.clip(1 + np.tanh(38 * (a - b) + 0.25), 0, 1)
    tone = blur(t, 2.5 * unit)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    wobble = noise((h, w), 60 * unit, 1) * 1.1 * unit
    paper = np.ones((h, w), np.float32)
    for angle, limit in ((45, 0.52), (-45, 0.34), (10, 0.2)):
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        wave = 0.5 + 0.5 * np.cos((x * c + y * s + wobble) * 2 * np.pi / (5.5 * unit))
        # The darker the spot, the thicker the pen stroke.
        thick = np.clip((limit - tone) / 0.22, 0, 1) * 0.75
        paper *= 1 - np.clip((wave - (1 - thick)) * 5, 0, 1)
    black = np.clip((tone - 0.05) / 0.06, 0, 1)
    drawing = np.minimum(paper, lines) * black
    ground = tint(drawing, [(0, 0.17, 0.0, 0.006), (1, 0.965, 0.0, 0.014)])
    return mix(rgb, to_rgb(ground), strength)


def parchment(rgb, strength=1.0):
    """Brown ink on old, stained paper with dark edges. A trace of the original colors stays."""
    h, w = rgb.shape[:2]
    unit = w / 1500
    lab = to_lab(rgb)
    t = even_light(lab[..., 0], 0.45)
    out = tint(t, [(0, *polar(0.24, 0.035, 55)), (0.5, *polar(0.60, 0.065, 70)), (1, *polar(0.90, 0.055, 85))])
    out[..., 1:] += lab[..., 1:] * 0.28
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    edge = np.minimum(np.minimum(x, w - x) / w, np.minimum(y, h - y) / w)
    stains = noise((h, w), 260 * unit, 2) * 0.018 + noise((h, w), 70 * unit, 3) * 0.010
    fibers = noise((h, w), 5 * unit, 4) * 0.007 + noise((h, w), 1.8 * unit, 5) * 0.007
    burned = np.clip(1 - (edge + 0.012 * noise((h, w), 90 * unit, 6)) / 0.13, 0, 1) ** 2
    out[..., 0] = out[..., 0] + (stains + fibers) * (0.4 + t) - 0.20 * burned
    out[..., 2] += 0.012 * burned
    return mix(rgb, to_rgb(out), strength)


def match(rgb, reference, strength=0.8):
    """Take over the color mood of another picture: the way its colors spread, and its light and dark."""
    lab, ref = to_lab(rgb), to_lab(reference)
    source, target = (v[::max(v.shape[0] // 400, 1), ::max(v.shape[1] // 300, 1)].reshape(-1, 3) for v in (lab, ref))
    out = lab.copy()
    q = np.linspace(0, 100, 33)
    a, b = np.percentile(source[:, 0], q), np.percentile(target[:, 0], q)
    out[..., 0] = np.interp(lab[..., 0], np.maximum.accumulate(a + np.arange(33) * 1e-6), a + (b - a) * 0.6)

    def root(m, power):
        v, e = np.linalg.eigh(m)
        return (e * np.maximum(v, 1e-6) ** power) @ e.T

    # The smallest change that gives the colors of the picture the same spread as those of the reference.
    ca, cb = (np.cov(v[:, 1:].T) + np.eye(2) * 2e-5 for v in (source, target))
    move = root(ca, -0.5) @ root(root(ca, 0.5) @ cb @ root(ca, 0.5), 0.5) @ root(ca, -0.5)
    v, e = np.linalg.eigh(move)
    move = (e * np.clip(v, 0.3, 1.45)) @ e.T  # pale art must not turn garish
    out[..., 1:] = (lab[..., 1:] - source[:, 1:].mean(0)) @ move.T.astype(np.float32) + target[:, 1:].mean(0)
    return mix(rgb, to_rgb(out.astype(np.float32)), strength)


def mix(old, new, strength):
    return new if strength >= 1 else old * (1 - strength) + new * strength


__all__ = ["ink", "match", "parchment", "parse_colors", "sharpen", "two_tone"]
