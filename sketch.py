"""A rough colour sketch of the new areas, made from the rim of the art.

A painter that gets an empty area invents a second picture or repeats the art. One that gets a sketch of the ground works it out instead.
The sketch only knows the rim, so nothing from the middle of the art can be repeated."""
import cv2
import numpy as np

from .scene import NEAR


def turned(art, side):
    """The art turned so that the given edge is its first row, seen from that edge."""
    return {"top": art, "bottom": art[::-1], "left": art.transpose(1, 0, 2), "right": art[:, ::-1].transpose(1, 0, 2)}[side]


def slopes(art, side, width):
    """For each place along an edge the direction in which the lines of the picture leave through it: shift along the edge per pixel outwards."""
    deep = max(round(0.035 * width), 8)
    g = cv2.cvtColor(np.ascontiguousarray(turned(art, side)[:2 * deep]), cv2.COLOR_RGB2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 1.5)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    near = np.exp(-np.arange(len(g)) / deep)[:, None]
    xx, xy, yy = (cv2.GaussianBlur((v * near).sum(0, keepdims=True).astype(np.float32), (0, 0), 0.022 * width)[0] for v in (gx * gx, gx * gy, gy * gy))
    return np.clip(xy / (xx + 0.15 * yy + 1e-3 * (xx + yy).max() + 1e-3), -1.2, 1.2).astype(np.float32)


def run_on(picture, rect, seed=1, bottom=True):
    """Every line that reaches an edge of the art runs on outwards in its own direction and gets softer with the distance.

    Nothing is folded over: the painter works out a mirrored rim so faithfully that it stays visible."""
    H, W = picture.shape[:2]
    x, y, w, h = (round(v * s) for v, s in zip(rect, (W, H, W, H)))
    art = picture[y:y + h, x:x + w]
    rng = np.random.default_rng(seed)
    r, c = np.mgrid[0:H, 0:W].astype(np.float32)

    def swirl(size):
        a = cv2.resize(rng.normal(0, 1, (int(H / size) + 3, int(W / size) + 3)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
        return a / a.std()

    wide, narrow = swirl(0.12 * W), swirl(0.045 * W)
    out, total = np.zeros((H, W, 3), np.float32), np.full((H, W), 1e-6, np.float32)
    for side, d, along, n in (("top", y - r, c - x, w), ("bottom", r - (y + h - 1), c - x, w),
                              ("left", x - c, r - y, h), ("right", c - (x + w - 1), r - y, h)):
        if d.max() <= 0 or side == "bottom" and not bottom:
            continue
        slope, d = slopes(art, side, W)[None], np.maximum(d, 0)
        far = 0.16 * W * (1 - np.exp(-d / (0.16 * W)))  # a line bends back, so that it does not cross the whole picture
        start = along
        for _ in range(3):  # the slope belongs to the place where the line leaves the art
            start = along - far * cv2.remap(slope, np.clip(start, 0, n - 1).astype(np.float32), np.zeros_like(r), cv2.INTER_LINEAR)
        start = start + (wide * 0.030 + narrow * 0.010) * W * np.clip(d / (0.12 * W), 0, 2.5)
        # Beyond the ends of the edge go softly back inside, or the last colour becomes a bar.
        back = 0.10 * W
        start = np.where(start < 0, back * (1 - np.exp(np.minimum(start, 0) / back)),
                         np.where(start > n - 1, n - 1 - back * (1 - np.exp(np.minimum(n - 1 - start, 0) / back)), start)).astype(np.float32)
        rim = turned(art, side)[:max(round(0.006 * W), 3)].astype(np.float32).mean(0, keepdims=True)
        beyond = np.maximum(np.maximum(-along, along - (n - 1)), 0)
        share = np.where(d > 0, 1 / (1 + 3 * beyond / (d + 1)) ** 2, 0).astype(np.float32)
        out += cv2.remap(rim, start, np.zeros_like(r), cv2.INTER_LINEAR) * share[..., None]
        total += share
    out /= total[..., None]
    away = np.maximum.reduce([x - c, c - (x + w - 1), y - r, r - (y + h - 1), np.zeros_like(r)]) / (0.1 * W)
    levels = np.stack([out] + [cv2.GaussianBlur(out, (0, 0), s * W / 1152) for s in (4, 10, 22)])
    k = np.clip(away * 1.6, 0, 2.999)
    i, rr, cc = k.astype(int), r.astype(int), c.astype(int)
    t = (k - i)[..., None]
    out = levels[i, rr, cc] * (1 - t) + levels[i + 1, rr, cc] * t
    out *= 1 + (narrow * 0.016 + swirl(0.10 * W) * 0.024 + swirl(0.015 * W) * 0.012)[..., None] * np.clip(away * 2, 0, 1)[..., None]
    out[y:y + h, x:x + w] = art
    return out.clip(0, 255)


def ground_sketch(picture, rect, seed=1, strip=0.10, spread=0.6, headroom=0.10, without=None, kind="ground", straight=False):
    """picture: the canvas as uint8 with the art at rect (fractions). Returns it with the sketch around the art.

    kind: what lies below the art, see scene.py. Only ground and water come closer to the viewer like a floor.
    straight: also below the art the lines run on, instead of the rim being shifted and stretched."""
    if kind not in NEAR:
        spread = 0.0
    H, W = picture.shape[:2]
    x, y, w, h = (round(v * s) for v, s in zip(rect, (W, H, W, H)))
    art = picture[y:y + h, x:x + w]
    if without:
        # Leave the body out (its columns, as fractions of the canvas), or its legs are painted a second time further down.
        a, b = (min(max(round(v * W) - x, 0), w) for v in without)
        source, columns = art.copy(), np.arange(a, b)
        left, right = np.clip(2 * a - columns, 0, w - 1), np.clip(2 * b - columns, 0, w - 1)
        side = (columns - a) / max(b - a, 1)
        # Next to an edge of the art there is only one side to take from.
        side = np.ones_like(side) if a < 0.05 * w else np.zeros_like(side) if b > 0.95 * w else side
        source[:, a:b] = source[:, left] * (1 - side)[None, :, None] + source[:, right] * side[None, :, None]
    else:
        source = art
    r, c = np.mgrid[0:H, 0:W].astype(np.float32)
    # Distance to the art, in units of a tenth of the width: near the art the sketch is exact, further away softer and swirled.
    away = np.maximum.reduce([x - c, c - (x + w - 1), y - r, r - (y + h - 1), np.zeros_like(r)]) / (0.1 * W)
    rng = np.random.default_rng(seed)

    def swirl(size):
        small = rng.normal(0, 1, (int(H / size) + 3, int(W / size) + 3)).astype(np.float32)
        a = cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC)
        return a / a.std()

    grow = np.clip(away, 0, 3)
    dx = (swirl(0.14 * W) * 0.032 + swirl(0.05 * W) * 0.012) * W * grow / 2
    dy = (swirl(0.14 * W) * 0.032 + swirl(0.05 * W) * 0.012) * W * grow / 2

    def fold(t, n, reach, before=None):
        """Mirror positions beyond an edge back into the art, never deeper than `reach`."""
        soft = lambda d, reach: reach * (1 - np.exp(-np.maximum(d, 0) / reach))
        return np.where(t > n - 1, n - 1 - soft(t - (n - 1), reach), np.where(t < 0, soft(-t, before or reach), t)).astype(np.float32)

    # Things get larger towards the viewer.
    closer = np.maximum(r - (y + h), 0) / max(H - y - h, 1)
    column = W / 2 + (c + dx - W / 2) / (1 + spread * closer)
    depth = r - y + np.where(away > 0, np.abs(dy) * np.sign(r - y - h / 2), 0)
    # Beside the art the rows stay, otherwise the horizon would break.
    beside = (r >= y) & (r < y + h)
    depth = np.where(beside, r - y, depth)
    # Below the art no plain mirror image, that looks like a reflection in water: shifted sideways and stretched towards the viewer.
    # Not for a depth: beams of light and waterfalls have to run straight on.
    if kind != "depth":
        low = r - (y + h - 1)
        shift = (swirl(0.22 * W) * 0.035 + 0.03 * rng.choice((-1, 1))) * W * np.clip(low / (0.03 * W), 0, 1)
        column = np.where(low > 0, column + shift, column).astype(np.float32)
        depth = np.where(low > 0, h - 1 + 0.35 * low + np.abs(dy), depth)
    out = cv2.remap(source, fold(column - x, w, strip * w), fold(depth, h, strip * h, min(strip, headroom) * h), cv2.INTER_LINEAR).astype(np.float32)
    if kind == "depth":
        # Walls, waterfalls and beams of light run straight down instead of being mirrored: each column goes on with the colours it
        # has at the edge. A little of the mirrored rim stays in, as rock and cracks.
        rim = source[-max(round(0.035 * h), 2):].astype(np.float32).mean(0, keepdims=True)
        down = cv2.remap(rim, fold(c + 0.5 * dx - x, w, strip * w), np.zeros_like(r), cv2.INTER_LINEAR)
        share = 0.7 * np.clip((r - (y + h)) / (0.06 * W), 0, 1)[..., None]
        out = out * (1 - share) + down * share
        # Dimmer with the depth, but never plain black: that would stay an empty area.
        out *= 1 - 0.5 * np.clip(closer, 0, 1)[..., None] ** 0.8
    levels = np.stack([out] + [cv2.GaussianBlur(out, (0, 0), s * W / 1152) for s in (6, 18, 40)])
    # Sharp at the edge: with a soft one the painter takes the area for empty and repeats the art there.
    k = np.clip(away * 2.5, 0, 2.999)
    i, rr, cc = k.astype(int), r.astype(int), c.astype(int)
    t = (k - i)[..., None]
    out = levels[i, rr, cc] * (1 - t) + levels[i + 1, rr, cc] * t
    # Light and dark spots, so that no even area is left that would stay smooth.
    out *= 1 + (swirl(0.045 * W) * 0.03 + swirl(0.10 * W) * 0.05)[..., None] * np.clip(away, 0, 1)[..., None]
    if straight:
        out = run_on(picture, rect, seed)
    elif x > 0 or y > 0 or x + w < W:
        # Beside and above the art a mirrored rim looks like a butterfly.
        low = np.clip((r - (y + h - 0.03 * H)) / (0.06 * H), 0, 1)
        low[:, x:x + w] = r[:, x:x + w] >= y + h
        out = out * low[..., None] + run_on(picture, rect, seed, bottom=False) * (1 - low[..., None])
    out[y:y + h, x:x + w] = art
    return out.clip(0, 255).astype(np.uint8)


def blurry_ground(picture, rect):
    """True if the area below the art kept the smears of the sketch: hardly any detail compared with the art."""
    g = cv2.resize(cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY), (768, 1024), interpolation=cv2.INTER_AREA).astype(np.float32)
    detail = np.abs(g - cv2.GaussianBlur(g, (0, 0), 2)) / (g + 24)
    x, y, w, h = (round(v * s) for v, s in zip(rect, (768, 1024, 768, 1024)))
    low = detail[y + h + 20:]
    if low.shape[0] < 80:
        return 1.0
    return float(np.median(low) / max(np.median(detail[y + h // 2:y + h, x:x + w]), 1e-4))


def strokes(picture, rect):
    """Share of the area below the art that has real brushstrokes. Foggy smears stay below 0.65, painted ground is above 0.75."""
    g = cv2.resize(cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY), (768, 1024), interpolation=cv2.INTER_AREA).astype(np.float32)
    detail = np.abs(g - cv2.GaussianBlur(g, (0, 0), 2)) / (g + 24)
    low = detail[round((rect[1] + rect[3]) * 1024) + 20:]
    n = low.shape[0] // 32
    if n < 2:
        return 1.0
    tiles = low[:n * 32].reshape(n, 32, 24, 32).swapaxes(1, 2).reshape(n, 24, -1)
    return float((np.percentile(tiles, 90, axis=2) > 0.012).mean())
