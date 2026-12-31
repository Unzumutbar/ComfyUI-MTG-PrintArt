"""Removes thin, nearly horizontal lines: canvas weave in photos of paintings, scan lines. No AI: only the lines are subtracted."""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy.ndimage import median_filter

# How strong lines may be, compared to the usual ones around them and at most. Stronger ones belong to the drawing.
AMOUNTS = {"strong": (3.0, 0.20), "normal": (1.6, 0.09)}


def find_lines(light):
    """(distance of the lines in pixels, share of the picture that has them, their strength), or None."""
    h, w = light.shape
    size = 512 if min(h, w) >= 1100 else 256
    if min(h, w) < size:
        return None
    high = np.clip(cv2.blur(light - cv2.GaussianBlur(light, (0, 0), 12), (41, 1)), -0.06, 0.06)
    window, found = np.hanning(size)[:, None], []
    for y in range(0, h - size + 1, size // 2):
        for x in range(0, w - size + 1, size // 2):
            tile = high[y:y + size, x:x + size]
            waves = np.abs(np.fft.rfft((tile - tile.mean(0)) * window, axis=0)).mean(1)
            around = cv2.GaussianBlur(waves[:, None], (1, 41), 14).ravel()
            ratio = cv2.GaussianBlur(waves[:, None], (1, 5), 1).ravel() / np.maximum(around, 1e-9)
            ratio[:size // 30] = 0
            ratio[size // 3:] = 0
            i = int(ratio.argmax())
            found.append((size / i if i else 1, ratio[i], waves[max(i - 1, 0):i + 2].max() * 400 / size))
    found = np.array(found)
    clear = found[found[:, 1] > 1.6]
    if not len(clear):
        return None
    middle = float(np.median(clear[:, 0]))
    same = (np.abs(np.log(found[:, 0] / middle)) < 0.2) & (found[:, 1] > 1.6)
    return (middle, float(same.mean()), float(np.median(found[same, 2]))) if same.any() else None


def stroke(length, degrees):
    """Kernel that averages along a slightly tilted line."""
    n = int(length) | 1
    c, k = n // 2, np.zeros((n, n), np.float32)
    for x in range(n):
        y = c + (x - c) * np.tan(np.radians(degrees))
        low, fall = int(np.floor(y)), 0.5 + 0.5 * np.cos(np.pi * (x - c) / (c + 1))
        for row, part in ((low, low + 1 - y), (low + 1, y - low)):
            if 0 <= row < n:
                k[row, x] += part * fall
    rows = np.flatnonzero(k.sum(1))
    edge = min(rows[0], n - 1 - rows[-1])
    k = k[edge:n - edge]
    return k / k.sum()


def one_pass(rgb, spacing, gain, cap, pool):
    h, w = rgb.shape[:2]
    # A median from top to bottom shows the picture without thin lines and keeps the edges of the drawing.
    tall = int(round(spacing * 1.35)) | 1
    parts = [p for p in np.array_split(np.arange(w), 24) if len(p)]
    clean = np.concatenate(list(pool.map(lambda p: median_filter(rgb[:, p[0]:p[-1] + 1], (tall, 1, 1)), parts)), 1)
    lines = rgb - clean
    gray = lines.mean(-1)
    wide, limit = (int(12 * spacing) | 1,) * 2, 0.05
    for _ in range(2):
        inside = (np.abs(gray) < 2.5 * limit).astype(np.float32)
        power = cv2.blur(gray * gray * inside, wide) / np.maximum(cv2.blur(inside, wide), 0.05)
        limit = np.clip(np.sqrt(np.maximum(power, 0)) * gain, 0.012, cap)
    trust = np.exp(-(gray / (2.6 * limit)) ** 4).astype(np.float32)[..., None]
    lines *= trust
    # Only what goes on sideways is a line. Several tilts, because threads are a little wavy.
    out = best = None
    for tilt in (-6, -3, 0, 3, 6):
        run = cv2.filter2D(lines, -1, stroke(4 * spacing, tilt), borderType=cv2.BORDER_REFLECT)
        clear = cv2.GaussianBlur(np.abs(run.mean(-1)), (0, 0), max(spacing / 3, 0.8))
        if out is None:
            out, best = run, clear
        else:
            better = clear > best
            out[better] = run[better]
            best = np.maximum(best, clear)
    return np.clip(rgb - out * trust, 0, 1)


def remove_lines(rgb, amount="strong", spacing=0.0, vertical=False):
    """(picture, note). rgb is a float array from 0 to 1. spacing 0: measured, and pictures without lines stay as they are."""
    if vertical:
        out, note = remove_lines(np.ascontiguousarray(rgb.transpose(1, 0, 2)), amount, spacing)
        return np.ascontiguousarray(out.transpose(1, 0, 2)), note
    if spacing <= 0:
        found = find_lines(rgb.mean(-1))
        if not found or found[1] < 0.35 or found[2] < 0.8:
            return rgb, "No clear lines found, the picture stays as it is. If you see some, enter their distance in pixels in line_spacing."
        spacing = found[0]
        note = f"Lines about every {spacing:.1f} pixels in {found[1]:.0%} of the picture removed ({amount})."
    else:
        note = f"Lines about every {spacing:g} pixels removed ({amount})."
    with ThreadPoolExecutor(8) as pool:
        for _ in range(2):
            rgb = one_pass(rgb, max(spacing, 3.0), *AMOUNTS[amount], pool)
    return rgb, note
