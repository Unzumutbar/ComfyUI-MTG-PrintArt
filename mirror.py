"""Finds areas next to the art that are only the rim of the art folded outwards."""
import cv2
import numpy as np
from scipy.ndimage import median_filter


def mirrored(picture, rect, width=768, deep=44, tile=48, step=24):
    """Per edge the share of the tiles with visible structure that show the mirrored rim. picture: RGB uint8, rect: fractions."""
    H, W = picture.shape[:2]
    height = round(H / W * width)
    g = cv2.cvtColor(cv2.resize(picture, (width, height), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 1.2)
    x0, y0 = round(rect[0] * width), round(rect[1] * height)
    x1, y1 = round((rect[0] + rect[2]) * width), round((rect[1] + rect[3]) * height)
    out = {}
    # Turned so that the edge is always horizontal and the art lies below it.
    for name, a, edge, lo, hi in (("top", g, y0, x0, x1), ("bottom", g[::-1], height - y1, x0, x1),
                                  ("left", g.T, x0, y0, y1), ("right", g.T[::-1], width - x1, y0, y1)):
        d = min(deep, edge - 4)
        if d < 16:
            continue
        inner = a[edge:edge + d + 12]
        outer = a[edge - d:edge][::-1]  # folded over
        hits = []
        for p in range(lo + 8, hi - tile - 8, step):
            piece = outer[4:, p:p + tile]
            if piece.std() < 5:
                continue
            area = inner[:, max(p - 10, 0):p + tile + 10]
            r = cv2.matchTemplate(area, piece, cv2.TM_CCOEFF_NORMED)
            # Lines running straight out of the picture look the same folded or not: only shapes that change with the depth count.
            shape = piece - piece.mean(0, keepdims=True)
            if shape.std() < 0.45 * piece.std() or shape.std() < 3.5:
                continue
            hits.append(float(r.max()))
        out[name] = (float(np.mean(np.array(hits) > 0.75)), float(np.median(hits)), len(hits)) if len(hits) > 3 else (0.0, 0.0, len(hits))
    return out


def worst(found):
    return max((v[0] for v in found.values()), default=0.0)


def seam(picture, rect, width=768):
    """Longest stretch of an edge of the art along which the colours jump, as a share of that edge. Above 0.3 one sees the rectangle."""
    H, W = picture.shape[:2]
    height = round(H / W * width)
    lab = cv2.cvtColor(cv2.resize(picture, (width, height), interpolation=cv2.INTER_AREA).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    x0, y0 = round(rect[0] * width), round(rect[1] * height)
    x1, y1 = round((rect[0] + rect[2]) * width), round((rect[1] + rect[3]) * height)
    worst = 0.0
    for a, edge, lo, hi in ((lab, y0, x0, x1), (lab[::-1], height - y1, x0, x1),
                            (lab.transpose(1, 0, 2), x0, y0, y1), (lab.transpose(1, 0, 2)[::-1], width - x1, y0, y1)):
        if edge < 30 or hi - lo < 100:
            continue
        rows = [cv2.GaussianBlur(a[edge + d:edge + d + 10, lo:hi].mean(0)[None], (0, 0), 5)[0] for d in (-34, -22, 10, 22)]
        jump = lambda i, k: np.linalg.norm(rows[i] - rows[k], axis=1)
        # A jump that is much larger than the changes on both sides of it.
        step = (jump(1, 2) > 13) & (jump(1, 2) > 2.2 * np.maximum(jump(0, 1), jump(2, 3)))
        run = best = 0
        for s in step:
            run = run + 1 if s else 0
            best = max(best, run)
        worst = max(worst, best / (hi - lo))
    return float(worst)


def framed(picture, rect):
    """True if a frame, even a hardly visible dark one, was painted around the picture: straight lines on three sides outside the art."""
    g = cv2.cvtColor(cv2.resize(picture, (384, 512), interpolation=cv2.INTER_AREA).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[..., 0]
    fine = np.abs(g - cv2.GaussianBlur(g, (0, 0), 6))
    x, y, w, h = rect
    sides = 0
    for a, f, edge in ((g, fine, y), (g[::-1], fine[::-1], 1 - y - h), (g.T, fine.T, x), (g.T[::-1], fine.T[::-1], 1 - x - w)):
        for i in range(6, round(edge * len(a)) - 2):
            step = a[i + 2] - a[i - 2]
            # The same change of brightness along the line, and nothing painted beyond it.
            if max((step > 1.5).mean(), (step < -1.5).mean()) > 0.6 and f[:max(i - 8, 4)].mean() < 0.6:
                sides += 1
                break
    return sides >= 3


def match_edges(picture, rect, rim=14):
    """Shifts the colours of the new areas so that they meet the art at its edges, less and less with the distance. float RGB, 0 to 1.

    rim: how far the painter goes into the art, in pixels of a canvas 1152 wide. The colours jump there, not at the edge itself.

    A sky that is a little too bright shows the art as a rectangle, however well it is painted."""
    H, W = picture.shape[:2]
    x, y, w, h = (round(v * s) for v, s in zip(rect, (W, H, W, H)))
    r, c = np.mgrid[0:H, 0:W].astype(np.float32)
    near, wide = max(round(0.004 * W), 4), max(round(0.014 * W), 6)
    rim, soft = rim * W / 1152, 12 * W / 1152
    deep = round(rim + soft)
    shift, total = np.zeros((H, W, 3), np.float32), np.full((H, W), 1e-6, np.float32)
    for side, a, edge, lo, n, d, along in (
            ("top", picture, y, x, w, y - r, c - x), ("bottom", picture[::-1], H - y - h, x, w, r - (y + h - 1), c - x),
            ("left", picture.transpose(1, 0, 2), x, y, h, x - c, r - y),
            ("right", picture.transpose(1, 0, 2)[::-1], W - x - w, y, h, c - (x + w - 1), r - y)):
        if edge < near + wide + 2:
            continue
        inside, outside = a[edge + deep:edge + deep + wide, lo:lo + n], a[edge - near - wide:edge - near, lo:lo + n]
        # Medians along the edge: a branch or a cloud that only starts on one side must not tint its surroundings.
        size = max(round(0.05 * W) // 2 * 2 + 1, 5)
        gap = np.stack([median_filter(inside[..., k].mean(0) - outside[..., k].mean(0), size, mode="nearest") for k in range(3)], 1)
        # Only between two even areas, like sky and sky: next to a figure the difference belongs to the picture.
        rough = np.maximum(*(cv2.GaussianBlur(np.abs(v - cv2.GaussianBlur(v, (0, 0), 0.02 * W)).mean((0, 2))[None], (0, 0), 0.015 * W)[0]
                             for v in (np.ascontiguousarray(inside), np.ascontiguousarray(outside))))
        gap *= np.exp(-(rough / 0.05) ** 2)[:, None]
        gap = np.clip(cv2.GaussianBlur(gap[None].astype(np.float32), (0, 0), 0.02 * W, borderType=cv2.BORDER_REPLICATE), -0.2, 0.2)
        beyond = np.maximum(np.maximum(-along, along - (n - 1)), 0)
        share = np.where(d > -2 * deep, 1 / (1 + 3 * beyond / (np.maximum(d, 0) + 1)) ** 2, 0).astype(np.float32)
        shift += cv2.remap(gap, np.clip(along, 0, n - 1).astype(np.float32), np.zeros_like(r), cv2.INTER_LINEAR) * share[..., None]
        total += share
    away = np.maximum.reduce([x - c, c - (x + w - 1), y - r, r - (y + h - 1)])  # negative inside the art
    fade = np.exp(-np.maximum(away, 0) / (0.12 * W)) * np.clip(1 + (away + rim) / soft, 0, 1)
    shift = cv2.GaussianBlur(shift / total[..., None], (0, 0), 0.006 * W) * fade[..., None]
    return np.clip(picture + shift, 0, 1).astype(np.float32)
