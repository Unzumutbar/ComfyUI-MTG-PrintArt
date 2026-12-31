"""Find the faces of the original art, so that redraw, refine and the upscaler leave them as they are."""
import cv2
import numpy as np

SCHEMA = {
    "type": "object",
    "properties": {"faces": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "whose": {"type": "string"},
            "box_2d": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4},
        },
        "required": ["whose", "box_2d"]}}},
    "required": ["faces"],
}
QUESTION = ("Find the faces in this painting: people, humanoids, animals, monsters and statues, also in profile, small, masked or partly hidden, "
            "at most 12, the largest first. For each say in a few words whose face it is and give box_2d as [ymin, xmin, ymax, xmax] from 0 to 1000, "
            "tight around the face from the hairline to the chin. If there is none, return an empty list.")


def find_faces(image, detector):
    """[(whose, (x0, y0, x1, y1))], the boxes as fractions of the picture."""
    found = []
    for f in detector.chat(image, QUESTION, SCHEMA, "faces", 1000):
        y0, x0, y1, x1 = (min(max(v / 1000, 0.0), 1.0) for v in f["box_2d"])
        if x1 - x0 > 0.005 and y1 - y0 > 0.005:
            found.append((f["whose"][:40], (x0, y0, x1, y1)))
    return found


def spots(faces, w, h):
    """For each face the part of a w x h picture around it, and how much of it is face: 1 inside, softly down to 0 outside."""
    grow, soft = 1.3, 1.35  # the boxes are not exact
    for x0, y0, x1, y1 in faces:
        cx, cy = (x0 + x1) / 2 * w, (y0 + y1) / 2 * h
        rx, ry = max((x1 - x0) * w / 2 * grow, 2), max((y1 - y0) * h / 2 * grow, 2)
        left, right = max(int(cx - rx * soft), 0), min(int(cx + rx * soft) + 1, w)
        top, bottom = max(int(cy - ry * soft), 0), min(int(cy + ry * soft) + 1, h)
        if right - left < 2 or bottom - top < 2:
            continue
        ys, xs = np.ogrid[top:bottom, left:right]
        away = np.sqrt(((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2).astype(np.float32)
        a = np.clip((soft - away) / (soft - 1), 0, 1)
        yield (slice(top, bottom), slice(left, right)), (a * a * (3 - 2 * a))[..., None]


def put_back(picture, source, faces):
    """Lay the faces of `source` over `picture`. Both are RGB arrays of the same size from 0 to 255.
    Only the overall colours of the picture are taken over, so that a face fits into redrawn or more vivid art."""
    out = picture.astype(np.float32)
    for part, a in spots(faces, out.shape[1], out.shape[0]):
        old = source[part].astype(np.float32)
        tone = cv2.GaussianBlur(out[part] - old, (0, 0), max(min(old.shape[:2]) / 5, 2))
        out[part] = out[part] * (1 - a) + (old + tone) * a
    return out.clip(0, 255)
