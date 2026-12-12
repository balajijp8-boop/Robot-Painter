"""Language-instruction styles the VLA policy is trained to follow, and the teacher that
produces each style's target paint map (the demonstration labels).

A paint map is the colour every canvas pixel should end up with. The stroke compiler
(stroke_plan.vector_paint.plan_from_labels) turns it into robot brush strokes.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

from stroke_plan.vector_paint import _snap

STYLES = {
    "sharp": [
        "paint this with sharp photographic detail",
        "exact 1:1 copy, keep every detail crisp",
        "high detail realistic painting of this image",
        "make it look exactly like the photo",
        "photorealistic, maximum clarity",
        "copy it precisely with fine detail",
    ],
    "poster": [
        "flat poster style with a few bold colours",
        "posterize it into bold flat colour areas",
        "pop-art poster with a minimal palette",
        "graphic style, only a handful of colours",
        "screen-print look with flat shapes",
        "simplify into big blocks of solid colour",
    ],
    "loose": [
        "loose painterly brushwork, soft detail",
        "impressionist painting with broad brush strokes",
        "soft loose painting, skip the fine detail",
        "rough sketchy oil painting",
        "dreamy blurred painterly style",
        "paint it quickly and loosely with a big brush",
    ],
    "portrait": [
        "keep the faces sharp and paint the background loosely",
        "focus the detail on people's faces, loose background",
        "sharp faces, painterly surroundings",
        "portrait mode: detailed faces, soft everything else",
        "make the people's faces crisp and the rest loose",
        "detail on the face only, background painterly",
    ],
}
STYLE_NAMES = list(STYLES)

YUNET = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out", "models",
                     "face_detection_yunet_2023mar.onnx")  # opencv_zoo YuNet (this cv2 build has no Haar cascades)
_face_det = None


def detect_faces(img_rgb: np.ndarray) -> list[tuple[int, int, int, int]]:
    global _face_det
    h, w = img_rgb.shape[:2]
    if _face_det is None:
        _face_det = cv2.FaceDetectorYN.create(YUNET, "", (w, h), 0.8, 0.3, 5000)
    _face_det.setInputSize((w, h))
    _, faces = _face_det.detect(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
    return [] if faces is None else [tuple(int(v) for v in f[:4]) for f in faces]


def _kmeans_palette(img: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    flat = img.reshape(-1, 3).astype(np.float32)
    sample = flat[rng.choice(len(flat), min(len(flat), 60_000), replace=False)]
    cv2.setRNGSeed(seed)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, _, c = cv2.kmeans(sample, k, None, crit, 1, cv2.KMEANS_PP_CENTERS)
    return np.clip(np.round(c), 0, 255).astype(np.uint8)


def flatten(img: np.ndarray, k: int, median: int) -> np.ndarray:
    """Quantize to k colours and clean speckle with an edge-preserving median."""
    pal = _kmeans_palette(img, k)
    labels, _ = _snap(img, pal)
    q = pal[labels]
    if median > 1:
        q = pal[_snap(cv2.medianBlur(q, median), pal)[0]]
    return q


def face_mask(img: np.ndarray, faces=None, grow: float = 1.7) -> np.ndarray:
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    for x, y, fw, fh in (detect_faces(img) if faces is None else faces):
        cx, cy = x + fw / 2, y + fh / 2
        cv2.ellipse(mask, (int(cx), int(cy + fh * 0.1)), (int(fw * grow / 2), int(fh * grow * 0.65)), 0, 0, 360, 1, -1)
    return mask.astype(bool)


def teacher(img: np.ndarray, style: str, faces=None) -> np.ndarray:
    """Target paint map (HxWx3 uint8) for `style`."""
    if style == "sharp":
        return flatten(img, 128, 3)
    if style == "poster":
        return flatten(cv2.bilateralFilter(img, 9, 60, 9), 8, 7)
    if style == "loose":
        h, w = img.shape[:2]
        soft = cv2.resize(cv2.resize(img, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA), (w, h),
                          interpolation=cv2.INTER_CUBIC)
        return flatten(cv2.bilateralFilter(soft, 9, 40, 9), 24, 9)
    if style == "portrait":
        m = face_mask(img, faces)
        out = teacher(img, "loose")
        if m.any():
            out[m] = teacher(img, "sharp")[m]
        return out
    raise ValueError(style)
