"""Inference-time preprocessing shared by training validation, tools/eval_v2.py and the Colab notebook.

Bit-for-bit port of rc_car_v2/src/ai/Preprocess.cpp `letterbox()` + `makeInputTensor()`:
  scale = min(W/w, H/h); new = round(w*scale), round(h*scale); pad = (W-new)//2 left/top, rest right/bottom;
  cv2.resize INTER_LINEAR, border value 114, BGR->RGB, /255, NCHW.  stretch=True = keepAspect false (teacher_*).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

PAD_VALUE = 114


@dataclass(frozen=True)
class Letterbox:
    sx: float      # input px per source px (x)
    sy: float
    px: float      # left pad (input px)
    py: float      # top pad
    src_w: int
    src_h: int

    def to_source(self, boxes: np.ndarray) -> np.ndarray:
        """[N,4] xyxy input px -> source px, clamped to the image (rc_car_v2 unletterbox)."""
        b = boxes.astype(np.float32).copy()
        b[:, [0, 2]] = (b[:, [0, 2]] - self.px) / self.sx
        b[:, [1, 3]] = (b[:, [1, 3]] - self.py) / self.sy
        b[:, [0, 2]] = b[:, [0, 2]].clip(0, self.src_w)
        b[:, [1, 3]] = b[:, [1, 3]].clip(0, self.src_h)
        return b


def letterbox(bgr: np.ndarray, w: int, h: int, stretch: bool = False, interp: int = cv2.INTER_LINEAR
              ) -> tuple[np.ndarray, Letterbox]:
    """bgr uint8 [h0, w0, 3] -> canvas uint8 [h, w, 3] (still BGR) + mapping."""
    h0, w0 = bgr.shape[:2]
    if stretch:
        out = bgr if (w0, h0) == (w, h) else cv2.resize(bgr, (w, h), interpolation=interp)
        return out, Letterbox(w / w0, h / h0, 0.0, 0.0, w0, h0)
    s = min(w / w0, h / h0)
    nw, nh = int(round(w0 * s)), int(round(h0 * s))   # std::round == round-half-away; equal for these values
    pw, ph = w - nw, h - nh
    left, top = pw // 2, ph // 2
    r = bgr if (nw, nh) == (w0, h0) else cv2.resize(bgr, (nw, nh), interpolation=interp)
    if pw or ph:
        r = cv2.copyMakeBorder(r, top, ph - top, left, pw - left, cv2.BORDER_CONSTANT, value=(PAD_VALUE,) * 3)
    return r, Letterbox(s, s, float(left), float(top), w0, h0)


def to_tensor(canvas_bgr: np.ndarray) -> np.ndarray:
    """uint8 BGR [h, w, 3] -> float32 RGB 0-1 [1, 3, h, w] (contiguous)."""
    return np.ascontiguousarray(canvas_bgr[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0


def read_bgr(path: str, reduce: int = 1) -> np.ndarray:
    """cv2.imread with optional JPEG DCT-domain downscale (2/4/8) — much cheaper decode for large files."""
    flag = {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2, 4: cv2.IMREAD_REDUCED_COLOR_4,
            8: cv2.IMREAD_REDUCED_COLOR_8}[reduce]
    buf = np.fromfile(path, np.uint8)                      # unicode-safe on Windows
    im = cv2.imdecode(buf, flag)
    if im is None:
        raise FileNotFoundError(path)
    return im
