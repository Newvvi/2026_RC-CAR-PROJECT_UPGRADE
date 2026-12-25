"""overhead_ft shared pieces: data folder rules, model constants, and the exact preprocessing the exhibition camera runs.

Data folder (always OUTSIDE any git repository; default ~/rc_overhead_data, or $RC_OVERHEAD_ROOT, or --data):
  images/<session>__<n>.jpg   frames            frames.json   per frame: session, t, place, height_m, persons
  draft/<stem>.txt            teacher drafts    labels/<stem>.txt   labels a person confirmed (empty file = nobody)
  reports/                    scores, error pictures             ft_pack/   training package for Colab
  ft_history.json             sessions of every package made: one that was trained on is never used for the final score
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

R = Path(__file__).resolve().parents[2]                         # research folder
sys.path.insert(0, str(R / "src"))
from rc_detector_v2.preprocess import letterbox, to_tensor  # noqa: E402

BASE_ONNX = R.parent / "2026-12-06_pi4-model-zoo" / "models" / "rc_v2_B_320x240_fp32.onnx"
BASE_ONNX_SHA = "035453c6e1a08c9d7972ce96935986f78929844ffbdd00868418100d0b0c290d"      # = p3_kd_B_s1/model.onnx
BASE_PT_SHA = "4e7f19fdb6a66e58116c5b41604f944930789b74e3d7f4ad5659e83c6a185943"        # = p3_kd_B_s1/best.pt
PRE_SIZE = (448, 336)       # cleanroom pi/vision config detector.pre_size
THR, NMS_IOU, MAX_DET = 0.25, 0.5, 100
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def utf8() -> None:
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")


# ---- people pictures never go into git ----------------------------------------------------------------------
def git_root(p: Path) -> Path | None:
    p = p.expanduser().resolve()
    return next((q for q in (p, *p.parents) if (q / ".git").exists()), None)


def outside_repo(p: Path, what: str) -> Path:
    """Resolved path, or stop: people pictures, labels and packages are not allowed inside a git repository."""
    p = Path(p).expanduser().resolve()
    g = git_root(p)
    if g is not None:
        raise SystemExit(f"중단: {what} 경로가 Git 저장소 안이에요 ({p}, 저장소 {g}).\n"
                         f"사람 영상·라벨은 저장소 밖에 두세요. 예: {Path.home() / 'rc_overhead_data'}")
    return p


def data_root(arg: Path | None) -> Path:
    return outside_repo(arg or Path(os.environ.get("RC_OVERHEAD_ROOT", Path.home() / "rc_overhead_data")), "데이터 폴더")


# ---- files --------------------------------------------------------------------------------------------------
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_jpg(p: Path, bgr: np.ndarray, q: int = 95) -> None:
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, q])
    if not ok:
        raise ValueError(f"encode failed: {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(p))                                          # unicode-safe on Windows


def load_frames(root: Path) -> dict[str, dict]:
    p = root / "frames.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def save_frames(root: Path, frames: dict[str, dict]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / "frames.json.part"
    tmp.write_text(json.dumps(frames, ensure_ascii=False, indent=0), encoding="utf-8")
    tmp.replace(root / "frames.json")


def load_history(root: Path) -> list[dict]:
    """every training package made so far: [{"made", "sessions": {train, valid, holdout}}] (ft_pack itself is rebuilt each time)"""
    h, info = root / "ft_history.json", root / "ft_pack" / "pack_info.json"
    if h.exists():
        return json.loads(h.read_text(encoding="utf-8"))
    return [{"made": "", "sessions": json.loads(info.read_text(encoding="utf-8"))["sessions"]}] if info.exists() else []


def used_sessions(history: list[dict]) -> set[str]:
    """sessions a fine-tuned model may have learned from: never a fair final score again"""
    return {s for h in history for k in ("train", "valid") for s in h["sessions"][k]}


def read_yolo(p: Path, w: int, h: int) -> np.ndarray:
    """YOLO txt -> [G,4] xyxy px"""
    t = [[float(v) for v in ln.split()[1:5]] for ln in p.read_text(encoding="utf-8").splitlines() if len(ln.split()) >= 5]
    b = np.asarray(t, np.float32).reshape(-1, 4)
    return np.stack([(b[:, 0] - b[:, 2] / 2) * w, (b[:, 1] - b[:, 3] / 2) * h,
                     (b[:, 0] + b[:, 2] / 2) * w, (b[:, 1] + b[:, 3] / 2) * h], 1)


# ---- inference exactly like the cleanroom Pi (2026_27_CLEANROOM-ENV-CONTROL pi/vision/detector.py) ----------
def pre_resize(bgr: np.ndarray, pre: tuple[int, int] | None = PRE_SIZE) -> np.ndarray:
    """big camera frame -> fits pre_size (INTER_AREA, never enlarged)"""
    h, w = bgr.shape[:2]
    s = min(pre[0] / w, pre[1] / h) if pre else 1.0
    return cv2.resize(bgr, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA) if s < 1.0 else bgr


class Deployed:
    """boxes/scores ONNX -> detect(frame) = (boxes [K,4] frame px, scores [K]) for score >= conf, NMS 0.5, top 100."""

    def __init__(self, onnx: Path, conf: float = 0.05, threads: int = 0) -> None:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.se = ort.InferenceSession(str(onnx), so, providers=["CPUExecutionProvider"])
        inp = self.se.get_inputs()[0]
        self.name, self.conf = inp.name, conf
        _, _, self.h, self.w = inp.shape

    def detect(self, bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        import torch
        import torchvision
        small = pre_resize(bgr)
        canvas, lb = letterbox(small, self.w, self.h)
        b, s = self.se.run(["boxes", "scores"], {self.name: to_tensor(canvas)})
        b, s = b[0].astype(np.float32), s[0].astype(np.float32)
        k = (s >= np.float32(self.conf)) & np.isfinite(b.sum(1)) & (b[:, 2] - b[:, 0] > 1) & (b[:, 3] - b[:, 1] > 1)
        b, s = b[k], s[k]
        keep = torchvision.ops.nms(torch.from_numpy(b), torch.from_numpy(s), NMS_IOU).numpy()[:MAX_DET]
        sx, sy = bgr.shape[1] / small.shape[1], bgr.shape[0] / small.shape[0]
        return lb.to_source(b[keep]) * np.array([sx, sy, sx, sy], np.float32), s[keep]
