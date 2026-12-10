"""Offline teacher predictions for box-level KD (Phase 3) -> <data>/kd_labels.json.

  python -s tools/kd_labels.py --teacher /content/drive/MyDrive/rc_v2/runs/p3_teacher/weights/best.pt --data /content/data/rc_v2_data
  python -s tools/kd_labels.py --teacher some_boxes_scores_model.onnx --data D:/rc_v2_data --limit 10

Runs the teacher once over every training image (v1 train + COCO subset) on the original (un-augmented) image;
the trainer then pushes these boxes through the same augmentation as the GT, so one pass serves every epoch.
Output: {"<relative image path>": [[x1, y1, x2, y2, score], ...]} with coordinates normalised to the image.
Teacher = Ultralytics .pt (GPU, batched; person = class 0 for COCO-pretrained weights) or any boxes/scores ONNX.
The class teacher model (teacher_fixed) must NOT be used: it saw 83% of v1 valid+test (RESEARCH_SPEC T6).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rc_detector_v2.data import load_index  # noqa: E402
from rc_detector_v2.preprocess import letterbox, read_bgr, to_tensor  # noqa: E402


def run_pt(teacher: Path, paths: list[Path], imgsz: int, conf: float, device: str, batch: int) -> list[np.ndarray]:
    from ultralytics import YOLO
    m = YOLO(str(teacher))
    nc = len(m.names)
    if not imgsz:                                   # default: the size the teacher was trained at (p1_yolo26n: 320)
        v = m.overrides.get("imgsz", 640)
        imgsz = int(max(v)) if isinstance(v, (list, tuple)) else int(v)
    print(f"  teacher imgsz {imgsz}, classes {'[0] of ' + str(nc) if nc > 1 else 'single'}", flush=True)
    out = []
    for i in range(0, len(paths), batch):
        res = m.predict([str(p) for p in paths[i:i + batch]], imgsz=imgsz, conf=conf, iou=0.6, max_det=100,
                        classes=[0] if nc > 1 else None, device=device, verbose=False)
        for r in res:
            h, w = r.orig_shape
            b = r.boxes.xyxy.cpu().numpy() / np.array([w, h, w, h], np.float32)       # [K,4] normalised
            out.append(np.concatenate([b, r.boxes.conf.cpu().numpy()[:, None]], 1))   # [K,5]
        if (i // batch) % 50 == 0:
            print(f"  {min(i + batch, len(paths))}/{len(paths)}", flush=True)
    return out


def run_onnx(teacher: Path, paths: list[Path], conf: float) -> list[np.ndarray]:
    import onnxruntime as ort
    import torch
    import torchvision
    se = ort.InferenceSession(str(teacher), providers=["CPUExecutionProvider"])
    _, _, H, W = se.get_inputs()[0].shape
    out = []
    for p in paths:
        bgr = read_bgr(str(p))
        h0, w0 = bgr.shape[:2]
        c, lb = letterbox(bgr, W, H)
        b, s = se.run(None, {se.get_inputs()[0].name: to_tensor(c)})
        b, s = torch.from_numpy(b[0]).float(), torch.from_numpy(s[0]).float()
        k = s >= conf
        b, s = b[k], s[k]
        keep = torchvision.ops.nms(b, s, 0.6)[:100]
        src = lb.to_source(b[keep].numpy()) / np.array([w0, h0, w0, h0], np.float32)
        out.append(np.concatenate([src, s[keep].numpy()[:, None]], 1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None, help="default <data>/kd_labels.json")
    ap.add_argument("--imgsz", type=int, default=0, help=".pt teacher inference size; 0 = its training imgsz")
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--device", default="0")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if "teacher_fixed" in a.teacher.name or a.teacher.name.startswith("teacher_"):
        raise SystemExit("refusing: the class teacher model saw most of v1 valid/test (RESEARCH_SPEC T6)")
    entries = [e for e in load_index(a.data) if e.src in ("v1_train", "coco", "coco_neg")]
    if a.limit:
        entries = entries[: a.limit]
    paths = [a.data / e.img for e in entries]
    t0 = time.time()
    print(f"teacher {a.teacher.name} on {len(paths)} training images ...", flush=True)
    preds = run_pt(a.teacher, paths, a.imgsz, a.conf, a.device, a.batch) if a.teacher.suffix == ".pt" else run_onnx(a.teacher, paths, a.conf)
    res = {e.img: np.round(p, 4).tolist() for e, p in zip(entries, preds)}
    out = a.out or a.data / "kd_labels.json"
    out.write_text(json.dumps(res), encoding="utf-8")
    n = sum(len(v) for v in res.values())
    print(f"wrote {out}: {len(res)} images, {n} boxes ({n / max(len(res), 1):.1f}/img) in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
