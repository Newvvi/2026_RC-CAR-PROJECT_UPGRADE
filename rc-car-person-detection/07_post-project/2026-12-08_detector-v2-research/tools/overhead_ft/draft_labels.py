"""Draft boxes for the frames, from a bigger teacher -> <data>/draft/.  A person still has to confirm them (review_labels.py).

  python -s tools/overhead_ft/draft_labels.py                                  # COCO yolo26x.pt at 960 px, CPU, no Colab units
  python -s tools/overhead_ft/draft_labels.py --teacher .../r46_448x336_fp32.onnx   # any boxes/scores ONNX, no Ultralytics needed

The model being scored may not draft its own answer sheet: its misses would be missing from the labels and recall would
look better than it is.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from common import BASE_ONNX_SHA, BASE_PT_SHA, R, data_root, load_frames, sha256_file, utf8

sys.path.insert(0, str(R / "tools"))
from kd_labels import run_onnx, run_pt  # noqa: E402


def main() -> int:
    utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--teacher", default="yolo26x.pt", help="Ultralytics .pt (name = auto-download) or boxes/scores .onnx")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    root = data_root(a.data)
    t = Path(a.teacher)
    if t.is_file() and sha256_file(t) in (BASE_ONNX_SHA, BASE_PT_SHA):
        raise SystemExit("채점할 모델(p3_kd_B_s1)로는 정답 초안을 만들 수 없어요. 놓친 사람이 정답에서도 빠져요.")
    todo = [s for s in load_frames(root) if not (root / "labels" / f"{s}.txt").exists() and not (root / "draft" / f"{s}.txt").exists()]
    if not todo:
        print("초안을 만들 새 프레임이 없어요")
        return 0
    paths = [root / "images" / f"{s}.jpg" for s in todo]
    if not t.is_absolute() and not t.exists() and t.suffix == ".pt":
        t = root / t.name                                       # auto-download lands in the data folder, not in the repo
    preds = run_pt(t, paths, a.imgsz, a.conf, a.device, 8) if t.suffix == ".pt" else run_onnx(t, paths, a.conf)
    (root / "draft").mkdir(exist_ok=True)
    n = 0
    for s, p in zip(todo, preds):
        n += len(p)
        (root / "draft" / f"{s}.txt").write_text("".join(
            f"0 {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f} {c:.3f}\n" for x1, y1, x2, y2, c in p), encoding="utf-8")
    print(f"초안 {len(todo)}장 · 상자 {n}개 -> {root / 'draft'}\n다음: python -s tools/overhead_ft/review_labels.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
