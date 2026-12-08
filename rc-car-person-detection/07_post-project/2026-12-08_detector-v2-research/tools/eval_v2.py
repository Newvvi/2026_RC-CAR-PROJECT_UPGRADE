"""Group-bootstrap evaluation of boxes/scores ONNX detectors (RESEARCH_SPEC §8: E1/E2/E3).

usage:
  python -s tools/eval_v2.py --set e1 model_a.onnx teacher_fixed.onnx@stretch [--boot 1000] [--out results/eval/x.jsonl]
sets:
  e1        v1_grouped valid, all 1,531 images, 419 source groups (bootstrap unit = group)
  e1s2      e1 every 2nd image (= the 2026-12-06 model-zoo tables)
  e2dev     clean-unseen images that are in valid (teacher never saw them)
  e2final   clean-unseen 509 incl. test  -> needs --allow-test (final, once)
  coco      COCO val2017 person set from tools/prepare_coco_person.py (E3: crowd-ignore, indoor flag)
  dir:PATH  any YOLO-format images dir (e.g. the 640px packed valid on Colab); groups from --groups if given
  list:TXT  image names (one per line) under v1_grouped valid/ or test/
model suffix '@stretch' = plain resize instead of letterbox (teacher_* were trained that way).
Every model is fed exactly like rc_car_v2 (cv2 INTER_LINEAR letterbox, pad 114, boxes clamped to the image);
--resize pil --no-clamp reproduces the 2026-12-06 zoo eval_onnx.py numbers exactly.
GT and predictions are compared in a 448x336 letterboxed reference frame so size bins mean the same for all
models.  conf >= 0.05, NMS 0.5, top 100.  The first model is the baseline for paired deltas.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rc_detector_v2.evaluation import KEY_METRICS, GroupEval, ImageRecord, bootstrap, slices_for, to_ref  # noqa: E402
from rc_detector_v2.preprocess import letterbox, read_bgr, to_tensor  # noqa: E402

V1_ROOT = Path(os.environ.get("RC_V1_ROOT", r"C:/Users/Parkj/Desktop/folder/2026_01/deeplearning/01_model/data/processed/v1_grouped"))
DATA_ROOT = Path(os.environ.get("RC_V2_BUILD", r"C:/Users/Parkj/Desktop/folder/2026_01/deeplearning/01_model/data/processed/rc_v2_build"))
CLEAN_LIST = ROOT.parent / "2026-12-06_pi4-model-zoo" / "results" / "clean_unseen_509.txt"


# ---- data ---------------------------------------------------------------------------------------------
def load_groups(path: Path | None) -> dict[str, str]:
    """image file name -> group id, from split_manifest.csv (output_image, group_id) or groups.csv (name, group)."""
    if path is None or not path.exists():
        return {}
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if rows and "output_image" in rows[0]:
        return {Path(r["output_image"].replace("\\", "/")).name: r["group_id"] for r in rows}
    return {r["name"]: r["group"] for r in rows}


def read_yolo(lab: Path, w: int, h: int) -> np.ndarray:
    """YOLO txt -> [G,4] xyxy source px (class column ignored: single class)."""
    out = []
    if lab.exists():
        for line in lab.read_text().splitlines():
            t = line.split()
            if len(t) >= 5:
                cx, cy, bw, bh = (float(v) for v in t[1:5])
                out.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return np.asarray(out, np.float32).reshape(-1, 4)


def build_items(a: argparse.Namespace) -> list[dict]:
    """-> [{"img": Path, "group": str, "indoor": bool|None, "crowd": [K,4] normalized xywh | None}]"""
    s = a.set
    groups = load_groups(a.groups)
    meta: dict = {}
    if s in ("e1", "e1s2"):
        imgs = sorted((V1_ROOT / "valid" / "images").glob("*.jpg"))[:: 2 if s == "e1s2" else 1]
    elif s in ("e2dev", "e2final") or s.startswith("list:"):
        lst = CLEAN_LIST if s.startswith("e2") else Path(s[5:])
        names = [ln.strip().split("/")[-1] for ln in lst.read_text(encoding="utf-8").splitlines() if ln.strip()]
        imgs = []
        for n in names:
            for sp in ("valid", "test"):
                p = V1_ROOT / sp / "images" / n
                if p.exists():
                    imgs.append(p)
        if s == "e2dev":
            imgs = [p for p in imgs if p.parent.parent.name == "valid"]
    elif s == "coco":
        root = a.coco_root
        imgs = sorted((root / "images").glob("*.jpg"))
        meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    elif s.startswith("dir:"):
        imgs = sorted(Path(s[4:]).glob("*.jpg"))
    else:
        raise SystemExit(f"unknown set {s!r}")
    if not imgs:
        raise SystemExit(f"set {s!r}: no images found")
    if any(p.parent.parent.name == "test" for p in imgs) and not a.allow_test:
        raise SystemExit("this set contains v1_grouped/test images: pass --allow-test (final evaluation only)")
    if a.limit:
        imgs = imgs[: a.limit]
    items = []
    for p in imgs:
        m = meta.get(p.stem, {})
        items.append({"img": p, "group": groups.get(p.name, p.name), "indoor": m.get("indoor"),
                      "crowd": np.asarray(m.get("crowd", []), np.float32).reshape(-1, 4)})
    return items


# ---- inference ----------------------------------------------------------------------------------------
def nms_np(b: np.ndarray, s: np.ndarray, iou: float, top: int) -> np.ndarray:
    import torch
    import torchvision
    return torchvision.ops.nms(torch.from_numpy(b), torch.from_numpy(s), iou).numpy()[:top]


def pil_letterbox(bgr: np.ndarray, w: int, h: int, stretch: bool):
    """zoo-compatible PIL bilinear path (antialiased) -> (canvas BGR, Letterbox)."""
    from PIL import Image

    from rc_detector_v2.preprocess import PAD_VALUE, Letterbox
    im = Image.fromarray(bgr[:, :, ::-1]); w0, h0 = im.size
    if stretch:
        return np.asarray(im.resize((w, h), Image.BILINEAR))[:, :, ::-1], Letterbox(w / w0, h / h0, 0, 0, w0, h0)
    s = min(w / w0, h / h0); rw, rh = max(1, round(w0 * s)), max(1, round(h0 * s)); px, py = (w - rw) // 2, (h - rh) // 2
    c = Image.new("RGB", (w, h), (PAD_VALUE,) * 3); c.paste(im.resize((rw, rh), Image.BILINEAR), (px, py))
    return np.asarray(c)[:, :, ::-1], Letterbox(s, s, px, py, w0, h0)


def run_model(path: str, items: list[dict], a: argparse.Namespace) -> tuple[list[ImageRecord], dict]:
    import onnxruntime as ort
    stretch = path.endswith("@stretch")
    path = path.removesuffix("@stretch")
    so = ort.SessionOptions(); so.intra_op_num_threads = a.threads
    se = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    inp = se.get_inputs()[0]
    _, _, H, W = inp.shape
    recs: list[ImageRecord] = []
    t0 = time.time()

    def load(it: dict):
        bgr = read_bgr(str(it["img"]))
        h0, w0 = bgr.shape[:2]
        canvas, lb = (pil_letterbox(bgr, W, H, stretch) if a.resize == "pil" else letterbox(bgr, W, H, stretch))
        lab = it["img"].parent.parent / "labels" / (it["img"].stem + ".txt")
        return it, to_tensor(canvas), lb, read_yolo(lab, w0, h0), (w0, h0)

    with ThreadPoolExecutor(4) as ex:
        for it, x, lb, gt_src, (w0, h0) in ex.map(load, items):
            b, s = se.run(None, {inp.name: x})
            b, s = b[0].astype(np.float32), s[0].astype(np.float32)          # [N,4] input px, [N]
            k = s >= 0.05
            b, s = b[k], s[k]
            keep = nms_np(b, s, a.nms, 100) if len(s) else np.zeros(0, np.int64)
            src = lb.to_source(b[keep]) if not a.no_clamp else                 (b[keep] - np.array([lb.px, lb.py, lb.px, lb.py], np.float32)) / np.array([lb.sx, lb.sy, lb.sx, lb.sy], np.float32)
            det = to_ref(src, w0, h0)
            crowd = it["crowd"]
            ign = None
            if len(crowd):
                cx, cy, cw, ch = crowd.T * np.array([[w0], [h0], [w0], [h0]], np.float32)
                ign = to_ref(np.stack([cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2], 1), w0, h0)
            recs.append(ImageRecord(group=it["group"], gt=to_ref(gt_src, w0, h0), det=det, scores=s[keep],
                                    gt_slices=slices_for(gt_src, w0, h0),
                                    img_slices=frozenset({"indoor"} if it["indoor"] else ()), ignore=ign))
    info = {"model": Path(path).name, "size": f"{W}x{H}", "stretch": stretch, "sec": round(time.time() - t0, 1)}
    return recs, info


# ---- main ---------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+")
    ap.add_argument("--set", default="e1")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resize", choices=("cv2", "pil"), default="cv2")
    ap.add_argument("--nms", type=float, default=0.5)
    ap.add_argument("--thr", default="", help="comma list of fixed operating thresholds per model (default best-F1)")
    ap.add_argument("--groups", type=Path, default=V1_ROOT / "reports" / "split_manifest.csv")
    ap.add_argument("--coco-root", type=Path, default=DATA_ROOT / "coco_val_person")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--no-clamp", action="store_true", help="do not clamp boxes to the image (zoo eval_onnx.py behaviour)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    items = build_items(a)
    n_groups = len({it["group"] for it in items})
    print(f"set {a.set}: {len(items)} images, {n_groups} groups, resize {a.resize}, boot {a.boot}", flush=True)
    evals, infos = [], []
    for m in a.models:
        recs, info = run_model(m, items, a)
        evals.append(GroupEval(recs)); infos.append(info)
        print(f"  {info['model']} done in {info['sec']} s", flush=True)
    thrs = [float(t) if t else None for t in a.thr.split(",")] if a.thr else None
    if thrs is not None and len(thrs) != len(evals):
        raise SystemExit("--thr needs one value per model (empty = best-F1)")
    res = bootstrap(evals, n_boot=a.boot, seed=a.seed, op_thrs=thrs) if a.boot else \
        [e.metrics(op_thr=(thrs[i] if thrs else None)) for i, e in enumerate(evals)]
    rows = [{**info, "set": a.set, "resize": a.resize, "n_img": len(items), "n_groups": n_groups, "boot": a.boot, **r}
            for info, r in zip(infos, res)]
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # compact table
    keys = [k for k in KEY_METRICS if k in rows[0]] + [k for k in rows[0] if k.startswith("recall_slice_") or k.startswith("recall_img_")]
    print("| model | " + " | ".join(keys) + " | op_thr |")
    print("|---|" + "---:|" * (len(keys) + 1))
    for r in rows:
        cells = []
        for k in keys:
            v = r.get(k, float("nan"))
            ci = r.get(f"{k}_ci")
            cells.append(f"{v:.3f}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else ""))
        print(f"| {r['model']}{'@stretch' if r['stretch'] else ''} | " + " | ".join(cells) + f" | {r['op_thr']:.2f} |")
    for r in rows[1:]:
        d = [f"{k} {r[f'd_{k}']:+.3f} [{r[f'd_{k}_ci'][0]:+.3f}, {r[f'd_{k}_ci'][1]:+.3f}] p<=0 {r[f'd_{k}_p_le0']:.2f}"
             for k in ("map50_95", "recall@p0.75", "best_f1") if f"d_{k}" in r]
        if d:
            print(f"Δ {r['model']} vs {rows[0]['model']}: " + "; ".join(d))


if __name__ == "__main__":
    main()
