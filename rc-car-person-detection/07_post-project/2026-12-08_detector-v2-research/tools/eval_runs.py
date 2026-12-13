"""Evaluate the runs of a Colab runs/ folder against the car model (S1_HN2): one inference pass per model, then one
paired group bootstrap whose replicates serve every pairwise delta (RESEARCH_SPEC §8: E1/E2/E3).

usage:
  python -s tools/eval_runs.py RUNS_DIR --set e1 --out results/eval/phase2a_e1 [--boot 1000]
         [--runs p2a_B_adamw,p1_B] [--pairs p1_B:p2a_B_adamw,p1_ref:p2a_ref_adamw] [--save-reps]
RUNS_DIR/<run>/model.onnx are evaluated after S1_HN2 (zoo ONNX); every run is paired against S1_HN2, plus --pairs
(base:model, delta = model - base).  Sets, preprocessing and metrics are those of tools/eval_v2.py (cv2 letterbox +
clamp, conf 0.05, NMS 0.5, top 100, best-F1 operating point).
writes OUT.jsonl (per model: eval_v2.py row + "run" + "<k>_ci"), OUT_delta.jsonl (pairs), OUT_reps.npz (--save-reps).
The bootstrap repeats rc_detector_v2.evaluation.bootstrap (same rng stream, op_thr fixed at the full-data point), so a
model's CI does not depend on which other models are evaluated with it.  Slice recalls get CIs too.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import eval_v2 as ev  # noqa: E402  (puts ROOT/src on sys.path)
from rc_detector_v2.evaluation import KEY_METRICS, GroupEval  # noqa: E402

S1_HN2 = ROOT.parent / "2026-12-06_pi4-model-zoo" / "models" / "s1_hn2_320x240_fp32.onnx"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs_dir", type=Path)
    ap.add_argument("--set", default="e1", help="e1 | e1s2 | e2dev | e2final | coco | dir:PATH | list:TXT (as tools/eval_v2.py)")
    ap.add_argument("--out", type=Path, required=True, help="output prefix, e.g. results/eval/phase2a_e1")
    ap.add_argument("--runs", default="", help="comma list of run folders (default: every folder with model.onnx)")
    ap.add_argument("--pairs", default="", help="extra comma list base:model")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--save-reps", action="store_true")
    ap.add_argument("--allow-test", action="store_true",
                    help="allow v1_grouped/test images (e2final, dir:<v1_grouped>/test/images = T): final evaluation, once")
    a = ap.parse_args()

    if a.boot < 1:
        raise SystemExit("--boot must be >= 1 (use tools/eval_v2.py --boot 0 for point estimates only)")
    if a.runs:
        runs = [r.strip() for r in a.runs.split(",") if r.strip()]
    else:
        runs = sorted(p.name for p in a.runs_dir.iterdir() if (p / "model.onnx").exists())
    models = [("S1_HN2", str(S1_HN2))] + [(r, str(a.runs_dir / r / "model.onnx")) for r in runs]
    names = [n for n, _ in models]
    if len(set(names)) != len(names):
        raise SystemExit(f"duplicate model names (a run may not be called S1_HN2): {names}")
    missing = [p for _, p in models if not Path(p).exists()]
    if missing:
        raise SystemExit(f"missing ONNX: {missing}")
    extra = []
    for p in (q.strip() for q in a.pairs.split(",") if q.strip()):
        parts = [x.strip() for x in p.split(":")]
        if len(parts) != 2:
            raise SystemExit(f"bad --pairs item {p!r}: want base:model")
        extra.append(tuple(parts))
    pairs = list(dict.fromkeys([("S1_HN2", r) for r in runs] + extra))      # ordered, no duplicate rows
    for base, other in pairs:
        if base not in names or other not in names:
            raise SystemExit(f"pair {base}:{other}: both must be evaluated models {names}")

    ns = argparse.Namespace(set=a.set, resize="cv2", nms=0.5, thr="", groups=ev.V1_ROOT / "reports" / "split_manifest.csv",
                            coco_root=ev.DATA_ROOT / "coco_val_person", allow_test=a.allow_test, no_clamp=False, limit=0,
                            threads=a.threads)
    items = ev.build_items(ns)
    n_groups = len({it["group"] for it in items})
    print(f"set {a.set}: {len(items)} images, {n_groups} groups, {len(models)} models, boot {a.boot}", flush=True)
    evals, infos = [], []
    for name, path in models:
        recs, info = ev.run_model(path, items, ns)
        evals.append(GroupEval(recs)); infos.append({"run": name, **info})
        print(f"  {name:18s} {info['size']:8s} inference {info['sec']:6.1f} s", flush=True)

    points = [e.metrics() for e in evals]
    fixed = [p["op_thr"] for p in points]                      # operating point is a model property: fix it
    keys = list(KEY_METRICS) + sorted(k for k in points[0] if k.startswith(("recall_slice_", "recall_img_")))
    keys = [k for k in keys if k in points[0]]
    rng = np.random.default_rng(a.seed)
    ng = len(evals[0].groups)
    reps = np.full((len(evals), a.boot, len(keys)), np.nan)   # [M, B, K]
    t0 = time.time()
    for b in range(a.boot):
        counts = rng.multinomial(ng, np.full(ng, 1.0 / ng))
        for k, e in enumerate(evals):
            m = e.metrics(e.group_weights(counts), op_thr=fixed[k])
            reps[k, b] = [m.get(key, np.nan) for key in keys]
        if (b + 1) % 200 == 0:
            print(f"  boot {b + 1}/{a.boot}  {time.time() - t0:.0f} s", flush=True)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{a.out}.jsonl", "w", encoding="utf-8") as f:
        for k, (info, p) in enumerate(zip(infos, points)):
            row = {**info, "set": a.set, "resize": "cv2", "n_img": len(items), "n_groups": n_groups, "boot": a.boot, **p}
            for j, key in enumerate(keys):
                row[f"{key}_ci"] = [float(np.nanpercentile(reps[k, :, j], 2.5)), float(np.nanpercentile(reps[k, :, j], 97.5))]
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    idx = {n: i for i, n in enumerate(names)}
    with open(f"{a.out}_delta.jsonl", "w", encoding="utf-8") as f:
        for base, other in pairs:
            i, k = idx[base], idx[other]
            row = {"set": a.set, "base": base, "model": other, "boot": a.boot}
            for j, key in enumerate(keys):
                d = reps[k, :, j] - reps[i, :, j]
                sign = -1.0 if key.startswith("foot_err") else 1.0       # lower foot error is better
                row[f"d_{key}"] = float(points[k].get(key, np.nan) - points[i].get(key, np.nan))  # key absent: no hits at op_thr
                row[f"d_{key}_ci"] = [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))]
                row[f"d_{key}_p_le0"] = float(np.nanmean(sign * d <= 0))
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    if a.save_reps:
        np.savez_compressed(f"{a.out}_reps.npz", reps=reps, names=np.array(names), keys=np.array(keys))
    for k, (n, p) in enumerate(zip(names, points)):
        j = keys.index("map50_95")
        lo, hi = np.nanpercentile(reps[k, :, j], [2.5, 97.5])
        print(f"  {n:18s} mAP {p['map50_95']:.3f} [{lo:.3f}, {hi:.3f}]  best-F1 {p['best_f1']:.3f}  op_thr {p['op_thr']:.2f}")
    print(f"wrote {a.out}.jsonl, {a.out}_delta.jsonl  (bootstrap {time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
