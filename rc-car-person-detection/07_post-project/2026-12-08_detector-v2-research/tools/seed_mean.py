"""Seed-averaged metrics and paired deltas of seed means, from `eval_runs.py --save-reps` output.

RESEARCH_SPEC §8 judges candidates on the mean of 2+ seeds; PHASE2B_REPORT §5 is the final rule that uses it.

usage:
  python -s tools/seed_mean.py results/eval/phase3_e1 --group C=p3_kd_C,p3_kd_C_s1 --group B=p3_kd_B,p3_kd_B_s1 \
         [--pairs B:C,S1_HN2:C,p2b_C:C]

Reads PREFIX.jsonl (full-data point estimates) and PREFIX_reps.npz (bootstrap replicates [M, B, K]; every model
shares the same group resamples, so means and deltas of replicates stay paired). Writes two files:
  PREFIX_seedmean.jsonl        one row per group: "<key>" = mean of the members' point values, "<key>_ci" =
                               2.5/97.5 percentiles of the replicate means.
  PREFIX_seedmean_delta.jsonl  one row per pair base:model: "d_<key>" = model - base (point), "d_<key>_ci",
                               "d_<key>_p_le0" (share of replicates where the model is not better; lower foot
                               error counts as better).
A run name that is not a group stands for a one-member group (e.g. S1_HN2, p2b_C).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SHOW = ("map50_95", "ap75", "best_f1", "recall@p0.75", "recall_small_16_32", "recall_slice_closeup",
        "recall_slice_upper_trunc", "recall_img_indoor", "foot_err_median")


def parse_groups(specs: list[str]) -> dict[str, list[str]]:
    """["C=a,b", ...] -> {"C": ["a", "b"]}"""
    out: dict[str, list[str]] = {}
    for s in specs:
        name, _, members = s.partition("=")
        if not name or not members:
            raise SystemExit(f"--group {s!r}: expected NAME=run1,run2")
        out[name] = [m for m in members.split(",") if m]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prefix", help="eval_runs.py --out prefix (needs PREFIX.jsonl and PREFIX_reps.npz)")
    ap.add_argument("--group", action="append", default=[], help="NAME=run1,run2 (repeatable)")
    ap.add_argument("--pairs", default="", help="comma list base:model of group or run names")
    a = ap.parse_args()

    rows = {r["run"]: r for r in map(json.loads, Path(f"{a.prefix}.jsonl").read_text(encoding="utf-8").splitlines())}
    z = np.load(f"{a.prefix}_reps.npz")
    reps: np.ndarray = z["reps"]                                   # [M, B, K]
    names = [str(n) for n in z["names"]]
    keys = [str(k) for k in z["keys"]]
    idx = {n: i for i, n in enumerate(names)}
    groups = parse_groups(a.group)
    pairs = [tuple(p.split(":")) for p in a.pairs.split(",") if p]

    def members(g: str) -> list[str]:
        ms = groups.get(g, [g])
        missing = [m for m in ms if m not in idx or m not in rows]
        if missing:
            raise SystemExit(f"{g}: runs not in {a.prefix}: {missing}")
        return ms

    def point(g: str, key: str) -> float:
        return float(np.mean([rows[m].get(key, np.nan) for m in members(g)]))   # NaN if any member lacks the key

    def rep_mean(g: str, j: int) -> np.ndarray:
        return reps[[idx[m] for m in members(g)], :, j].mean(axis=0)            # [B]; NaN propagates

    ref = rows[names[0]]
    with open(f"{a.prefix}_seedmean.jsonl", "w", encoding="utf-8") as f:
        for g in groups:
            row = {"group": g, "members": members(g), "set": ref.get("set"), "n_img": ref.get("n_img"),
                   "n_groups": ref.get("n_groups"), "boot": int(reps.shape[1])}
            for j, key in enumerate(keys):
                row[key] = point(g, key)
                row[f"{key}_ci"] = [float(v) for v in np.nanpercentile(rep_mean(g, j), [2.5, 97.5])]
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(f"{a.prefix}_seedmean_delta.jsonl", "w", encoding="utf-8") as f:
        for base, model in pairs:
            row = {"set": ref.get("set"), "base": base, "model": model, "boot": int(reps.shape[1])}
            for j, key in enumerate(keys):
                d = rep_mean(model, j) - rep_mean(base, j)                   # [B]
                sign = -1.0 if key.startswith("foot_err") else 1.0
                row[f"d_{key}"] = point(model, key) - point(base, key)
                row[f"d_{key}_ci"] = [float(v) for v in np.nanpercentile(d, [2.5, 97.5])]
                row[f"d_{key}_p_le0"] = float(np.nanmean(sign * d <= 0))
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    shown = [k for k in SHOW if k in keys]
    print(f"{a.prefix}: {ref.get('set')} | " + "  ".join(shown))
    for g in groups:
        print(f"  {g:8s} " + "  ".join(f"{point(g, k):.3f}" for k in shown))
    for base, model in pairs:
        print(f"  {model} - {base}: " + "  ".join(
            f"{k} {point(model, k) - point(base, k):+.3f}" for k in ("map50_95", "recall_slice_closeup") if k in keys))
    print(f"wrote {a.prefix}_seedmean.jsonl, {a.prefix}_seedmean_delta.jsonl")


if __name__ == "__main__":
    main()
