"""Merge rc_bench CSV passes with the probe manifest -> results/latency_map.json + markdown table on stdout.
usage: python merge_results.py manifest.json pass1.csv [pass2.csv ...] > table.md"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from statistics import mean

man = json.loads(Path(sys.argv[1]).read_text())
runs: dict[str, list[dict[str, str]]] = {}
for p in sys.argv[2:]:
    for r in csv.DictReader(open(p, encoding="utf-8")):
        runs.setdefault(Path(r["model"]).name.removesuffix(".onnx"), []).append(r)
rows = []
for stem, rs in runs.items():
    meta = man.get(stem + ".onnx", {})
    p50 = [float(r["p50_ms"]) for r in rs]
    rows.append({"file": stem, "family": meta.get("family", "?"), "act": meta.get("act", "?"),
                 "size": meta.get("size", rs[0]["input"]), "params": meta.get("params", 0), "macs": meta.get("macs", 0),
                 "p50_ms": round(mean(p50), 1), "p50_spread_ms": round(max(p50) - min(p50), 1),
                 "infer_ms": round(mean(float(r["infer_ms"]) for r in rs), 1),
                 "p95_ms": round(mean(float(r["p95_ms"]) for r in rs), 1), "passes": len(rs)})
rows.sort(key=lambda r: (r["size"] not in ("320x240", "320x256"), r["p50_ms"]))
out = Path(sys.argv[2]).with_name("latency_map.json")
out.write_text(json.dumps(rows, indent=1))
print("| 모델 | 계열 | 입력 | params | GMAC | p50 ms (±) | p95 ms | GMAC/s | ≤70 ms |")
print("|---|---|---|---:|---:|---:|---:|---:|:---:|")
for r in rows:
    gps = r["macs"] / 1e6 / r["p50_ms"] if r["macs"] else 0
    print(f"| {r['file']} | {r['family']} | {r['size']} | {r['params'] / 1e6:.2f}M | {r['macs'] / 1e9:.3f} | "
          f"{r['p50_ms']:.1f} (±{r['p50_spread_ms'] / 2:.1f}) | {r['p95_ms']:.1f} | {gps:.1f} | {'✔' if r['p50_ms'] <= 70 else ''} |")
