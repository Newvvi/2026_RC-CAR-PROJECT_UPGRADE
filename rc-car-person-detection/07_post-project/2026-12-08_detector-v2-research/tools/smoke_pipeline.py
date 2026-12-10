"""End-to-end CPU smoke test of the Colab flow (Phase 0-4 gate).  Reports the number of failed steps (target 0).

  python -s tools/smoke_pipeline.py --data <dir containing rc_v2_data/> --work <scratch dir>

Steps (each runs in a subprocess exactly as the notebook does: cwd = code root, PYTHONPATH = src):
  1 contract tests
  2 rc backend   : smoke_rc   (d_n_dw_p2 320x240, 10 imgs/source, 1 epoch) -> model.onnx -> done.json
  3 yolo backend : smoke_yolo (yolo26n ReLU, 1 epoch)                      -> model.onnx -> done.json
  4 KD labels from the smoke YOLO teacher, then smoke_kd (d_t_p2 384x288 + KD loss)
  5 group evaluation CLI (eval_v2.py, dir: set, groups.csv, bootstrap 100) on all three ONNX files
  6 resume / skip: re-running a finished run must be a no-op ("done.json exists")
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]


def run(name: str, cmd: list[str], fails: list[str], expect: str | None = None) -> str:
    t = time.time()
    env = {**os.environ, "PYTHONPATH": str(CODE / "src"), "PYTHONIOENCODING": "utf-8"}
    p = subprocess.run(cmd, cwd=CODE, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = p.stdout + p.stderr
    ok = p.returncode == 0 and (expect is None or expect in out)
    print(f"[{'ok' if ok else 'FAIL'}] {name} ({time.time() - t:.0f} s)")
    if not ok:
        fails.append(name)
        print("\n".join(out.splitlines()[-25:]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="directory that contains rc_v2_data/")
    ap.add_argument("--work", type=Path, required=True)
    a = ap.parse_args()
    a.data, a.work = a.data.resolve(), a.work.resolve()        # subprocesses run with cwd = code root
    data, runs = a.data / "rc_v2_data", a.work / "runs"
    py = [sys.executable, "-s"]
    fails: list[str] = []
    run("1 contract tests", py + ["tools/contract_tests.py"], fails, expect="ALL PASS")
    tr = py + ["-m", "rc_detector_v2.train", "--data", str(data), "--device", "cpu"]
    run("2 train rc (1 epoch) + export", tr + ["--config", "configs/smoke_rc.json", "--out", str(runs / "smoke_rc")], fails, expect="DONE")
    run("3 train yolo (1 epoch) + export", tr + ["--config", "configs/smoke_yolo.json", "--out", str(runs / "smoke_yolo")], fails, expect="DONE")
    kd_json = a.work / "kd_labels_smoke.json"                     # never inside the data dir (it would ship in rc_v2_data.zip)
    run("4a KD labels (teacher = smoke yolo .pt)", py + ["tools/kd_labels.py", "--teacher", str(runs / "smoke_yolo/weights/best.pt"),
        "--data", str(data), "--device", "cpu", "--conf", "0.001", "--limit", "40", "--out", str(kd_json)], fails, expect="wrote")
    run("4a2 KD labels (teacher = smoke yolo .onnx)", py + ["tools/kd_labels.py", "--teacher", str(runs / "smoke_yolo/model.onnx"),
        "--data", str(data), "--conf", "0.001", "--limit", "10", "--out", str(a.work / "kd_labels_smoke_onnx.json")], fails, expect="wrote")
    run("4b train rc + KD", tr + ["--config", "configs/smoke_kd.json", "--out", str(runs / "smoke_kd"), "--set", f"kd.labels={kd_json.as_posix()}"],
        fails, expect="kd_cls")
    for r in ("smoke_rc", "smoke_yolo", "smoke_kd"):
        run(f"5 eval_v2 CLI on {r}/model.onnx", py + ["tools/eval_v2.py", str(runs / r / "model.onnx"), "--set", f"dir:{data / 'v1_grouped/valid/images'}",
            "--groups", str(data / "groups.csv"), "--limit", "10", "--boot", "100", "--out", str(a.work / "smoke_eval.jsonl")], fails, expect="| model |")
    run("6 resume/skip finished run", tr + ["--config", "configs/smoke_rc.json", "--out", str(runs / "smoke_rc")], fails, expect="nothing to do")
    print(f"\nSMOKE {'PASS' if not fails else 'FAIL'}: {len(fails)} failed step(s) {fails if fails else ''}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
