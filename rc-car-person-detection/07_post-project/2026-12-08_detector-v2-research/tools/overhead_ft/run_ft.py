"""Fine-tune p3_kd_B_s1 on the overhead package, inside a fixed Colab budget.  Used by train_overhead_colab.ipynb and on a PC.

  python tools/overhead_ft/run_ft.py --cu-left 28.33 --base-data /content/data/rc_v2_data --overhead /content/data/rc_v2_overhead \
         --init /content/drive/MyDrive/rc_v2/init/rc_v2_p3_kd_B_s1_best.pt --runs /content/drive/MyDrive/rc_v2/runs_oh [--configs oh_ft_B]
  python -s tools/overhead_ft/run_ft.py --export-only <run folder>      # CPU: best.pt -> model.onnx, 0 units

Budget: no more units will be bought, so --cu-left (the number Colab shows now) minus --cu-reserve is all there is.  A run
that does not fit is not started; a running one stops at an epoch boundary and its best epoch is still exported.
Memory: yolo.cache=false, data.cache=false, data.workers=1 (configs/oh_ft_B.json) also on resume; gc + empty_cache between runs.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from common import BASE_PT_SHA, R, outside_repo, sha256_file, utf8

from rc_detector_v2.data import load_index  # noqa: E402  (common.py puts src on the path)

CU_PER_H = 1.36                                         # T4, measured in phase 2a + 2b
MS_PER_SAMPLE = {320: 12.9, 384: 17.2, 448: 19.8}       # T4 8.0 ms with the disk cache (phase 3) x loader time without it
VAL_SEC, SAFETY = 10.0, 1.3
BASE_SRC = {"v1_train", "v1_valid", "coco", "coco_neg"}


def free_memory(tag: str) -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            print(f"[{tag}] GPU free {torch.cuda.mem_get_info()[0] / 2**30:.1f} GB", flush=True)
    except ImportError:
        pass
    p = Path("/proc/meminfo")
    if p.exists():
        kb = {ln.split(":")[0]: int(ln.split()[1]) for ln in p.read_text().splitlines()}
        print(f"[{tag}] RAM available {kb['MemAvailable'] / 2**20:.1f} / {kb['MemTotal'] / 2**20:.1f} GB", flush=True)


def merge_index(base: Path | None, overhead: Path, runs: Path) -> Path:
    """one data root (index.json with absolute picture paths) from the old package + the overhead package"""
    rows = json.loads((overhead / "index_overhead.json").read_text(encoding="utf-8"))
    out = [{**r, "img": (overhead / r["img"]).as_posix()} for r in rows]
    if base is not None:
        out += [{"img": (base / e.img).as_posix(), "w": e.w, "h": e.h, "group": e.group, "src": e.src} for e in load_index(base) if e.src in BASE_SRC]
    missing = [r["img"] for r in out[:: max(1, len(out) // 200)] if not Path(r["img"]).exists()]
    if missing:
        raise SystemExit(f"목록에는 있는데 없는 사진이 있어요: {missing[:3]}")
    n = {s: sum(r["src"] == s for r in out) for s in sorted({r["src"] for r in out})}
    print(f"학습 자료: {n}", flush=True)
    for need in ("oh_train", "oh_valid"):
        if not n.get(need):
            raise SystemExit(f"{need} 사진이 없어요. make_ft_data.py가 만든 묶음인지 확인하세요.")
    root = runs / "_data"
    root.mkdir(parents=True, exist_ok=True)
    (root / "index.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return root


def pack_id(overhead: Path) -> str:
    """fingerprint of the overhead package: picture list + every label"""
    h = hashlib.sha256((overhead / "index_overhead.json").read_bytes())
    for p in sorted((overhead / "overhead").glob("*/labels/*.txt")):
        h.update(p.name.encode() + p.read_bytes())
    return h.hexdigest()


def resolved(name: str, sets: list[str]) -> dict:
    from rc_detector_v2.train import apply_overrides, load_config
    return apply_overrides(load_config(R / "configs" / f"{name}.json"), sets)


def est_hours(c: dict, done_epochs: int = 0) -> float:
    px = c["input"]["w"] * c["input"]["h"] / (320 * 240)
    ms = MS_PER_SAMPLE.get(c["input"]["w"], MS_PER_SAMPLE[320] * px)
    return (c["data"]["samples_per_epoch"] * ms / 1000 + VAL_SEC * px) * max(c["train"]["epochs"] - done_epochs, 0) * SAFETY / 3600


def epochs_done(run: Path) -> int:
    p = run / "log.jsonl"
    return max((json.loads(ln)["epoch"] for ln in p.read_text(encoding="utf-8").splitlines()), default=0) if p.exists() and (run / "last.pt").exists() else 0


def spent(log: Path, shown: float) -> float:
    """units used since this --cu-left number was read (it is easy to forget to update it)"""
    rows = [json.loads(ln) for ln in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
    return sum(r["cu"] for r in rows if r["cu_left_shown"] == shown)


def train(cmd: list[str], log: Path) -> int:
    env = {**os.environ, "PYTHONPATH": str(R / "src"), "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    with open(log, "a", encoding="utf-8") as f:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", cwd=R, env=env)
        for line in p.stdout:
            print(line, end="", flush=True)
            f.write(line)
        return p.wait()


def export_best(run: Path, stem: str = "best", onnx: str = "model") -> None:
    """best.pt -> model.onnx on the CPU, for a run the budget cut short"""
    import torch

    from rc_detector_v2.config import ModelConfig
    from rc_detector_v2.train import export_onnx
    ck = torch.load(run / f"{stem}.pt", map_location="cpu", weights_only=True)
    w, h = ck["input"]
    info = export_onnx(ModelConfig.from_dict(ck["model_cfg"]), ck["ema"], w, h, run / f"{onnx}.onnx")
    print(f"{run.name}: {stem}.pt epoch {ck['epoch']} -> {onnx}.onnx (점수 차이 최대 {info['max_abs_diff_scores']:.1e})", flush=True)


def summary(run: Path) -> None:
    rows = [json.loads(ln) for ln in (run / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if "val_recall" in r]
    if not rows or not (run / "best.pt").exists():
        return
    import torch
    ep = torch.load(run / "best.pt", map_location="cpu", weights_only=True)["epoch"]
    a, b = rows[0], next(r for r in rows if r["epoch"] == ep)
    print(f"\n[{run.name}] 검증 세션 (최종 판정 아님) · 시작 모델 -> 고른 epoch {ep}")
    for k, name in (("val_recall", "Recall"), ("val_precision", "Precision"), ("val_map50_95", "mAP"), ("guard_map50_95", "예전 검증셋 mAP")):
        if k in a:
            print(f"  {name}: {a[k]:.3f} -> {b[k]:.3f}")
    if ep == 0:
        print("  예전 성능을 지키면서 나아진 epoch이 없어요. model.onnx는 시작 모델과 같으니 쓰지 마세요.")
    top = torch.load(run / "best_any.pt", map_location="cpu", weights_only=True)["epoch"] if (run / "best_any.pt").exists() else ep
    if top != ep:
        c = next(r for r in rows if r["epoch"] == top)
        export_best(run, "best_any", "model_any")
        print(f"  예전 성능 기준을 빼면 epoch {top}이 가장 좋아요: Recall {c['val_recall']:.3f}, Precision {c['val_precision']:.3f}, 예전 검증셋 mAP {c['guard_map50_95']:.3f}. "
              "전시용으로만 쓸지 compare_to_baseline.py로 확인하세요.")


def main() -> int:
    utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", default=["oh_ft_B"], help="oh_ft_B (320x240) | oh_ft_B_384 | oh_ft_B_448")
    ap.add_argument("--base-data", type=Path, default=None, help="rc_v2_data (old training pictures, keeps the model from forgetting)")
    ap.add_argument("--no-base", action="store_true", help="train without the old pictures (not recommended)")
    ap.add_argument("--overhead", type=Path, help="extracted rc_v2_overhead.zip (or <data>/ft_pack)")
    ap.add_argument("--init", type=Path, help="p3_kd_B_s1/best.pt")
    ap.add_argument("--init-sha256", default=BASE_PT_SHA)
    ap.add_argument("--runs", type=Path, help="output folder (one sub-folder per config)")
    ap.add_argument("--set", action="append", default=[], help="config override, e.g. --set train.lr=0.0001")
    ap.add_argument("--fresh", action="store_true", help="throw away unfinished runs with these names and start over")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cu-left", type=float, default=None, help="compute units Colab shows right now")
    ap.add_argument("--cu-reserve", type=float, default=3.0, help="units never touched")
    ap.add_argument("--elapsed-h", type=float, default=0.0, help="hours this runtime has already been on")
    ap.add_argument("--max-hours", type=float, default=11.0, help="session limit")
    ap.add_argument("--plan-only", action="store_true", help="print the budget and stop")
    ap.add_argument("--export-only", type=Path, default=None, metavar="RUN")
    a = ap.parse_args()
    if a.export_only:
        export_best(a.export_only)
        return 0
    t0, gpu = time.time(), a.device != "cpu"
    sets = [*a.set]
    cfgs = {n: resolved(n, sets) for n in a.configs}
    if gpu and a.cu_left is None:
        raise SystemExit("--cu-left에 지금 코랩 화면에 보이는 남은 단위를 넣으세요")
    if not a.runs:
        raise SystemExit("--runs가 필요해요")
    runs = outside_repo(a.runs, "학습 결과 폴더")
    log = runs / "cu_log.jsonl"
    used = spent(log, a.cu_left) if gpu else 0.0
    if used:
        print(f"단위 {a.cu_left}를 적은 뒤 이미 {used:.2f}를 쓴 기록이 있어 빼고 계산해요 (화면 숫자가 바뀌었으면 --cu-left를 고치세요)")
    budget = lambda: (a.cu_left - used - a.cu_reserve) / CU_PER_H - a.elapsed_h - (time.time() - t0) / 3600  # noqa: E731
    for n, c in cfgs.items():
        h = est_hours(c, epochs_done(runs / n))
        print(f"예상 {n}: {h:.2f}시간 · {h * CU_PER_H:.1f} 단위 (여유 30% 포함)" + (f" · 쓸 수 있는 시간 {budget():.2f}시간" if gpu else ""), flush=True)
    if a.plan_only:
        return 0
    if not (a.overhead and a.init) or (a.base_data is None and not a.no_base):
        raise SystemExit("--overhead, --init, --base-data가 필요해요 (예전 사진 없이 하려면 --no-base)")
    if a.init_sha256 and sha256_file(a.init) != a.init_sha256:
        raise SystemExit(f"{a.init.name}은 p3_kd_B_s1의 best.pt가 아니에요 (sha256 다름)")
    overhead = outside_repo(a.overhead, "학습 사진 폴더")
    data = merge_index(a.base_data.resolve() if a.base_data else None, overhead, runs)
    if a.no_base:
        sets.append("data.guard_split=")
    fails, pid = [], pack_id(overhead)
    for n, c in cfgs.items():
        out = runs / n
        mark = out / "overhead_pack.txt"
        if mark.exists() and mark.read_text(encoding="utf-8").strip() != pid:
            print(f"[{n}] 시작하지 않아요: 이 폴더에는 다른 학습 사진으로 만든 결과가 있어요. {out} 폴더의 이름을 바꾼 뒤(예: {n}_1) 다시 실행하세요")
            fails.append(f"{n}: other pictures")
            continue
        if (out / "done.json").exists():
            print(f"[{n}] 이미 끝난 학습이라 건너뛰어요")
            continue
        left = min(budget(), a.max_hours - a.elapsed_h - (time.time() - t0) / 3600) if gpu else 0.0
        need = est_hours(c, 0 if a.fresh else epochs_done(out))
        if gpu and left < need:
            print(f"[{n}] 시작하지 않아요: {need:.2f}시간이 필요한데 {left:.2f}시간만 쓸 수 있어요")
            fails.append(f"{n}: budget")
            continue
        out.mkdir(parents=True, exist_ok=True)
        mark.write_text(pid + "\n", encoding="utf-8")
        free_memory(f"{n} 전")
        t1 = time.time()
        cmd = [sys.executable, "-m", "rc_detector_v2.train", "--config", f"configs/{n}.json", "--data", str(data), "--out", str(out),
               "--device", a.device, "--max-hours", f"{left:.3f}", "--set", f"train.init={a.init.resolve().as_posix()}",
               "--set", f"train.init_sha256={a.init_sha256}"]
        for s in sets:
            cmd += ["--set", s]
        rc = train(cmd + (["--fresh"] if a.fresh else []), out / "train.log")
        if gpu:
            h = (time.time() - t1) / 3600
            with open(log, "a", encoding="utf-8") as f:
                f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M"), "run": n, "hours": round(h, 3), "cu": round(h * CU_PER_H, 3),
                                    "cu_left_shown": a.cu_left}) + "\n")
        if rc:
            fails.append(f"{n}: exit {rc}")
        if not (out / "done.json").exists() and (out / "best.pt").exists():      # paused or crashed: keep what was paid for
            print(f"[{n}] 끝까지 돌지 못했어요. 지금까지 가장 좋은 epoch을 내보내요 (같은 설정으로 다시 실행하면 이어져요)")
            export_best(out)
        if (out / "log.jsonl").exists():
            summary(out)
        free_memory(f"{n} 후")
    print("\n다음: runs의 model.onnx를 PC로 받아 score_overhead.py(남겨 둔 세션)와 compare_to_baseline.py로 판정하세요." if not fails else f"\n문제: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
