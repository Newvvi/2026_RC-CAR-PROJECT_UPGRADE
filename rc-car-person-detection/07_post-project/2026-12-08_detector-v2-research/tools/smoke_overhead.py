"""End-to-end CPU smoke test of the overhead fine-tuning tools with drawn pictures (no photos of people, no Colab units, 3-6 min).

  python -s tools/smoke_overhead.py                                        # start weights: a throw-away mini model
  python -s tools/smoke_overhead.py --best C:/.../rc_v2_p3_kd_B_s1_best.pt  # start weights: the real file (sha256 checked)

It proves that every step runs and that every stop works; it says nothing about accuracy.  Everything is written to a
temporary folder that is removed at the end (--keep to look at it).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import types
import zipfile
from pathlib import Path

import cv2
import numpy as np

CODE = Path(__file__).resolve().parents[1]
T = "tools/overhead_ft/"
FAILS: list[str] = []


def check(name: str, ok: bool, out: str = "") -> None:
    print(f"[{'ok' if ok else 'FAIL'}] {name}", flush=True)
    if not ok:
        FAILS.append(name)
        print("\n".join(out.splitlines()[-25:]))


def run(name: str, args: list, want: int = 0, expect: str = "", cwd: Path = CODE) -> str:
    t = time.time()
    env = {**os.environ, "PYTHONPATH": str(cwd / "src"), "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
    p = subprocess.run([sys.executable, "-s", *map(str, args)], cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = p.stdout + p.stderr
    check(f"{name} ({time.time() - t:.0f} s)", p.returncode == want and expect in out, f"exit {p.returncode}, want {want}\n{out}")
    return out


def scene(rng: np.random.Generator, w: int, h: int, people: int) -> tuple[np.ndarray, list[list[float]]]:
    """noise background + standing figures (head + body); -> picture, YOLO boxes"""
    im = cv2.resize(rng.integers(60, 200, (h // 40, w // 40, 3), np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
    boxes = []
    for k in range(people):
        bh = int(rng.uniform(0.35, 0.7) * h); bw = int(bh * 0.4)
        x, y = int((k + 0.5) * w / max(people, 1) - bw / 2), int(rng.uniform(0, h - bh))
        c = tuple(int(v) for v in rng.integers(0, 256, 3))
        cv2.rectangle(im, (x, y + bh // 5), (x + bw, y + bh), c, -1)
        cv2.circle(im, (x + bw // 2, y + bh // 10), bh // 10, (150, 180, 220), -1)
        boxes.append([(x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h])
    return im, boxes


def yolo(boxes: list[list[float]]) -> str:
    return "".join("0 " + " ".join(f"{v:.6f}" for v in b) + "\n" for b in boxes)


def make_inputs(work: Path) -> dict[str, list]:
    """4 clips (camera-sized, 1 frame per second) and a mini rc_v2_data package"""
    rng, truth = np.random.default_rng(0), {}
    (work / "clips").mkdir(parents=True)
    for c in range(4):
        vw = cv2.VideoWriter(str(work / "clips" / f"cam{c}.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 2, (1280, 960))
        for f in range(8):
            im, b = scene(rng, 1280, 960, int(rng.integers(0, 4)) if f else 2)
            truth[f"cam{c}__{f:06d}"] = b
            for _ in range(2):
                vw.write(im)
        vw.release()
    root, index = work / "data" / "rc_v2_data", []
    for src, d, n in (("v1_train", "v1_grouped/train", 12), ("v1_valid", "v1_grouped/valid", 6), ("coco", "coco_person/train", 8), ("coco_neg", "coco_person/train", 4)):
        for i in range(n):
            im, b = scene(rng, 640, 480, 0 if src == "coco_neg" else 2)
            p = root / d / "images" / f"{src}_{i}.jpg"
            p.parent.mkdir(parents=True, exist_ok=True); (root / d / "labels").mkdir(exist_ok=True)
            cv2.imencode(".jpg", im)[1].tofile(str(p))
            (root / d / "labels" / f"{src}_{i}.txt").write_text(yolo(b))
            index.append({"img": f"{d}/images/{p.name}", "w": 640, "h": 480, "n": len(b), "group": p.stem, "src": src})
    (root / "index.json").write_text(json.dumps(index))
    return truth


def run_notebook(work: Path, best: Path, sha: str, official: str) -> None:
    """execute the cells of train_overhead_colab.ipynb with a fake Drive and a fake google.colab module"""
    sys.path.insert(0, str(CODE / "tools"))
    from pack_code import INCLUDE
    drive = work / "drive"
    (drive / "init").mkdir(parents=True)
    with zipfile.ZipFile(drive / "rc_v2_code.zip", "w") as z:
        for inc in INCLUDE:
            for f in sorted((CODE / inc).rglob("*")) if (CODE / inc).is_dir() else [CODE / inc]:
                if f.is_file() and "__pycache__" not in f.parts:
                    txt = f.read_bytes()
                    z.writestr(f.relative_to(CODE).as_posix(), txt.replace(official.encode(), sha.encode()) if sha != official else txt)
    with zipfile.ZipFile(drive / "rc_v2_data.zip", "w") as z:
        for f in (work / "data" / "rc_v2_data").rglob("*"):
            if f.is_file():
                z.write(f, f.relative_to(work / "data").as_posix())
    shutil.copy(work / "oh" / "ft_pack" / "rc_v2_overhead.zip", drive)
    shutil.copy(best, drive / "init" / "rc_v2_p3_kd_B_s1_best.pt")
    freed = []
    colab = types.ModuleType("google.colab")
    colab.drive = types.SimpleNamespace(mount=lambda p: None)
    colab.runtime = types.SimpleNamespace(unassign=lambda: freed.append(True))
    sys.modules.update({"google": types.ModuleType("google"), "google.colab": colab})
    real_run = subprocess.run
    subprocess.run = lambda cmd, **k: None if "pip" in cmd else real_run(cmd, **k)      # no installs from a smoke test
    ns: dict = {}
    cells = [c for c in json.loads((CODE / "train_overhead_colab.ipynb").read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    try:
        for i, c in enumerate(cells):
            exec(compile("".join(c["source"]), f"cell{i}", "exec"), ns)                 # noqa: S102 - our own notebook
            if i == 0:
                ns.update(DRIVE_DIR=drive.as_posix(), WORK=(work / "content").as_posix(), DEVICE="cpu", CONFIGS=["smoke_oh_ft"])
    finally:
        subprocess.run = real_run
    st = ns["STATE"]
    check("9 Colab notebook cells: run -> model.onnx on Drive, runtime returned",
          st["ok"] and not st["errors"] and bool(freed) and (drive / "runs_oh/smoke_oh_ft/model.onnx").exists(), str(st))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--best", type=Path, default=None)
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, str(CODE / T))
    from common import BASE_PT_SHA as official, sha256_file
    if a.best and (not a.best.exists() or sha256_file(a.best) != official):
        print(f"{a.best}: p3_kd_B_s1의 best.pt가 아니에요 (파일이 없거나 sha256 다름). 진짜 파일이 없으면 --best 없이 실행하세요")
        return 2
    work = Path(tempfile.mkdtemp(prefix="rc_oh_smoke_")).resolve()
    data, runs = work / "oh", work / "runs"
    try:
        truth = make_inputs(work)
        clips = sorted((work / "clips").glob("*.avi"))
        run("1a people data inside the repository is refused", [T + "extract_frames.py", clips[0], "--data", CODE / "overhead_data"], 1, "저장소 안")
        if subprocess.run(["git", "rev-parse"], cwd=CODE, capture_output=True).returncode == 0:
            out = run("1b .gitignore blocks videos, frames, labels, weights", [T + "guard.py"], want=0 if not FAILS else 1, expect="통과")
            print("   " + out.splitlines()[0])
        run("2 clips -> frames", [T + "extract_frames.py", *clips, "--data", data, "--persons", "2"], expect="세션 4개")
        run("3a no labels: count score only, no verdict", [T + "score_overhead.py", "--data", data], 2, "판정 불가 (임시 점수)")
        (data / "labels").mkdir()
        for s, b in truth.items():
            (data / "labels" / f"{s}.txt").write_text(yolo(b))
        run("3b labels: verdict below target", [T + "score_overhead.py", "--data", data], 1, "**미달**")
        run("3c verdict PASS when the target is met", [T + "score_overhead.py", "--data", data, "--min-recall", "0", "--min-precision", "0"], 0, "**통과**")
        one = data / "labels" / "cam1__000003.txt"
        keep = one.read_text()
        one.unlink()
        zero = [T + "score_overhead.py", "--data", data, "--min-recall", "0", "--min-precision", "0"]
        run("3d one unconfirmed frame: no verdict even above the target", zero, 2, "판정 보류")
        run("3e --sessions: fully confirmed sessions can be judged", [*zero, "--sessions", "cam0", "cam2"], 0, "**통과**")
        one.write_text(keep)
        run("4 training package (holdout stays here)", [T + "make_ft_data.py", "--data", data, "--holdout", "cam3", "--valid", "cam2"])
        names = zipfile.ZipFile(data / "ft_pack" / "rc_v2_overhead.zip").namelist()
        check("4b holdout clip is not in the zip", any("cam0" in n for n in names) and not any("cam3" in n for n in names))
        run("4c a session that was trained on cannot become holdout", [T + "make_ft_data.py", "--data", data, "--holdout", "cam0"], 1, "최종 채점에 쓸 수 없어요")
        run("4d made again without options: the holdout stays", [T + "make_ft_data.py", "--data", data, "--valid", "cam2"])
        info = json.loads((data / "ft_pack" / "pack_info.json").read_text(encoding="utf-8"))
        check("4e holdout is still cam3", info["sessions"]["holdout"] == ["cam3"], str(info))
        tr = ["-m", "rc_detector_v2.train", "--data", work / "data" / "rc_v2_data", "--device", "cpu"]
        best = a.best
        if best is None:
            run("5 mini start model (old training path, unchanged)", tr + ["--config", "configs/p2b_B.json", "--out", work / "mini", "--set", "train.epochs=1",
                "--set", "train.batch=4", "--set", "data.workers=0"], expect="DONE")
            best = work / "mini" / "best.pt"
        sha = sha256_file(best)
        ft = [T + "run_ft.py", "--device", "cpu", "--base-data", work / "data" / "rc_v2_data", "--overhead", data / "ft_pack", "--init", best, "--runs", runs]
        if a.best is None:
            run("6a wrong start weights are refused", ft + ["--configs", "smoke_oh_ft"], 1, "sha256 다름")
            ft += ["--init-sha256", sha]
        for w, h in ((320, 240), (384, 288), (448, 336)):
            run(f"6b 1 epoch / 1 batch at {w}x{h} -> model.onnx", ft + ["--configs", "smoke_oh_ft", "--runs", runs / str(w), "--set", f"input.w={w}", "--set", f"input.h={h}"], expect="DONE")
        lab = next((data / "ft_pack" / "overhead" / "train" / "labels").glob("*.txt"))
        keep = lab.read_text()
        lab.write_text(keep + "0 0.5 0.5 0.1 0.1\n")
        run("6c a finished run of other pictures is not reused", ft + ["--configs", "smoke_oh_ft", "--runs", runs / "448", "--set", "input.w=448", "--set", "input.h=336"], 1, "다른 학습 사진")
        lab.write_text(keep)
        # resume: an old last.pt (cache on, 2 workers) must not bring its settings back; other learning settings must stop
        import torch
        two = ft + ["--configs", "smoke_oh_ft", "--runs", runs / "resume", "--set", "train.epochs=2"]
        run("7a two epochs", two, expect="DONE")
        rd = runs / "resume" / "smoke_oh_ft"
        ck = torch.load(rd / "last.pt", weights_only=False)
        ck["epoch"] = 0; ck["cfg"]["data"].update(workers=2, cache="jpeg"); ck["cfg"]["yolo"]["cache"] = "ram"
        torch.save(ck, rd / "last.pt"); (rd / "done.json").unlink()
        run("7b resume with another learning rate stops", two + ["--set", "train.lr=0.01"], 1, "other training settings")
        out = run("7c resume ignores the old cache / workers", two, expect="data.workers = 0 (current config; last.pt had 2, ignored)")
        check("7d resumed at epoch 2 with cache off", "continuing with epoch 2/2" in out and "data.cache=False" in out, out)
        run("8 a run that does not fit the units is not started", [*ft, "--device", "cuda", "--cu-left", "3.5", "--configs", "oh_ft_B"], 1, "시작하지 않아요")
        run_notebook(work, best, sha, official)
        cand = runs / "448" / "smoke_oh_ft" / "model.onnx"
        run("10 compare_to_baseline: contract + verdict without E3 pictures", ["tools/compare_to_baseline.py", f"new={cand}", "--set", "dir:none", "--out", work / "cmp"], 2, "판정 불가")
        run("11 diagnose_errors on a picture folder", ["tools/diagnose_errors.py", "--set", f"dir:{work / 'data/rc_v2_data/v1_grouped/valid/images'}", "--zoom-n", "5", "--out", work / "diag"], expect="wrote")
    finally:
        if a.keep:
            print(f"kept {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)
    print(f"\nSMOKE {'PASS' if not FAILS else 'FAIL'}: {len(FAILS)} failed {FAILS or ''}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
