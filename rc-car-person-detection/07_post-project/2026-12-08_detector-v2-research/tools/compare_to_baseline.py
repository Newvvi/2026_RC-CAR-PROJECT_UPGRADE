"""One command: new candidate vs the current model p3_kd_B_s1 -> contract, hard floors, seed-mean deltas, verdict.   (CPU, 0 units)

  python -s tools/compare_to_baseline.py runs/oh_ft_B/model.onnx                                # one candidate, one seed
  python -s tools/compare_to_baseline.py C=p3_kd_C/model.onnx,p3_kd_C_s1/model.onnx --base-seeds p3_kd_B/model.onnx
  python -s tools/compare_to_baseline.py runs/oh_ft_B/model.onnx --overhead ~/rc_overhead_data   # + exhibition score (P, R >= 0.95)

Inference, matching and bootstrap are tools/eval_runs.py, seed means are tools/seed_mean.py (both run as they are).
  1 contract  input `images` float32 [1,3,H,W], outputs `boxes` [1,N,4] / `scores` [1,N], N = grid cells of strides 8/16/32
              or 4/8/16/32 (P2 models such as p3_kd_C), finite, scores 0-1, boxes in input pixels, same output twice.
              Another H, W or N than the baseline is allowed but reported (the car config needs them).
  2 floors    E3 close-up recall >= 0.80 and E3 indoor recall >= 0.52, seed mean (single seeds are listed too)
  3 change    candidate - baseline on every set, paired group bootstrap 95 % CI: worse / better only if the CI excludes 0
Verdict: FAIL = contract or floor (or overhead target) missed | WORSE = floors kept, but a key metric is significantly worse |
OK = neither.  Exit code 0 only for OK; 1 FAIL / WORSE; 2 could not judge (E3 pictures missing, bad file).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import eval_v2 as ev  # noqa: E402

BASE = ROOT.parent / "2026-12-06_pi4-model-zoo" / "models" / "rc_v2_B_320x240_fp32.onnx"
BASE_NAME = "p3_kd_B_s1"
FLOORS = {"recall_slice_closeup": (0.80, "E3 근접 Recall"), "recall_img_indoor": (0.52, "E3 실내 Recall")}
KEYS = {"map50_95": "mAP", "ap75": "AP75", "best_f1": "best-F1", "recall@p0.75": "Recall@P0.75", "recall_small_16_32": "small R",
        "recall_slice_closeup": "근접 R", "recall_slice_upper_trunc": "상반신·잘림 R", "recall_img_indoor": "실내 R", "foot_err_median": "발끝 오차"}


def contract(path: Path) -> tuple[list[str], dict]:
    """-> (violations, facts)"""
    import onnxruntime as ort
    try:
        se = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    except Exception as e:  # noqa: BLE001 - any load error is a contract failure, not a crash
        return [f"ONNX Runtime이 열지 못해요: {str(e)[:120]}"], {}
    bad, ins, outs = [], se.get_inputs(), {o.name: o for o in se.get_outputs()}
    if [i.name for i in ins] != ["images"] or ins[0].type != "tensor(float)":
        bad.append(f"입력이 images(float32)가 아니에요: {[(i.name, i.type) for i in ins]}")
    shape = ins[0].shape
    if len(shape) != 4 or shape[:2] != [1, 3] or not all(isinstance(v, int) for v in shape):
        return bad + [f"입력 모양이 고정된 [1,3,H,W]가 아니에요: {shape}"], {}
    if set(outs) != {"boxes", "scores"}:
        return bad + [f"출력이 boxes, scores가 아니에요: {sorted(outs)}"], {}
    H, W = shape[2:]
    cells = lambda ss: sum(-(-H // s) * -(-W // s) for s in ss)  # noqa: E731
    want = {cells((8, 16, 32)), cells((4, 8, 16, 32))}
    x = np.random.default_rng(0).random((1, 3, H, W), np.float32)
    b, s = se.run(["boxes", "scores"], {ins[0].name: x})
    b2, s2 = se.run(["boxes", "scores"], {ins[0].name: x})
    if b.ndim != 3 or b.shape[0] != 1 or b.shape[2] != 4 or s.shape != b.shape[:2] or b.shape[1] not in want:
        bad.append(f"출력 모양이 boxes [1,N,4], scores [1,N] (N = {sorted(want)} 중 하나)이 아니에요: {b.shape}, {s.shape}")
    if b.dtype != np.float32 or s.dtype != np.float32:
        bad.append(f"출력이 float32가 아니에요: {b.dtype}, {s.dtype}")
    if not (np.isfinite(b).all() and np.isfinite(s).all()):
        bad.append("출력에 NaN이나 무한대가 있어요")
    elif s.min() < 0 or s.max() > 1:
        bad.append(f"점수가 0~1 밖이에요: {s.min():.3f}~{s.max():.3f}")
    elif b.shape[-1:] == (4,) and (np.median(b[..., 2] - b[..., 0]) <= 0 or np.abs(b).max() < 2):
        bad.append("상자가 입력 픽셀 기준 x1 y1 x2 y2가 아닌 것 같아요")
    if not (np.array_equal(b, b2) and np.array_equal(s, s2)):
        bad.append("같은 입력에 다른 출력이 나와요")
    return bad, {"input": f"{W}x{H}", "n": int(b.shape[1]), "mb": round(path.stat().st_size / 1e6, 1)}


def parse_cands(specs: list[str]) -> dict[str, list[Path]]:
    out: dict[str, list[Path]] = {}
    for s in specs:
        name, eq, files = s.partition("=")
        paths = [Path(p).expanduser() for p in (files if eq else s).split(",") if p]
        if not eq:
            name = paths[0].parent.name if paths[0].name == "model.onnx" else paths[0].stem
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            raise SystemExit(f"없는 파일이에요: {missing}")
        if name in out or name in (BASE_NAME, "S1_HN2", "base") or not name or set(name) & set(",:=/\\ "):
            raise SystemExit(f"후보 이름 {name!r}을 쓸 수 없어요. NAME=파일 로 다른 이름을 주세요.")
        out[name] = paths
    return out


def run(cmd: list[str]) -> None:
    p = subprocess.run([sys.executable, "-s", *cmd], cwd=ROOT)
    if p.returncode:
        raise SystemExit(f"{cmd[0]} 실패 (exit {p.returncode})")


def main() -> int:
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("candidates", nargs="+", help="model.onnx or NAME=seed0.onnx,seed1.onnx")
    ap.add_argument("--base-seeds", type=Path, nargs="*", default=[], help=f"more seeds of the baseline (p3_kd_B); {BASE_NAME} is always in")
    ap.add_argument("--set", nargs="+", default=["coco", "e1"], help="coco = E3 (needed for the floors); a set without pictures on this PC is skipped")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--overhead", type=Path, default=None, help="overhead data folder: also run tools/overhead_ft/score_overhead.py")
    ap.add_argument("--out", type=Path, default=None, help="folder for the report and the raw rows (default: a temporary folder, printed)")
    a = ap.parse_args()
    if any("test" in s or s == "e2final" for s in a.set):
        raise SystemExit("test, e2final은 한 번만 쓰기로 한 셋이라 비교 도구에서는 쓰지 않아요")
    t0 = time.time()
    cands = parse_cands(a.candidates)
    base_files = [BASE, *a.base_seeds]
    out = a.out or Path(tempfile.mkdtemp(prefix="rc_compare_"))
    out.mkdir(parents=True, exist_ok=True)
    out = out.resolve()
    if a.overhead:                                       # error pictures of people go below --out
        sys.path.insert(0, str(ROOT / "tools" / "overhead_ft"))
        from common import outside_repo
        outside_repo(out, "--out 폴더")

    # 1. contract
    facts, broken = {}, {}
    L = [f"# {BASE_NAME} 대비 비교", "", "**1. ONNX 입출력 계약**", "", "| 모델 | 입력 | 상자 수 | 크기 | 결과 |", "|---|---|---:|---:|---|"]
    for name, files in [("기준", base_files), *cands.items()]:
        for f in files:
            bad, facts[f] = contract(f)
            if bad:
                broken.setdefault(name, []).extend(bad)
            x = facts[f] or {"input": "?", "n": "?", "mb": "?"}
            L.append(f"| {name}: {f.parent.name if f.name == 'model.onnx' else f.name} | {x['input']} | {x['n']} | {x['mb']} MB | {'충족' if not bad else '위반: ' + ' / '.join(bad)} |")
    if "기준" in broken:
        raise SystemExit(f"기준 모델이 계약을 어겨요: {broken['기준']}")
    good = {n: f for n, f in cands.items() if n not in broken}
    for n, fs in good.items():
        if any((facts[f]["input"], facts[f]["n"]) != (facts[BASE]["input"], facts[BASE]["n"]) for f in fs):
            L += ["", f"{n}: 입력 크기나 상자 수가 기준({facts[BASE]['input']}, {facts[BASE]['n']}개)과 달라요. RC카에 쓰려면 config의 입력 크기와 상자 수도 바꿔야 해요 (클린룸은 모델에서 읽어요)."]

    # 2. evaluation with the existing tools
    results: dict[str, tuple[dict, dict]] = {}
    if good:
        with tempfile.TemporaryDirectory() as td:
            members = {"base": [], **{n: [] for n in good}}
            for g, files in [("base", base_files), *good.items()]:
                for k, f in enumerate(files):
                    r = BASE_NAME if f is BASE else f"{g}__s{k}"
                    (Path(td) / r).mkdir()
                    shutil.copyfile(f, Path(td) / r / "model.onnx")
                    members[g].append(r)
            for s in a.set:
                ns = argparse.Namespace(set=s, groups=None, coco_root=ev.DATA_ROOT / "coco_val_person", allow_test=False, limit=0)
                try:
                    ev.build_items(ns)
                except (SystemExit, FileNotFoundError) as e:
                    print(f"[{s}] 건너뜀: {e}", flush=True)
                    continue
                pre = out / s.replace(":", "_").replace("/", "_").replace("\\", "_")
                run(["tools/eval_runs.py", td, "--set", s, "--out", str(pre), "--runs", ",".join(r for m in members.values() for r in m),
                     "--boot", str(a.boot), "--threads", str(a.threads), "--save-reps"])
                run(["tools/seed_mean.py", str(pre), *(x for g, m in members.items() for x in ("--group", f"{g}={','.join(m)}")),
                     "--pairs", ",".join(f"base:{n}" for n in good)])
                rd = lambda suf: [json.loads(ln) for ln in Path(f"{pre}{suf}.jsonl").read_text(encoding="utf-8").splitlines()]  # noqa: E731
                results[s] = ({r["group"]: r for r in rd("_seedmean")}, {r["model"]: r for r in rd("_seedmean_delta")})
                singles = {r["run"]: r for r in rd("")}
                results[s][0]["_singles"] = {g: [singles[r] for r in m] for g, m in members.items()}

    # 3. overhead target
    over: dict[str, list[dict]] = {}
    if a.overhead and good:
        for n, files in [(BASE_NAME, [BASE]), *good.items()]:
            for k, f in enumerate(files):
                d = out / "overhead" / f"{n}__s{k}"
                for old in d.glob("*/report.json"):              # --out used before: never read an old score as this one
                    old.unlink()
                p = subprocess.run([sys.executable, "-s", str(ROOT / "tools/overhead_ft/score_overhead.py"), "--data", str(a.overhead), "--model", str(f), "--same-frames",
                                    "--out", str(d)],
                                   capture_output=True, text=True, encoding="utf-8")
                rep = next(d.glob("*/report.json"), None)
                over.setdefault(n, []).append(json.loads(rep.read_text(encoding="utf-8")) if rep else {"verdict": "NO_JUDGEMENT", "error": (p.stderr or p.stdout)[-200:]})

    # 4. report + verdict
    verdict, why = {}, {n: [] for n in cands}
    if results:
        L += ["", "**2. 필수 하한선** (시드 평균, 각 모델의 best-F1 운영점)", "", "| 모델 | 항목 | 값 [95% CI] | 시드별 | 하한선 | 결과 |", "|---|---|---|---|---:|---|"]
    for n in ("base", *good):
        rows = results.get("coco", ({}, {}))[0]
        for key, (lo, name) in FLOORS.items():
            if n not in rows or key not in rows[n]:
                continue
            r, one = rows[n], [x.get(key, float("nan")) for x in rows["_singles"][n]]
            ok = r[key] >= lo
            note = "충족" if ok else "**미달**"
            if ok and r[f"{key}_ci"][0] < lo:
                note += " (CI 아래쪽은 하한선 밑)"
            L.append(f"| {BASE_NAME if n == 'base' and len(one) == 1 else '기준' if n == 'base' else n} | {name} | {r[key]:.3f} [{r[f'{key}_ci'][0]:.3f}, {r[f'{key}_ci'][1]:.3f}] | {', '.join(f'{v:.3f}' for v in one)} | {lo:.2f} | {note} |")
            if not ok and n != "base":
                why[n].append(f"{name} {r[key]:.3f} < {lo:.2f}")
    worse = {n: [] for n in good}
    for s, (rows, deltas) in results.items():
        meta = rows["base"]
        L += ["", f"**3. {s}: 후보 − 기준** (사진 {meta['n_img']}장, 묶음 {meta['n_groups']}개, 짝지은 bootstrap {meta['boot']}회)", "",
              "| 모델 (시드 수) | 항목 | 기준 | 후보 | 차이 [95% CI] | 판정 |", "|---|---|---:|---:|---|---|"]
        for n in good:
            d = deltas[n]
            for key, name in KEYS.items():
                if f"d_{key}" not in d or np.isnan(d[f"d_{key}"]):
                    continue
                lo, hi = d[f"d_{key}_ci"]
                sign = -1 if key.startswith("foot_err") else 1
                tag = "나빠짐" if max(sign * lo, sign * hi) < 0 else "좋아짐" if min(sign * lo, sign * hi) > 0 else "차이 없음"
                if tag == "나빠짐":
                    worse[n].append(f"{s} {name} {d[f'd_{key}']:+.3f}")
                L.append(f"| {n} ({len(good[n])}) | {name} | {rows['base'][key]:.3f} | {rows[n][key]:.3f} | {d[f'd_{key}']:+.3f} [{lo:+.3f}, {hi:+.3f}] | {tag} |")
    if over:
        L += ["", "**4. 전시용 시야** (Recall, Precision 둘 다 0.95 이상)", "", "| 모델 | Recall | Precision | 결과 |", "|---|---:|---:|---|"]
        for n, rs in over.items():
            for k, r in enumerate(rs, 1):
                L.append(f"| {n}{f' (시드 {k})' if len(rs) > 1 else ''} | {r.get('recall', float('nan')):.3f} | {r.get('precision', float('nan')):.3f} | {r['verdict']}{' ' + r['error'] if 'error' in r else ''} |")
                if r["verdict"] == "FAIL" and n != BASE_NAME:
                    why[n].append(f"전시용 시야 Recall {r['recall']:.3f}, Precision {r['precision']:.3f}")
    L += ["", "## 판정", ""]
    for n in cands:
        if n in broken:
            verdict[n], why[n] = "FAIL", ["ONNX 계약 위반"]
        elif why[n]:
            verdict[n] = "FAIL"
        elif "coco" not in results or any(k not in results["coco"][0][n] for k in FLOORS) or any(r["verdict"] == "NO_JUDGEMENT" for r in over.get(n, [])):
            verdict[n], why[n] = "NO_JUDGEMENT", ["하한선을 잴 E3 사진이 없거나 전시용 시야를 판정할 수 없어요"]
        else:
            verdict[n], why[n] = ("WORSE", worse[n]) if worse[n] else ("OK", ["계약·하한선 충족, 유의하게 나빠진 항목 없음"])
        ko = {"FAIL": "불합격", "WORSE": "하한선은 충족, 나빠진 항목 있음", "OK": "합격", "NO_JUDGEMENT": "판정 불가"}[verdict[n]]
        L.append(f"- **{n}: {ko}** ({'; '.join(why[n])})" + (" · 시드가 1개라 시드 차이는 반영되지 않았어요" if n in good and len(good[n]) == 1 else ""))
    text = "\n".join(L) + "\n"
    (out / "compare.md").write_text(text, encoding="utf-8")
    (out / "compare.json").write_text(json.dumps({"verdict": verdict, "why": why, "floors": {k: v[0] for k, v in FLOORS.items()}, "sets": list(results)}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n{text}\n({time.time() - t0:.0f}초, {out})")
    v = set(verdict.values())
    return 1 if v & {"FAIL", "WORSE"} else 2 if "NO_JUDGEMENT" in v else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit as e:
        if isinstance(e.code, str):                                      # a message: could not judge
            print(e.code, file=sys.stderr)
            sys.exit(2)
        raise
