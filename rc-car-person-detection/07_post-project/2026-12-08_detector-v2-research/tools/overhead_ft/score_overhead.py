"""Score detectors on the overhead frames and judge: PASS only if recall >= 0.95 AND precision >= 0.95.

  python -s tools/overhead_ft/score_overhead.py                              # current model p3_kd_B_s1 (zoo ONNX)
  python -s tools/overhead_ft/score_overhead.py --model a.onnx b.onnx        # e.g. p3_kd_C/model.onnx (384x288), a fine-tuned one

Official score: confirmed labels (<data>/labels), IoU 0.5, threshold 0.25, with the cleanroom Pi's preprocessing.
Every frame of the scored sessions must be confirmed: while some are not, the numbers are shown but there is no verdict
(--sessions A B scores only those sessions).
Without labels but with --persons at extraction: a count score (how many people, not where) - provisional, never PASS.
A model other than p3_kd_B_s1 is scored only on sessions that were never in a training package (ft_history.json).
Writes <data>/reports/<name>/{report.md, report.json, errors/*.jpg}.  Exit code: 0 pass, 1 below target, 2 cannot judge / error.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from common import BASE_ONNX, BASE_ONNX_SHA, PRE_SIZE, THR, Deployed, data_root, load_frames, load_history, outside_repo, read_yolo, sha256_file, used_sessions, utf8, write_jpg

from rc_detector_v2.evaluation import GroupEval, ImageRecord, slices_for, to_ref  # noqa: E402  (common.py puts src on the path)
from rc_detector_v2.preprocess import read_bgr  # noqa: E402

SIZES = {"작음 (<32px)": (0, 32), "중간 (32~96px)": (32, 96), "큼 (96px 이상)": (96, 1e9)}


def pr(tp: float, fp: float, fn: float) -> tuple[float, float]:
    return tp / max(tp + fp, 1e-9), tp / max(tp + fn, 1e-9)


def counts(ge: GroupEval, thr: float, imgs: np.ndarray) -> tuple[int, int, int]:
    """(tp, fp, fn) at IoU 0.5 over images with imgs[i] True"""
    on = (ge.score >= np.float32(thr)) & imgs[ge.det_img]
    tp = int((on & ge.tp[:, 0]).sum())
    return tp, int(on.sum()) - tp, int(imgs[ge.gt_img].sum()) - tp


def boot_ci(ge: GroupEval, thr: float, n: int = 1000) -> list[list[float]]:
    """95% CI of (precision, recall), resampling groups (clips, or 10 s blocks when there are few clips)"""
    ng = len(ge.groups)
    on = ge.score >= np.float32(thr)
    tp = np.bincount(ge.img_group[ge.det_img[on & ge.tp[:, 0]]], minlength=ng)
    det = np.bincount(ge.img_group[ge.det_img[on]], minlength=ng)
    gt = np.bincount(ge.img_group[ge.gt_img], minlength=ng)
    w = np.random.default_rng(0).multinomial(ng, np.full(ng, 1 / ng), size=n)
    p, r = (w @ tp) / np.maximum(w @ det, 1), (w @ tp) / np.maximum(w @ gt, 1)
    return [np.percentile(x, [2.5, 97.5]).round(4).tolist() for x in (p, r)]


def draw(bgr: np.ndarray, gt: np.ndarray, det: np.ndarray, sc: np.ndarray, miss: np.ndarray, fp: np.ndarray, out: Path) -> None:
    s = min(1.0, 960 / max(bgr.shape[:2]))
    v = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else bgr.copy()
    for b, m in zip(gt * s, miss):
        cv2.rectangle(v, tuple(map(int, b[:2])), tuple(map(int, b[2:])), (0, 165, 255) if m else (90, 200, 90), 3 if m else 1)
    for b, c, f in zip(det * s, sc, fp):
        cv2.rectangle(v, tuple(map(int, b[:2])), tuple(map(int, b[2:])), (60, 60, 255) if f else (230, 200, 60), 2)
        cv2.putText(v, f"{c:.2f}", (int(b[0]), max(12, int(b[1]) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 60, 255) if f else (230, 200, 60), 1, cv2.LINE_AA)
    write_jpg(out, v, 85)


def score_boxes(det: Deployed, root: Path, stems: list[str], meta: dict, a: argparse.Namespace, out: Path) -> dict:
    ses = [meta[s]["session"] for s in stems]
    group = ses if len(set(ses)) >= 5 else [f"{x}:{int(meta[s]['t'] // 10)}" for s, x in zip(stems, ses)]
    recs, raw = [], []
    for s, g in zip(stems, group):
        im = read_bgr(str(root / "images" / f"{s}.jpg"))
        h, w = im.shape[:2]
        gt = read_yolo(root / "labels" / f"{s}.txt", w, h)
        b, c = det.detect(im)
        recs.append(ImageRecord(group=g, gt=to_ref(gt, w, h), det=to_ref(b, w, h), scores=c, gt_slices=slices_for(gt, w, h)))
        raw.append((gt, b, c))
    ge = GroupEval(recs)
    every = np.ones(len(stems), bool)
    tp, fp, fn = counts(ge, a.thr, every)
    p, r = pr(tp, fp, fn)
    m = ge.metrics(op_thr=a.thr)
    res = {"n_img": len(stems), "n_sessions": len(set(ses)), "n_gt": tp + fn, "tp": tp, "fp": fp, "fn": fn, "precision": round(p, 4),
           "recall": round(r, 4), "ap50": round(m["ap50"], 4), "foot_err_median": round(m.get("foot_err_median", float("nan")), 4)}
    res["precision_ci"], res["recall_ci"] = boot_ci(ge, a.thr)
    # breakdowns
    parts = []
    for key, name in (("session", "세션"), ("place", "장소"), ("height_m", "높이(m)")):
        vals = [meta[s].get(key) for s in stems]
        if len({v for v in vals if v not in (None, "")}) > (key != "session"):
            for v in sorted({str(v) for v in vals}):
                t = counts(ge, a.thr, np.array([str(x) == v for x in vals]))
                parts.append({"by": name, "value": v, "n_gt": t[0] + t[2], "fp": t[1], "fn": t[2], "precision": round(pr(*t)[0], 4), "recall": round(pr(*t)[1], 4)})
    hit = np.zeros(len(ge.gt_img), bool)
    hit[ge.gt_glob[(ge.score >= np.float32(a.thr)) & ge.tp[:, 0]]] = True
    segs = {k: (ge.gt_h >= lo) & (ge.gt_h < hi) for k, (lo, hi) in SIZES.items()}
    segs["화면을 거의 채움"] = ge.gt_slices["closeup"]
    segs["상반신만·잘림"] = ge.gt_slices["upper_trunc"]
    res["by_person"] = [{"kind": k, "n_gt": int(v.sum()), "recall": round(float(hit[v].mean()), 4)} for k, v in segs.items() if v.any()]
    res["by_group"] = parts
    # threshold sweep: can a threshold change alone (0 units) reach the target?
    sweep = [(t, *pr(*counts(ge, t, every))) for t in np.round(np.arange(0.05, 0.91, 0.01), 2)]
    good = [t for t, pp, rr in sweep if pp >= a.min_p and rr >= a.min_r]
    b = max(sweep, key=lambda x: min(x[1], x[2]))
    res["thr_ok"] = [float(min(good)), float(max(good))] if good else None
    res["best_balance"] = {"thr": float(b[0]), "precision": round(b[1], 4), "recall": round(b[2], 4)}
    res["pass"] = bool(p >= a.min_p and r >= a.min_r and tp + fn > 0)
    # error pictures
    off = np.r_[0, np.cumsum([len(x[0]) for x in raw])]
    order = []
    for i, (gt, bx, c) in enumerate(raw):
        k = c >= np.float32(a.thr)
        miss = ~hit[off[i]:off[i + 1]]
        mine = (ge.det_img == i) & (ge.score >= np.float32(a.thr))
        is_fp = ~ge.tp[mine, 0]                                  # same order as bx[k]: both sorted by score (stable)
        if miss.any() or is_fp.any():
            order.append((int(miss.sum() + is_fp.sum()), i, gt, bx[k], c[k], miss, is_fp))
    for n, i, gt, bx, c, miss, is_fp in sorted(order, key=lambda x: (-x[0], x[1]))[: a.max_errors]:
        draw(read_bgr(str(root / "images" / f"{stems[i]}.jpg")), gt, bx, c, miss, is_fp, out / "errors" / f"{stems[i]}.jpg")
    res["error_images"] = len(order)
    return res


def score_count(det: Deployed, root: Path, stems: list[str], meta: dict, a: argparse.Namespace) -> dict:
    tp = fp = fn = same = 0
    for s in stems:
        _, c = det.detect(read_bgr(str(root / "images" / f"{s}.jpg")))
        n, g = int((c >= np.float32(a.thr)).sum()), int(meta[s]["persons"])
        tp += min(n, g); fp += max(n - g, 0); fn += max(g - n, 0); same += n == g
    p, r = pr(tp, fp, fn)
    return {"n_img": len(stems), "n_gt": tp + fn, "fp": fp, "fn": fn, "precision": round(p, 4), "recall": round(r, 4), "exact_count": round(same / len(stems), 4)}


def pick_frames(root: Path, meta: dict, is_base: bool) -> tuple[list[str], str]:
    """frames this model may be scored on"""
    seen = used_sessions(load_history(root))
    if is_base or not seen:
        return sorted(meta), ""
    left = sorted(s for s in meta if meta[s]["session"] not in seen)
    return left, f"학습·선택에 쓴 세션 {len(seen)}개는 뺐어요"


def main() -> int:
    utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--model", type=Path, nargs="+", default=[BASE_ONNX])
    ap.add_argument("--thr", type=float, default=THR)
    ap.add_argument("--min-recall", dest="min_r", type=float, default=0.95)
    ap.add_argument("--min-precision", dest="min_p", type=float, default=0.95)
    ap.add_argument("--sessions", nargs="+", default=[], metavar="SESSION", help="score only these sessions (default: all)")
    ap.add_argument("--max-errors", type=int, default=60, help="error pictures to save per model")
    ap.add_argument("--same-frames", action="store_true", help="score every model on the holdout frames only (fair side-by-side)")
    ap.add_argument("--out", type=Path, default=None, help="default <data>/reports")
    a = ap.parse_args()
    root = data_root(a.data)
    out_root = outside_repo(a.out, "보고서 폴더") if a.out else root / "reports"
    meta = load_frames(root)
    if not meta:
        raise SystemExit(f"{root}에 프레임이 없어요. extract_frames.py를 먼저 돌리세요.")
    names = sorted({m["session"] for m in meta.values()})
    if set(a.sessions) - set(names):
        raise SystemExit(f"없는 세션이에요: {sorted(set(a.sessions) - set(names))} (있는 세션: {names})")
    code = 0
    for path in a.model:
        sha = sha256_file(path)
        base = sha == BASE_ONNX_SHA
        name = "p3_kd_B_s1" if base else (path.parent.name if path.name == "model.onnx" else path.stem)
        stems, note = pick_frames(root, meta, base and not a.same_frames)
        if a.sessions:
            stems = [s for s in stems if meta[s]["session"] in a.sessions]
            note = " · ".join(x for x in (note, f"고른 세션만: {', '.join(a.sessions)}") if x)
        lab = [s for s in stems if (root / "labels" / f"{s}.txt").exists()]
        cnt = [s for s in stems if meta[s].get("persons") is not None]
        old = out_root / name / "report.json"
        if old.exists() and json.loads(old.read_text(encoding="utf-8")).get("sha256") != sha:
            name += f"_{sha[:6]}"                                # another model with the same name: keep both reports
        out = out_root / name
        det = Deployed(path)
        t0 = time.time()
        row = {"model": name, "sha256": sha, "input": [det.w, det.h], "thr": a.thr, "iou": 0.5, "pre_size": list(PRE_SIZE),
               "target": {"recall": a.min_r, "precision": a.min_p}, "note": note}
        for f in (out / "errors").glob("*.jpg") if out.exists() else []:
            f.unlink()                                           # pictures of the previous run of this script
        if lab:
            todo = Counter(meta[s]["session"] for s in set(stems) - set(lab))
            row.update(mode="boxes", unlabeled=sum(todo.values()), unlabeled_by_session=dict(sorted(todo.items())), **score_boxes(det, root, lab, meta, a, out))
            row["pass"] = row["pass"] and not todo               # skipped frames may be the hard ones
            row["verdict"] = "NO_JUDGEMENT" if todo or not row["n_gt"] else "PASS" if row["pass"] else "FAIL"
        elif cnt:
            row.update(mode="count", **score_count(det, root, cnt, meta, a), verdict="NO_JUDGEMENT")
        else:
            row.update(mode="none", verdict="NO_JUDGEMENT")
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.json").write_text(json.dumps(row, ensure_ascii=False, indent=1), encoding="utf-8")
        md = report(row)
        (out / "report.md").write_text(md, encoding="utf-8")
        print(md + f"\n({time.time() - t0:.0f}초, {out})\n", flush=True)
        code = max(code, {"PASS": 0, "FAIL": 1, "NO_JUDGEMENT": 2}[row["verdict"]])
    return code


def report(r: dict) -> str:
    t = r["target"]
    L = [f"# 전시용 시야 채점: {r['model']} ({r['input'][0]}×{r['input'][1]})", ""]
    if r["mode"] == "none":
        return "\n".join(L + ["**판정 불가**: 확인한 라벨도, 사람 수(--persons)도 없어요." + (f" {r['note']}, 남은 세션이 없으면 새 영상이 필요해요." if r["note"] else "")])
    ok = lambda v, m: "충족" if v >= m else "미달"  # noqa: E731
    todo = r.get("unlabeled", 0)
    head = {"PASS": "**통과**", "FAIL": "**미달**", "NO_JUDGEMENT": f"**판정 보류 (라벨을 확인하지 않은 사진 {todo}장)**" if todo else "**판정 불가 (임시 점수)**"}[r["verdict"]]
    L += [f"{head} · 임계값 {r['thr']} · 사진 {r['n_img']}장 · 사람 {r['n_gt']}명" + (f" · {r['note']}" if r["note"] else ""), "",
          "| 항목 | 값 | 95% 신뢰구간 | 기준 | 결과 |", "|---|---:|---|---:|---|"]
    for k, name in (("recall", "Recall"), ("precision", "Precision")):
        ci = r.get(f"{k}_ci")
        L.append(f"| {name} | {r[k]:.3f} | {f'{ci[0]:.3f}~{ci[1]:.3f}' if ci else '없음'} | {t[k]} | {ok(r[k], t[k])} |")
    if r["mode"] == "count":
        return "\n".join(L + ["", f"사람 수만 센 점수예요 (수가 정확한 장 {r['exact_count']:.0%}). 엉뚱한 곳을 사람으로 봐도 수가 맞으면 놓치니, "
                                  "정식 판정은 review_labels.py로 라벨을 확인한 뒤에 해요."])
    L += ["", f"놓침 {r['fn']}명 · 잘못 찾음 {r['fp']}개 · 발 위치 오차 중앙값 {r['foot_err_median']:.3f} (사람 키 대비) · 틀린 장면 {r['error_images']}장 (errors 폴더: 주황 = 놓침, 빨강 = 잘못 찾음)"]
    if todo:
        L.append("아래 점수는 확인한 사진만으로 낸 참고값이에요. 확인하지 않은 사진: " + ", ".join(f"{k} {v}장" for k, v in r["unlabeled_by_session"].items()))
    if r["n_gt"] < 100 or r["n_sessions"] < 3:
        L.append(f"주의: 표본이 적어요 (사람 {r['n_gt']}명, 세션 {r['n_sessions']}개). 100명 · 3세션 이상이면 판정을 더 믿을 수 있어요.")
    L += ["", "| 사람 크기·모습 (448×336 기준) | 수 | Recall |", "|---|---:|---:|"] + [f"| {x['kind']} | {x['n_gt']} | {x['recall']:.3f} |" for x in r["by_person"]]
    if r["by_group"]:
        L += ["", "| 구분 | 값 | 사람 | 놓침 | 잘못 찾음 | Recall | Precision |", "|---|---|---:|---:|---:|---:|---:|"]
        L += [f"| {x['by']} | {x['value']} | {x['n_gt']} | {x['fn']} | {x['fp']} | {x['recall']:.3f} | {x['precision']:.3f} |" for x in r["by_group"]]
    b = r["best_balance"]
    L += ["", "## 다음 할 일"]
    if todo:
        L.append("review_labels.py에서 \"안 본 장으로\"를 눌러 나머지를 확인한 뒤 다시 채점하세요. 다 확인한 세션만 채점하려면 --sessions에 그 이름을 적으세요.")
    elif r["verdict"] == "PASS":
        L.append("추가 학습이 필요 없어요. 코랩 단위를 쓰지 마세요.")
    elif r["thr_ok"]:
        L.append(f"임계값만 {r['thr_ok'][0]:.2f}~{r['thr_ok'][1]:.2f}로 바꾸면 이 사진들에서는 둘 다 기준을 넘어요 (단위 0). 같은 사진으로 고른 값이니 다른 영상에서 다시 채점하세요.")
    else:
        L.append(f"임계값을 바꿔도 안 돼요 (가장 균형 잡힌 값 {b['thr']:.2f}에서 Recall {b['recall']:.3f}, Precision {b['precision']:.3f}). "
                 + ("p3_kd_C(384×288)가 있으면 먼저 채점하고(단위 0), 그래도 미달이면 make_ft_data.py로 추가 학습을 준비하세요."
                    if r["model"] == "p3_kd_B_s1" else "errors 폴더에서 틀린 장면을 보고 비슷한 사진을 더 모으거나, 작은 사람을 놓친다면 oh_ft_B_384를 써 보세요."))
    return "\n".join(L)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit as e:
        if isinstance(e.code, str):                              # a message: not a verdict, so not exit code 1
            print(e.code, file=sys.stderr)
            sys.exit(2)
        raise
