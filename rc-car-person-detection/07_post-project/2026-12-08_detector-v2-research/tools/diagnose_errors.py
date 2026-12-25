"""Where do the misses and false alarms of p3_kd_B_s1 come from?  (CPU, 0 Colab units)

  python -s tools/diagnose_errors.py --set coco                       # E3 (indoor/outdoor known)
  python -s tools/diagnose_errors.py --set e1 e2dev --referee yolo26m.pt
Sets, preprocessing and matching are those of tools/eval_v2.py (IoU 0.5, conf >= 0.05, 448x336 reference frame), so the
"check" line reproduces the reported numbers.  e2final / test images need --allow-test: they were meant to be read once.

Tables written to OUT.md / OUT.json (numbers only, no pictures):
  0 summary: main cause per KPI, picked by the rules in summary()
  1 misses by cause x segment     low = right box, score below --thr | loc = box in the wrong place (IoU 0.1-0.5) |
                                  merged = only a box that already belongs to a neighbour | unseen = no usable box at all
  2 false alarms by cause         near = extra crooked box on a person already found | loc = crooked box on a missed person |
                                  dup = second good box on the same person | bg = nobody there according to the labels
  3 oracle: how much each KPI would gain if one cause were fixed perfectly
  4 box edges: error of top / bottom / left / right, AP50-AP75 gap by size, AP75 if one edge were perfect
  5 zoom test: the same missed people shown 2x / 3x larger to the same model -> resolution limit or not
  6 --referee: a bigger model checks the "nobody there" boxes and the unseen people -> label problems or not
  7 other models on the same set, copied from results/eval/phase3_*.jsonl (needs no pictures)
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import eval_v2 as ev  # noqa: E402  (puts ROOT/src on sys.path)
from rc_detector_v2.evaluation import SIZE_BINS, GroupEval, ImageRecord, box_iou, match_image, to_ref  # noqa: E402
from rc_detector_v2.preprocess import letterbox, read_bgr, to_tensor  # noqa: E402

BASE = ROOT.parent / "2026-12-06_pi4-model-zoo" / "models" / "rc_v2_B_320x240_fp32.onnx"
KNOWN = {"e1": "phase3_e1", "e2dev": "phase3_e2dev", "e2final": "phase3_e2final", "coco": "phase3_coco"}
KNOWN_RUNS = {"S1_HN2": "예전 차 모델 (320)", "p3_kd_B_s1": "현행 (320)", "p3_kd_C": "C 후보 (384)", "p1_yolo26n_relu": "yolo26n, COCO 사전학습 (320)"}
FN_KO = {"unseen": "아예 못 봄", "low": "점수가 낮음", "loc": "상자 어긋남", "merged": "옆 사람과 합쳐짐"}
FP_KO = {"bg": "사람 없는 곳", "near": "이미 찾은 사람 옆 여분", "loc": "놓친 사람에 어긋난 상자", "dup": "같은 사람 두 번"}
SIZE_KO = {"tiny_lt16": "아주 작음 (<16px)", "small_16_32": "작음 (16~32px)", "medium_32_96": "중간 (32~96px)", "large_ge96": "큼 (96px 이상)"}
KPI = ("map50_95", "ap50", "ap75", "best_f1", "recall@p0.75", "recall_small_16_32")
EDGES = {"y2": (3, "아래(발)"), "y1": (1, "위(머리)"), "x1": (0, "왼쪽"), "x2": (2, "오른쪽")}


# ---- causes ---------------------------------------------------------------------------------------------------
def classify(rec: ImageRecord, thr: float) -> dict[str, np.ndarray]:
    """per GT: cause ("tp" or FN type) and matched det; per det >= thr: cause ("tp", FP type or "ign")"""
    order = np.argsort(-rec.scores, kind="stable")
    det, sc = rec.det[order].reshape(-1, 4), rec.scores[order]
    on = sc >= np.float32(thr)
    tp, ign, gi, _ = match_image(det[on], sc[on], rec.gt.reshape(-1, 4), rec.ignore)
    G, D = len(rec.gt), int(on.sum())
    iou = box_iou(det, rec.gt) if len(det) and G else np.zeros((len(det), G), np.float32)      # [all dets, G]
    gt_c, det_c = np.full(G, "unseen", object), np.full(D, "bg", object)
    gt_det = np.full(G, -1, np.int64)
    for d in range(D):
        best = iou[d].max() if G else 0.0
        if tp[d, 0]:
            det_c[d] = "tp"
            gt_c[gi[d]], gt_det[gi[d]] = "tp", d
        elif ign[d, 0]:
            det_c[d] = "ign"
        elif best >= 0.5:
            det_c[d] = "dup"
        elif best >= 0.1:
            det_c[d] = "loc"
    for d in np.nonzero(det_c == "loc")[0]:
        if gt_c[iou[d].argmax()] == "tp":
            det_c[d] = "near"
    for g in np.nonzero(gt_c == "unseen")[0]:
        if (iou[~on, g] >= 0.5).any():
            gt_c[g] = "low"
        elif any(iou[d].argmax() == g for d in np.nonzero(det_c == "loc")[0]):
            gt_c[g] = "loc"
        elif (iou[:D, g][det_c == "tp"] >= 0.3).any():
            gt_c[g] = "merged"
    return {"gt": gt_c, "det": det_c, "gt_det": gt_det, "boxes": det[on], "scores": sc[on]}


def segments(recs: list[ImageRecord], indoor: list) -> dict[str, np.ndarray]:
    """segment name -> [all GTs] bool"""
    cat = lambda xs: np.concatenate(xs) if xs else np.zeros(0)  # noqa: E731
    h = cat([r.gt.reshape(-1, 4)[:, 3] - r.gt.reshape(-1, 4)[:, 1] for r in recs])
    out = {SIZE_KO[k]: (h >= lo) & (h < hi) for k, (lo, hi) in SIZE_BINS.items()}
    out["근접 (화면 60% 이상)"] = cat([r.gt_slices["closeup"] for r in recs]).astype(bool)
    out["상반신·잘림"] = cat([r.gt_slices["upper_trunc"] for r in recs]).astype(bool)
    if any(i is not None for i in indoor):
        ind = cat([np.full(len(r.gt), bool(i)) for r, i in zip(recs, indoor)]).astype(bool)
        out["실내"], out["실외·기타"] = ind, ~ind
    crowd = cat([np.full(len(r.gt), len(r.gt)) for r in recs])
    out["한 장에 1~2명"], out["한 장에 6명 이상"] = crowd <= 2, crowd >= 6
    return out


# ---- oracles --------------------------------------------------------------------------------------------------
def fixed(recs: list[ImageRecord], what: str) -> list[ImageRecord]:
    """records with one cause repaired on every detection (any score)"""
    out = []
    for r in recs:
        c = classify(r, 0.0)                                                 # all kept detections, score order
        b, s, kind, gt = c["boxes"].copy(), c["scores"].copy(), c["det"], r.gt.reshape(-1, 4)
        keep = np.ones(len(b), bool)
        if what in ("bg", "dup"):
            keep = kind != what
        elif what == "loc":                                                 # snap to its person if nobody else has it
            free = c["gt"] != "tp"
            for d in np.nonzero(np.isin(kind, ["loc", "near"]))[0]:
                g = int(box_iou(b[d:d + 1], gt)[0].argmax())
                if free[g]:
                    b[d], free[g] = gt[g], False
                else:
                    keep[d] = False
        elif what == "score":                                               # right boxes always rank above wrong ones
            s = np.where(kind == "tp", s + 1.0, s)
        elif what == "unseen":                                              # people without any usable box do not count
            k = ~np.isin(c["gt"], ["unseen", "merged"])
            out.append(dataclasses.replace(r, gt=gt[k], gt_slices={n: v[k] for n, v in r.gt_slices.items()}))
            continue
        elif what in EDGES:                                                 # one edge of every matched box made perfect
            for g, d in enumerate(c["gt_det"]):
                if d >= 0:
                    b[d, EDGES[what][0]] = gt[g, EDGES[what][0]]
        elif what == "edges":
            for g, d in enumerate(c["gt_det"]):
                if d >= 0:
                    b[d] = gt[g]
        out.append(dataclasses.replace(r, det=b[keep], scores=s[keep]))
    return out


def ap_in_bin(ge: GroupEval, t: int, lo: float, hi: float) -> float:
    """AP at IoU index t for people of one size: other people, and unmatched boxes of other sizes, do not count"""
    inb = (ge.gt_h >= lo) & (ge.gt_h < hi)
    dh = ge.det_box[:, 3] - ge.det_box[:, 1]
    own = np.where(ge.gt_glob >= 0, inb[np.maximum(ge.gt_glob, 0)], (dh >= lo) & (dh < hi)) & ~ge.ign[:, 0]
    tp = ge.tp[own, t]
    c = np.cumsum(tp)
    return GroupEval._ap101(c / np.arange(1, len(tp) + 1), c / max(int(inb.sum()), 1))


# ---- zoom test ------------------------------------------------------------------------------------------------
def zoom_recall(model: str, items: list[dict], recs: list[ImageRecord], thr: float, zooms: tuple[int, ...], n_max: int, threads: int) -> list[dict]:
    """recall of the same people when a 1/z-size window around them fills the network input"""
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = threads
    se = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
    _, _, H, W = se.get_inputs()[0].shape
    rows, rng = [], np.random.default_rng(0)
    causes = [classify(r, thr)["gt"] for r in recs]
    for key in ("tiny_lt16", "small_16_32", "medium_32_96"):
        lo, hi = SIZE_BINS[key]
        pool = [(i, g) for i, r in enumerate(recs) for g, h in enumerate(r.gt.reshape(-1, 4)[:, 3] - r.gt.reshape(-1, 4)[:, 1]) if lo <= h < hi]
        pick = [pool[j] for j in sorted(rng.choice(len(pool), min(n_max, len(pool)), replace=False))] if pool else []
        if not pick:
            continue
        native = np.array([causes[i][g] == "tp" for i, g in pick])
        row = {"size": SIZE_KO[key], "n": len(pick), "x1": round(float(native.mean()), 4)}
        hit = {z: np.zeros(len(pick), bool) for z in zooms}
        last, bgr, gts = -1, None, None
        for k, (i, g) in enumerate(pick):
            if i != last:
                bgr = read_bgr(str(items[i]["img"])); last = i
                gts = ev.read_yolo(items[i]["img"].parent.parent / "labels" / (items[i]["img"].stem + ".txt"), bgr.shape[1], bgr.shape[0])
            h0, w0 = bgr.shape[:2]
            b = gts[g]
            for z in zooms:
                cw, ch = w0 / z, h0 / z
                x0 = int(np.clip((b[0] + b[2]) / 2 - cw / 2, 0, w0 - cw)); y0 = int(np.clip((b[1] + b[3]) / 2 - ch / 2, 0, h0 - ch))
                crop = bgr[y0:y0 + round(ch), x0:x0 + round(cw)]
                canvas, lb = letterbox(crop, W, H)
                p, s = se.run(None, {se.get_inputs()[0].name: to_tensor(canvas)})
                m = s[0] >= thr
                p = lb.to_source(p[0][m].astype(np.float32))
                q = np.array([[max(b[0] - x0, 0), max(b[1] - y0, 0), min(b[2] - x0, crop.shape[1]), min(b[3] - y0, crop.shape[0])]], np.float32)
                hit[z][k] = len(p) > 0 and box_iou(p, q).max() >= 0.5
        for z in zooms:
            row[f"x{z}"] = round(float(hit[z].mean()), 4)
            row[f"missed_found_x{z}"] = round(float(hit[z][~native].mean()), 4) if (~native).any() else None
        rows.append(row)
    return rows


# ---- referee --------------------------------------------------------------------------------------------------
def referee(name: str, imgsz: int, items: list[dict], recs: list[ImageRecord], cl: list[dict], n_max: int) -> dict:
    """bigger model: does it also see a person in our 'nobody there' boxes / miss the people we never saw?"""
    from kd_labels import run_pt
    need = [i for i, c in enumerate(cl) if (c["det"] == "bg").any() or np.isin(c["gt"], ["unseen", "merged"]).any()]
    need = sorted(np.random.default_rng(0).choice(need, min(n_max, len(need)), replace=False).tolist())
    preds = run_pt(Path(name), [items[i]["img"] for i in need], imgsz, 0.4, "cpu", 8)
    bg = bg_yes = un = un_miss = 0
    for i, p in zip(need, preds):
        h, w = read_bgr(str(items[i]["img"])).shape[:2]
        q = to_ref(p[:, :4].astype(np.float32) * np.array([w, h, w, h], np.float32), w, h)
        f, u = cl[i]["boxes"][cl[i]["det"] == "bg"], recs[i].gt.reshape(-1, 4)[np.isin(cl[i]["gt"], ["unseen", "merged"])]
        bg += len(f); un += len(u)
        if len(f):
            bg_yes += int((box_iou(f, q).max(1) >= 0.5).sum()) if len(q) else 0
        if len(u):
            un_miss += int((box_iou(u, q).max(1) < 0.5).sum()) if len(q) else len(u)
    return {"model": Path(name).name, "images": len(need), "bg_boxes": bg, "bg_confirmed_person": bg_yes, "unseen_people": un, "unseen_also_missed": un_miss}


def known_rows(name: str) -> dict[str, dict]:
    f = ROOT / "results" / "eval" / f"{KNOWN.get(name, '')}.jsonl"
    return {x["run"]: x for x in map(json.loads, f.read_text(encoding="utf-8").splitlines())} if f.is_file() else {}


def known_results(name: str) -> str:
    """measured earlier, copied as they are: same set, other resolution / other architecture"""
    f = ROOT / "results" / "eval" / f"{KNOWN.get(name, '')}.jsonl"
    if not known_rows(name):
        return ""
    rows = known_rows(name)
    cols = {"map50_95": "mAP", "ap50": "AP50", "ap75": "AP75", "best_f1": "F1", "recall@p0.75": "R@P0.75", "recall_small_16_32": "small R", "recall_medium_32_96": "medium R",
            "recall_slice_closeup": "근접 R", "recall_slice_upper_trunc": "상반신·잘림 R", "foot_err_median": "발끝 오차"}
    L = [f"**7. {name}에서 이미 잰 다른 모델** (`results/eval/{f.name}` 그대로, 각 모델의 best-F1 운영점)", "", "| 모델 | " + " | ".join(cols.values()) + " |", "|---|" + "---:|" * len(cols)]
    L += [f"| {ko} | " + " | ".join(f"{rows[k][c]:.3f}" for c in cols) + " |" for k, ko in KNOWN_RUNS.items() if k in rows]
    return "\n".join(L)


# ---- report ---------------------------------------------------------------------------------------------------
def diagnose(name: str, model: str, a: argparse.Namespace, ns: argparse.Namespace) -> dict:
    ns.set = name
    items = ev.build_items(ns)
    recs, info = ev.run_model(model, items, ns)
    ge = GroupEval(recs)
    base = ge.metrics()
    cl = [classify(r, a.thr) for r in recs]
    gt_c, det_c = np.concatenate([c["gt"] for c in cl]), np.concatenate([c["det"] for c in cl])
    seg = {"전체": np.ones(len(gt_c), bool), **segments(recs, [it["indoor"] for it in items])}
    n_fn = int((gt_c != "tp").sum())
    res = {"set": name, "n_img": len(items), "n_gt": len(gt_c), "thr": a.thr, "model": info["model"], "check": {k: round(base[k], 4) for k in KPI},
           "at_thr": {"precision": round(float((det_c == "tp").sum() / max(np.isin(det_c, ["tp", *FP_KO]).sum(), 1)), 4), "recall": round(1 - n_fn / len(gt_c), 4)}}
    res["fn"] = [{"segment": k, "n": int(m.sum()), "recall": round(float((gt_c[m] == "tp").mean()), 4), "fn": int((gt_c[m] != "tp").sum()),
                  "fn_share": round(float((gt_c[m] != "tp").sum() / max(n_fn, 1)), 4), **{c: int((gt_c[m] == c).sum()) for c in FN_KO}}
                 for k, m in seg.items() if m.any()]
    # false alarms, by the size of the wrong box and by scene
    dh = np.concatenate([c["boxes"][:, 3] - c["boxes"][:, 1] for c in cl])
    ind = np.concatenate([np.full(len(c["det"]), it["indoor"] if it["indoor"] is not None else -1, np.int64) for c, it in zip(cl, items)])
    dseg = {"전체": np.ones(len(dh), bool), **{SIZE_KO[k]: (dh >= lo) & (dh < hi) for k, (lo, hi) in SIZE_BINS.items()}, "실내": ind == 1, "실외·기타": ind == 0}
    res["fp"] = [{"segment": k, "det": int((m & (det_c != "ign")).sum()), "fp": int(np.isin(det_c[m], list(FP_KO)).sum()),
                  "precision": round(float((det_c[m] == "tp").sum() / max((det_c[m] != "ign").sum(), 1)), 4), **{c: int((det_c[m] == c).sum()) for c in FP_KO}}
                 for k, m in dseg.items() if m.any()]
    # oracles
    res["oracle"] = []
    for what in ("unseen", "score", "loc", "bg", "dup"):
        m = GroupEval(fixed(recs, what)).metrics()
        res["oracle"].append({"fix": what, **{f"d_{k}": round(m[k] - base[k], 4) for k in KPI if not (what == "unseen" and k == "recall_small_16_32")}})
    # edges
    g_all, d_all, h_all, m_all = [], [], [], {k: [] for k in seg}
    off = 0
    for r, c in zip(recs, cl):
        k = np.nonzero(c["gt_det"] >= 0)[0]
        g_all.append(r.gt.reshape(-1, 4)[k]); d_all.append(c["boxes"][c["gt_det"][k]])
        for s in seg:
            m_all[s].append(seg[s][off:off + len(r.gt)][k])
        off += len(r.gt)
    g, d = np.concatenate(g_all), np.concatenate(d_all)
    h = np.maximum(g[:, 3] - g[:, 1], 1e-6)
    scale = int(info["size"].split("x")[0]) / 448
    res["edges"] = []
    for s in seg:
        m = np.concatenate(m_all[s]).astype(bool)
        if m.sum() < 20:
            continue
        row = {"segment": s, "tp": int(m.sum())}
        for e, (j, _) in EDGES.items():
            err = d[m, j] - g[m, j]
            row[e] = {"median_abs_pct_h": round(float(np.median(np.abs(err) / h[m]) * 100), 2), "p90_abs_pct_h": round(float(np.percentile(np.abs(err) / h[m], 90) * 100), 2),
                      "bias_pct_h": round(float(np.median(err / h[m]) * 100), 2), "median_abs_input_px": round(float(np.median(np.abs(err)) * scale), 2)}
        res["edges"].append(row)
    res["ap_by_size"] = [{"size": SIZE_KO[k], "ap50": round(ap_in_bin(ge, 0, *b), 4), "ap75": round(ap_in_bin(ge, 5, *b), 4)} for k, b in SIZE_BINS.items()]
    res["perfect_edge"] = []
    for e in (*EDGES, "edges"):
        m = GroupEval(fixed(recs, e)).metrics()
        res["perfect_edge"].append({"edge": e, "d_ap75": round(m["ap75"] - base["ap75"], 4), "d_map50_95": round(m["map50_95"] - base["map50_95"], 4)})
    if a.zoom_n:
        res["zoom"] = zoom_recall(model, items, recs, a.thr, (2, 3), a.zoom_n, a.threads)
    if a.referee:
        res["referee"] = referee(a.referee, a.referee_imgsz, items, recs, cl, a.referee_n)
    return res


def summary(r: dict) -> list[str]:
    """table 0: for each KPI the cause with the largest oracle gain, and what separates data / loss / resolution"""
    orc = {x["fix"]: x for x in r["oracle"]}
    names = {"score": "맞는 상자의 점수가 낮음 (분류 학습)", "loc": "상자가 어긋남 (박스 손실·해상도)", "bg": "헷갈리는 배경 (데이터)"}
    known = known_rows(r["set"])

    def others(key: str) -> str:
        if "p3_kd_B_s1" not in known:
            return ""
        d = {k: known[k][key] - known["p3_kd_B_s1"][key] for k in ("p1_yolo26n_relu", "p3_kd_C") if k in known}
        return " · ".join(f"{t} {d[k]:+.3f}" for k, t in (("p1_yolo26n_relu", "같은 해상도의 yolo26n"), ("p3_kd_C", "384 C 후보")) if k in d)

    L = ["**0. 요약: 지표별 병목**", "", "| 지표 | 지금 | 가장 큰 원인 | 원인을 완벽히 고쳤을 때 (상한) | 다른 모델과 차이 |", "|---|---:|---|---|---|"]
    for key, name in (("recall@p0.75", "Recall@P0.75"), ("best_f1", "best-F1")):
        o = sorted(names, key=lambda k: -orc[k][f"d_{key}"])
        L.append(f"| {name} | {r['check'][key]:.3f} | {names[o[0]]} | " + " · ".join(f"{names[k].split(' (')[0]} {orc[k]['d_' + key]:+.3f}" for k in o) + f" | {others(key)} |")
    small = next((x for x in r["fn"] if x["segment"] == SIZE_KO["small_16_32"]), None)
    z = {x["size"]: x for x in r.get("zoom", [])}.get(SIZE_KO["small_16_32"])
    if small:
        # share of the gap to the medium size that closes when the same people are shown larger; the rest is occlusion / data
        mid = next((x["recall"] for x in r["fn"] if x["segment"] == SIZE_KO["medium_32_96"]), 1.0)
        share = [min(max((z[k] - z["x1"]) / max(mid - z["x1"], 1e-6), 0.0), 1.0) for k in ("x2", "x3")] if z else []
        why = f"중간 크기와의 차이 중 해상도 몫 {share[0]:.0%} (2배) ~ {share[1]:.0%} (3배), 나머지는 가림·데이터" if z else "확대 시험 안 함"
        L.append(f"| small R (16~32px) | {r['check']['recall_small_16_32']:.3f} | {why} | "
                 f"놓침의 {small['unseen'] / max(small['fn'], 1):.0%}는 아예 못 봄" + (f" · 2배로 키우면 {z['x1']:.3f} -> {z['x2']:.3f}, 3배 {z['x3']:.3f}" if z else "") + f" | {others('recall_small_16_32')} |")
    if r["edges"]:
        e, pe = r["edges"][0], {x["edge"]: x["d_ap75"] for x in r["perfect_edge"]}
        top = max(EDGES, key=lambda k: pe[k])
        L.append(f"| y_max (박스 아래) | {e['y2']['median_abs_pct_h']:.1f}% | {'아래쪽 변' if top == 'y2' else '아래쪽만의 문제가 아님 (' + EDGES[top][1] + ' 변이 더 큼)'} | "
                 f"오차 {e['y2']['median_abs_input_px']:.1f}px, 치우침 {e['y2']['bias_pct_h']:+.1f}% · 한 변만 완벽하면 AP75 " + ", ".join(f"{EDGES[k][1]} {pe[k]:+.3f}" for k in sorted(EDGES, key=lambda k: -pe[k])) + f" | {others('ap75').replace('yolo26n ', 'yolo26n AP75 ')} |")
    else:
        L.append("| y_max (박스 아래) | | 맞은 상자가 20개보다 적어 재지 않음 | | |")
    c = r["check"]
    g = [f"{x['size'].split(' (')[0]} {x['ap50'] - x['ap75']:.2f}" for x in r["ap_by_size"][1:]]
    L.append(f"| AP50 − AP75 | {c['ap50'] - c['ap75']:.3f} | 상자 정밀도 | 크기별 차이 " + ", ".join(g) + " | |")
    return [*L, ""]


def md(r: dict) -> str:
    p = lambda v: "" if v is None else f"{v:.3f}"  # noqa: E731
    fn, fp = r["fn"], r["fp"]
    L = [f"## {r['set']} · 사진 {r['n_img']}장 · 사람 {r['n_gt']}명 · {r['model']} · 임계값 {r['thr']}", "",
         "재현 확인: " + " · ".join(f"{k} {v:.3f}" for k, v in r["check"].items()) + f" · 임계값 {r['thr']}에서 Precision {r['at_thr']['precision']:.3f}, Recall {r['at_thr']['recall']:.3f}", "", *summary(r),
         "**1. 놓친 사람(FN)의 원인**", "", "| 구간 | 사람 | Recall | 놓침 | 전체 놓침 중 | " + " | ".join(FN_KO.values()) + " |", "|---|---:|---:|---:|---:|" + "---:|" * len(FN_KO)]
    for x in fn:
        L.append(f"| {x['segment']} | {x['n']} | {x['recall']:.3f} | {x['fn']} | {x['fn_share']:.0%} | " + " | ".join(f"{x[c]} ({x[c] / max(x['fn'], 1):.0%})" for c in FN_KO) + " |")
    L += ["", "**2. 잘못 찾은 상자(FP)의 원인**", "", "| 구간 (상자 크기) | 상자 | Precision | FP | " + " | ".join(FP_KO.values()) + " |", "|---|---:|---:|---:|" + "---:|" * len(FP_KO)]
    for x in fp:
        L.append(f"| {x['segment']} | {x['det']} | {x['precision']:.3f} | {x['fp']} | " + " | ".join(f"{x[c]} ({x[c] / max(x['fp'], 1):.0%})" for c in FP_KO) + " |")
    ko = {"unseen": "못 본 사람을 빼면 (놓침 상한)", "score": "점수 순서가 완벽하면", "loc": "어긋난 상자를 맞추면", "bg": "사람 없는 곳 상자를 없애면", "dup": "중복 상자를 없애면"}
    L += ["", "**3. 원인 하나를 완벽히 고쳤을 때 늘어나는 값**", "", "| 고친 것 | " + " | ".join(KPI) + " |", "|---|" + "---:|" * len(KPI)]
    for x in r["oracle"]:
        L.append(f"| {ko[x['fix']]} | " + " | ".join(f"{x['d_' + k]:+.3f}" if f"d_{k}" in x else "" for k in KPI) + " |")
    L += ["", "**4. 상자 모서리 오차** (맞은 상자만, 사람 키 대비 %, 편향의 + = 아래쪽/오른쪽으로 밀림)", "",
          "| 구간 | 맞은 수 | 아래 중앙값 | 아래 90% | 아래 편향 | 아래 (입력 px) | 위 중앙값 | 위 편향 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for x in r["edges"]:
        b, t = x["y2"], x["y1"]
        L.append(f"| {x['segment']} | {x['tp']} | {b['median_abs_pct_h']:.1f} | {b['p90_abs_pct_h']:.1f} | {b['bias_pct_h']:+.1f} | {b['median_abs_input_px']:.1f} | {t['median_abs_pct_h']:.1f} | {t['bias_pct_h']:+.1f} |")
    L += ["", "| 크기 | AP50 | AP75 | 차이 |", "|---|---:|---:|---:|"] + [f"| {x['size']} | {x['ap50']:.3f} | {x['ap75']:.3f} | {x['ap50'] - x['ap75']:.3f} |" for x in r["ap_by_size"]]
    L += ["", "| 완벽하게 만든 변 | AP75 변화 | mAP 변화 |", "|---|---:|---:|"]
    L += [f"| {EDGES[x['edge']][1] if x['edge'] in EDGES else '네 변 모두'} | {x['d_ap75']:+.3f} | {x['d_map50_95']:+.3f} |" for x in r["perfect_edge"]]
    if r.get("zoom"):
        L += ["", "**5. 확대 시험** (같은 사람을 2배·3배 크게 넣었을 때의 Recall)", "", "| 크기 | 사람 | 그대로 | 2배 | 3배 | 놓쳤던 사람 중 2배에서 찾음 |", "|---|---:|---:|---:|---:|---:|"]
        L += [f"| {x['size']} | {x['n']} | {x['x1']:.3f} | {x['x2']:.3f} | {x['x3']:.3f} | {p(x['missed_found_x2'])} |" for x in r["zoom"]]
    if r.get("referee"):
        q = r["referee"]
        L += ["", f"**6. 큰 모델({q['model']})의 확인** (사진 {q['images']}장)", "",
              f"- \"사람 없는 곳\" 상자 {q['bg_boxes']}개 중 {q['bg_confirmed_person']}개({q['bg_confirmed_person'] / max(q['bg_boxes'], 1):.0%})는 큰 모델도 사람이라고 했어요 (라벨 누락 의심).",
              f"- 못 본 사람 {q['unseen_people']}명 중 {q['unseen_also_missed']}명({q['unseen_also_missed'] / max(q['unseen_people'], 1):.0%})은 큰 모델도 못 찾았어요 (가림이 심하거나 라벨이 이상한 경우)."]
    return "\n".join(L)


def main() -> None:
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", nargs="+", default=["e1", "e2dev", "coco"], help="as tools/eval_v2.py; without its pictures only table 7 is written")
    ap.add_argument("--model", type=Path, default=BASE)
    ap.add_argument("--thr", type=float, default=0.25)
    ap.add_argument("--zoom-n", type=int, default=800, help="people per size bin in the zoom test (0 = skip)")
    ap.add_argument("--referee", default="", help="Ultralytics .pt, e.g. yolo26m.pt (needs ultralytics; slow on CPU)")
    ap.add_argument("--referee-n", type=int, default=400, help="pictures the referee looks at")
    ap.add_argument("--referee-imgsz", type=int, default=640)
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--from-json", type=Path, default=None, help="an earlier .json of this tool: only write its .md again (seconds, no pictures needed)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None, help="prefix of the .md / .json (default results/eval/diag_<model>)")
    a = ap.parse_args()
    if a.out is None:                                            # another model must not overwrite the current model's tables
        name = "p3_kd_B_s1" if a.model.resolve() == BASE.resolve() else a.model.parent.name if a.model.name == "model.onnx" else a.model.stem
        a.out = ROOT / "results" / "eval" / f"diag_{name}"
    ns = argparse.Namespace(resize="cv2", nms=0.5, groups=ev.V1_ROOT / "reports" / "split_manifest.csv", coco_root=ev.DATA_ROOT / "coco_val_person",
                            allow_test=a.allow_test, no_clamp=False, limit=a.limit, threads=a.threads)
    out, texts = [], []
    if a.from_json:
        for r in json.loads(a.from_json.read_text(encoding="utf-8")):
            texts.append(md(r) + "\n\n" + known_results(r["set"]))
        md_path = a.from_json.with_suffix(".md")
        md_path.write_text(f"# 오차 진단: {a.model.name}\n\n*`tools/diagnose_errors.py`가 만든 표 · {time.strftime('%Y-%m-%d')}*\n\n" + "\n\n".join(texts) + "\n", encoding="utf-8")
        print(f"wrote {md_path}")
        return
    for s in a.set:
        t = time.time()
        try:
            r = diagnose(s, str(a.model), a, ns)
        except (SystemExit, FileNotFoundError) as e:
            if "allow-test" in str(e):
                raise
            print(f"[{s}] 사진이 없어 기존 결과만 옮겨요: {e}", flush=True)
            if known_results(s):
                texts.append(f"## {s} · 이 PC에 사진이 없어 기존 결과만\n\n" + known_results(s))
            continue
        out.append(r); texts.append(md(r) + "\n\n" + known_results(s))
        print(texts[-1] + f"\n\n({s}: {time.time() - t:.0f}초)\n", flush=True)
    if not texts:
        raise SystemExit("평가할 사진이 없어요 (RC_V1_ROOT, RC_V2_BUILD 환경 변수를 확인하세요)")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{a.out}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    Path(f"{a.out}.md").write_text(f"# 오차 진단: {a.model.name}\n\n*`tools/diagnose_errors.py`가 만든 표 · {time.strftime('%Y-%m-%d')}*\n\n" + "\n\n".join(texts) + "\n", encoding="utf-8")
    print(f"wrote {a.out}.md, {a.out}.json")


if __name__ == "__main__":
    main()
