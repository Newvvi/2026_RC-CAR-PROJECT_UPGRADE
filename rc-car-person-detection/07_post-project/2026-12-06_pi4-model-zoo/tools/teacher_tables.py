"""Fill the result tables of TEACHER_BASELINE.md from results/*.jsonl, so the doc can be regenerated after re-running evals.
usage: python tools/teacher_tables.py   (run from the zoo folder; rewrites the <!--NAME-->...<!--/NAME--> blocks in place)"""
import json
import re
from pathlib import Path

R = Path("results")
DOC = Path("TEACHER_BASELINE.md")
T, TF, S = "teacher_320x240_fp32.onnx", "teacher_fixed_320x240_fp32.onnx", "s1_hn2_320x240_fp32.onnx"
# clean-set file name -> 12/06 valid file name (same weights)
VALID_NAME = {S: "S1_HN2_U8_E7_320_FP32.onnx", "s1_320x240_fp32.onnx": "S1_320_FP32.onnx",
              "s2_hn2_320x240_fp32.onnx": "S2_HN2_MINED_E3_320_FP32.onnx", "r46_448x336_fp32.onnx": "R46_448_FP32.onnx",
              "r33_576x432_fp32.onnx": "r33_res576_seed11_60e_576x432_fp32.onnx", T: T, TF: TF}
NAMES = {T: "선생님 원본 (받은 그대로)", TF: "선생님 + 디코드 버그 수정", S: "**내 S1_HN2 320 (RC카 기본)**",
         "s1_320x240_fp32.onnx": "내 S1 320", "s2_hn2_320x240_fp32.onnx": "내 S2_HN2 320",
         "r46_448x336_fp32.onnx": "(참고) 내 R46 448", "r33_576x432_fp32.onnx": "(참고) 내 R33 576"}
NAMES.update({v: NAMES[k] for k, v in VALID_NAME.items()})
ORDER = [T, TF, S, "s1_320x240_fp32.onnx", "s2_hn2_320x240_fp32.onnx", "r46_448x336_fp32.onnx", "r33_576x432_fp32.onnx"]


def rows(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.exists() else []


def summary(recs):
    out = [d for d in recs if "thr" not in d and d["model"] in NAMES]
    for d in out:
        if d["model"].startswith("teacher") and "stretch" not in d:
            d["stretch"] = True  # leaky-valid teacher run was made with EVAL_STRETCH=1 before the flag was logged
    key = lambda d: ORDER.index(next((k for k, v in VALID_NAME.items() if v == d["model"]), d["model"])) \
        if next((k for k, v in VALID_NAME.items() if v == d["model"]), d["model"]) in ORDER else 99
    return sorted(out, key=lambda d: (key(d), d.get("nms", 0.5)))


def table(recs):
    g = lambda d, k: d.get(k, float("nan"))
    lines = ["| 모델 | 입력 | 전처리 | NMS | mAP50:95 | AP50 | AP75 | P@0.25 | R@0.25 | best F1 (thr) | 맞힌 박스 IoU | 오탐(FP) | 미탐(FN) | tiny R | small R | medium R | large R |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for d in recs:
        lines.append(
            f"| {NAMES[d['model']]} | {d['size']} | {'stretch' if d.get('stretch') else 'letterbox'} · {d.get('resize', 'pil')} | {d.get('nms', 0.5)} | "
            f"{g(d, 'map50_95'):.3f} | {g(d, 'ap50'):.3f} | {g(d, 'ap75'):.3f} | {g(d, 'precision'):.3f} | {g(d, 'recall'):.3f} | "
            f"{g(d, 'best_f1'):.3f} ({g(d, 'best_f1_threshold'):.2f}) | {g(d, 'mean_tp_iou'):.3f} | {d['fp']:,} | {d['fn']:,} | "
            f"{g(d, 'size_recall.tiny_lt16.recall'):.3f} | {g(d, 'size_recall.small_16_32.recall'):.3f} | "
            f"{g(d, 'size_recall.medium_32_96.recall'):.3f} | {g(d, 'size_recall.large_ge96.recall'):.3f} |")
    return "\n".join(lines)


def thr_table(recs, models):
    hdr = [NAMES[m].replace("**", "") for m in models]
    lines = ["| conf | " + " | ".join(f"{h} P / R / F1" for h in hdr) + " |", "|---:|" + "---|" * len(models)]
    for t in sorted({d["thr"] for d in recs if "thr" in d}):
        cells = []
        for m in models:
            d = next((x for x in recs if x.get("thr") == t and x["model"] == m and x.get("nms", 0.5) == 0.5 and not x.get("stretch_swap")), None)
            cells.append(f"{d['precision']:.3f} / {d['recall']:.3f} / {d['f1']:.3f}" if d else "-")
        lines.append(f"| {t:.2f} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def drop_table(valid, clean):
    lines = ["| 모델 | valid mAP | clean mAP | 하락 | valid best F1 | clean best F1 | 하락 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for m in ORDER:
        c = next((d for d in clean if d["model"] == m and d.get("nms", 0.5) == 0.5), None)
        v = next((d for d in valid if d["model"] == VALID_NAME[m]), None)
        if c and v:
            lines.append(f"| {NAMES[m]} | {v['map50_95']:.3f} | {c['map50_95']:.3f} | {100 * (c['map50_95'] / v['map50_95'] - 1):+.0f}% | "
                         f"{v['best_f1']:.3f} | {c['best_f1']:.3f} | {100 * (c['best_f1'] / v['best_f1'] - 1):+.0f}% |")
    return "\n".join(lines)


def put(doc, name, body):
    pat = re.compile(rf"<!--{name}-->.*?<!--/{name}-->|<!--{name}-->", re.S)
    assert pat.search(doc), name
    return pat.sub(lambda _: f"<!--{name}-->{body}<!--/{name}-->", doc, count=1)


if __name__ == "__main__":
    clean_all = rows(R / "accuracy_clean_unseen.jsonl")
    clean = summary(clean_all)
    clean05 = [d for d in clean if d.get("nms", 0.5) == 0.5]
    swap = summary(rows(R / "accuracy_clean_preproc_swap.jsonl"))
    valid = summary(rows(R / "teacher_valid_step2_leaky.jsonl") + rows(R / "accuracy_valid_step2.jsonl"))
    by = lambda recs, m, nms=0.5: next((d for d in recs if d["model"] == m and d.get("nms", 0.5) == nms), None)

    doc = DOC.read_text(encoding="utf-8")
    doc = put(doc, "CLEAN_TABLE", "\n" + table(clean05) + "\n")
    swap_rows = []
    for m in (T, TF, S):
        for d in (by(clean05, m), next((x for x in swap if x["model"] == m), None)):
            if d:
                swap_rows.append(d)
    doc = put(doc, "SWAP_TABLE", "\n" + table(swap_rows) + "\n")
    nms_rows = [d for d in (by(clean, T), by(clean, T, 0.3), by(clean, TF), by(clean, TF, 0.3), by(clean, S)) if d]
    cv2r = summary(rows(R / "accuracy_clean_cv2resize.jsonl"))
    cv_rows = []
    for m in (T, TF, S):
        for d in (by(clean05, m), next((x for x in cv2r if x["model"] == m), None)):
            if d:
                cv_rows.append(d)
    doc = put(doc, "CV2_TABLE", "\n" + table(cv_rows) + "\n")
    doc = put(doc, "NMS_TABLE", "\n" + table(nms_rows) + "\n")
    doc = put(doc, "THR_TABLE", "\n" + thr_table(clean_all, [T, TF, S]) + "\n")
    doc = put(doc, "LEAKY_TABLE", "\n" + table(valid) + "\n")
    doc = put(doc, "DROP_TABLE", "\n" + drop_table(valid, clean05) + "\n")
    for tag, m in (("C1", T), ("C2", TF)):
        d = by(clean, m)  # UI uses NMS 0.5, same as the tables
        doc = put(doc, tag, f"{d['best_f1_threshold']:.2f}")
    DOC.write_text(doc, encoding="utf-8")
    print("filled", DOC, "| clean rows", len(clean), "| swap rows", len(swap), "| valid rows", len(valid))
