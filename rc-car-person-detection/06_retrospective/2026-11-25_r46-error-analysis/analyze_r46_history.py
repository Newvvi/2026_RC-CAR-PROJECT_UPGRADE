"""R46 학습 기록(history.csv) 오류 분석 스크립트 (2026-11-25 추가).

사용법 (저장소 루트에서):
    python rc-car-person-detection/06_retrospective/2026-11-25_r46-error-analysis/analyze_r46_history.py

수업 1장(read_csv, describe, groupby)과 같은 도구만 사용한다.
출력: outputs/ 아래 CSV 3개와 summary.json
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_HISTORY = (
    HERE.parents[1]
    / "02_training-experiments/2026-08-20_final-resolution-search/runs/r46_final448_seed15_100e/history.csv"
)
OUT = HERE / "outputs"
SIZES = {
    "tiny_lt16": "tiny <16px",
    "small_16_32": "small 16-32px",
    "medium_32_96": "medium 32-96px",
    "large_ge96": "large >=96px",
}


def main(history_path: Path = DEFAULT_HISTORY) -> None:
    OUT.mkdir(exist_ok=True)
    df = pd.read_csv(history_path, encoding="utf-8-sig")

    # 1) 손실과 mAP 추세
    curve = df[["epoch", "learning_rate", "train_total", "valid_total",
                "metric_map50_95", "metric_ap50", "metric_ap75",
                "metric_precision", "metric_recall", "metric_f1"]]
    curve.to_csv(OUT / "loss_and_map_by_epoch.csv", index=False)

    # 2) 크기별 recall (long format → groupby로 요약 가능)
    rows = []
    for key, label in SIZES.items():
        part = df[["epoch", f"metric_{key}_gt", f"metric_{key}_recall"]].copy()
        part.columns = ["epoch", "gt", "recall"]
        part["size"] = label
        rows.append(part)
    size_long = pd.concat(rows, ignore_index=True)
    size_long.to_csv(OUT / "size_recall_by_epoch.csv", index=False)
    size_summary = size_long.groupby("size").agg(
        gt=("gt", "first"), recall_max=("recall", "max"),
        recall_last=("recall", "last"))
    size_summary.to_csv(OUT / "size_recall_summary.csv")

    best = df.loc[df["metric_map50_95"].idxmax()]
    vmin = df.loc[df["valid_total"].idxmin()]
    last = df.iloc[-1]
    summary = {
        "history": str(history_path.relative_to(HERE.parents[2])) if history_path.is_relative_to(HERE.parents[2]) else str(history_path),
        "epochs": int(len(df)),
        "best_map_epoch": int(best["epoch"]),
        "best_map50_95": round(float(best["metric_map50_95"]), 6),
        "best_epoch_tp_fp_fn": [int(best["metric_tp"]), int(best["metric_fp"]), int(best["metric_fn"])],
        "best_epoch_f1_at_0.25": round(float(best["metric_f1"]), 4),
        "best_epoch_best_f1": round(float(best["metric_best_f1"]), 4),
        "best_epoch_best_f1_threshold": round(float(best["metric_best_f1_threshold"]), 4),
        "valid_loss_min_epoch": int(vmin["epoch"]),
        "valid_loss_min": round(float(vmin["valid_total"]), 4),
        "last_epoch_map50_95": round(float(last["metric_map50_95"]), 6),
        "last_epoch_valid_loss": round(float(last["valid_total"]), 4),
        "valid_gt_by_size": {SIZES[k]: int(best[f"metric_{k}_gt"]) for k in SIZES},
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(size_summary)


if __name__ == "__main__":
    main()
