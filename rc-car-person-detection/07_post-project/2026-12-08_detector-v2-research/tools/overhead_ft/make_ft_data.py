"""Confirmed frames -> training package <data>/ft_pack/rc_v2_overhead.zip (upload to MyDrive/rc_v2/).   0 units, no GPU.

  python -s tools/overhead_ft/make_ft_data.py                                  # split by session, about 60 / 20 / 20
  python -s tools/overhead_ft/make_ft_data.py --valid clip3 --holdout clip5    # choose the sessions yourself

A session that was in train or valid of an earlier package never becomes holdout (ft_history.json), and the earlier holdout
stays holdout unless you choose another.  If the last package was never trained on, --last-unused forgets it.

Three parts, never sharing a session: train (learned from), valid (picks the best epoch), holdout (final score only; stays
on this PC, not in the zip).  Frames without people become background examples (oh_neg) in train.
Train pictures: long side 640.  Valid pictures: the cleanroom pre_size (448x336), so epoch scores see the deployed path.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

from common import data_root, load_frames, load_history, pre_resize, used_sessions, utf8, write_jpg

from rc_detector_v2.preprocess import read_bgr  # noqa: E402  (common.py puts src on the path)

LONG = 640
ZIP = "rc_v2_overhead.zip"


def split_sessions(n: Counter, valid: list[str], holdout: list[str], history: list[dict]) -> dict[str, list[str]]:
    """sessions -> {train, valid, holdout}; automatic parts take the sessions closest to 20 % of the labelled frames"""
    used = used_sessions(history)
    if set(holdout) & used:
        raise SystemExit(f"이미 학습 묶음에 넣은 세션이라 최종 채점에 쓸 수 없어요: {sorted(set(holdout) & used)} (바로 앞 묶음으로 학습하지 않았다면 --last-unused)")
    names, total = sorted(n), sum(n.values())
    unknown = set(valid + holdout) - set(names)
    if unknown:
        raise SystemExit(f"라벨이 확인된 세션이 아니에요: {sorted(unknown)} (있는 세션: {names})")
    if set(valid) & set(holdout):
        raise SystemExit("같은 세션을 valid와 holdout에 함께 넣을 수 없어요")
    if len(names) < 3:
        raise SystemExit(f"라벨이 확인된 세션이 {len(names)}개예요. 학습·선택·최종 채점을 나누려면 따로 찍은 영상이 3개 이상 필요해요.")
    if not holdout and history:                                  # keep the final-score sessions of the last package
        holdout = [s for s in history[-1]["sessions"]["holdout"] if s in n and s not in used and s not in valid]
    out = {"valid": list(valid), "holdout": list(holdout)}
    for part, other in (("holdout", valid), ("valid", holdout)):
        if not out[part]:
            free = [s for s in names if s not in out["valid"] + out["holdout"] + other and not (part == "holdout" and s in used)]
            if part == "holdout" and not free:
                raise SystemExit("최종 채점에 쓸 세션이 없어요. 남은 세션은 모두 학습 묶음에 넣은 적이 있어요. 새로 찍은 영상을 하나 이상 추가하세요.")
            out[part] = [min(free, key=lambda s: (abs(n[s] - 0.2 * total), s))] if free else []
    out["train"] = [s for s in names if s not in out["valid"] + out["holdout"]]
    if not all(out.values()):
        raise SystemExit(f"빈 묶음이 있어요: { {k: v for k, v in out.items()} }")
    return out


def main() -> int:
    utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--valid", nargs="*", default=[], metavar="SESSION")
    ap.add_argument("--holdout", nargs="*", default=[], metavar="SESSION")
    ap.add_argument("--last-unused", action="store_true", help="the last package was never used for training: forget it")
    a = ap.parse_args()
    root = data_root(a.data)
    meta = load_frames(root)
    stems = [s for s in sorted(meta) if (root / "labels" / f"{s}.txt").exists()]
    if not stems:
        raise SystemExit("확인한 라벨이 없어요. review_labels.py를 먼저 하세요.")
    history = load_history(root)
    if a.last_unused:
        history = history[:-1]
    parts = split_sessions(Counter(meta[s]["session"] for s in stems), a.valid, a.holdout, history)
    of = {ses: k for k, v in parts.items() for ses in v}
    pack = root / "ft_pack"
    if pack.exists():
        extra = [p.name for p in pack.iterdir() if p.name not in ("overhead", "index_overhead.json", "pack_info.json", ZIP)]
        if extra:
            raise SystemExit(f"{pack}에 이 도구가 만들지 않은 파일이 있어 멈췄어요: {extra[:5]}")
        shutil.rmtree(pack)                                      # only this script's own output
    index, boxes = [], Counter()
    for s in stems:
        part = of[meta[s]["session"]]
        txt = (root / "labels" / f"{s}.txt").read_text(encoding="utf-8")
        n = sum(1 for ln in txt.splitlines() if ln.strip())
        boxes[part] += n
        if part == "holdout":
            continue
        im = read_bgr(str(root / "images" / f"{s}.jpg"))
        im = pre_resize(im) if part == "valid" else pre_resize(im, (LONG, LONG))
        rel = f"overhead/{part}/images/{s}.jpg"
        write_jpg(pack / rel, im)
        lab = pack / f"overhead/{part}/labels/{s}.txt"
        lab.parent.mkdir(parents=True, exist_ok=True)
        lab.write_text(txt, encoding="utf-8")
        src = "oh_valid" if part == "valid" else "oh_train" if n else "oh_neg"
        index.append({"img": rel, "w": im.shape[1], "h": im.shape[0], "n": n, "group": meta[s]["session"], "src": src})
    (pack / "index_overhead.json").write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    info = {"sessions": parts, "images": {**Counter(r["src"] for r in index), "holdout": sum(of[meta[s]["session"]] == "holdout" for s in stems)},
            "persons": dict(boxes), "unlabeled_skipped": len(meta) - len(stems)}
    (pack / "pack_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    if not history or history[-1]["sessions"] != parts:
        history.append({"made": time.strftime("%Y-%m-%d %H:%M"), "sessions": parts})
    (root / "ft_history.json").write_text(json.dumps(history, ensure_ascii=False, indent=1), encoding="utf-8")
    with zipfile.ZipFile(pack / ZIP, "w", zipfile.ZIP_STORED) as z:
        for p in sorted(q for q in pack.rglob("*") if q.is_file() and q.name != ZIP):
            z.write(p, p.relative_to(pack).as_posix())
    print(json.dumps(info, ensure_ascii=False, indent=1))
    if boxes["train"] < 300:
        print(f"주의: 학습용 사람이 {boxes['train']}명뿐이에요. 300명 이상(사진 200장쯤)을 권해요.")
    print(f"{pack / ZIP} ({(pack / ZIP).stat().st_size / 2**20:.1f} MB) -> 구글 드라이브 MyDrive/rc_v2/ 에 올리세요 (공유하지 마세요)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
