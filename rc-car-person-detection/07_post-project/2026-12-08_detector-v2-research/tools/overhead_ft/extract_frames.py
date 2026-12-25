"""Test video / photo folder -> frames in the overhead data folder (outside git).

  python -s tools/overhead_ft/extract_frames.py D:/cam/clip1.mp4 D:/cam/clip2.avi --place 거실 --every 1.0
  python -s tools/overhead_ft/extract_frames.py D:/cam/clip3.mp4 --persons 2        # always 2 people in view: quick count score

One input = one session.  Sessions are the unit that is kept apart between training and scoring, so record at least 3
separate clips.  --height is only written down as a note; nothing in the pipeline assumes a camera height.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np

from common import IMG_EXT, data_root, load_frames, save_frames, utf8, write_jpg


def frames_of(src: Path, every: float, fps_arg: float):
    """yield (t seconds, frame) about every `every` seconds; photo folder: every picture, t = its number"""
    if src.is_dir() or src.suffix.lower() in IMG_EXT:
        for i, p in enumerate(sorted(q for q in src.iterdir() if q.suffix.lower() in IMG_EXT) if src.is_dir() else [src]):
            im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
            if im is not None:
                yield float(i), im
        return
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise SystemExit(f"영상을 열 수 없어요: {src}")
    fps = fps_arg or cap.get(cv2.CAP_PROP_FPS)
    if not 1 <= fps <= 240:
        fps = 10.0
        print(f"  {src.name}: 초당 장수를 알 수 없어 10으로 봤어요 (--fps로 지정 가능)")
    n, nxt = 0, 0.0
    while cap.grab():
        if n / fps + 1e-6 >= nxt:
            ok, im = cap.retrieve()
            if ok:
                yield n / fps, im
            nxt += every
        n += 1
    cap.release()


def main() -> int:
    utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--data", type=Path, default=None, help="data folder outside git (default ~/rc_overhead_data)")
    ap.add_argument("--every", type=float, default=1.0, help="seconds between frames")
    ap.add_argument("--min-diff", type=float, default=1.0, help="skip a frame that looks the same as the last one (0 = keep all)")
    ap.add_argument("--max", type=int, default=600, help="frames per input")
    ap.add_argument("--fps", type=float, default=0.0, help="for raw streams without a frame rate")
    ap.add_argument("--rotate180", action="store_true")
    ap.add_argument("--place", default="", help="note, e.g. 거실 / 전시장")
    ap.add_argument("--height", type=float, default=None, help="note: camera height in m, if known")
    ap.add_argument("--persons", type=int, default=None, help="people in view in EVERY frame of these inputs (count score)")
    a = ap.parse_args()
    root = data_root(a.data)
    frames = load_frames(root)
    for src in a.inputs:
        src = src.expanduser().resolve()
        if not src.exists():
            raise SystemExit(f"없는 파일이에요: {src}")
        ses = re.sub(r"[^\w\-]+", "_", src.stem).strip("_") or "clip"
        clash = [f for f in frames.values() if f["session"] == ses]
        if clash:
            raise SystemExit(f"세션 {ses!r}이 이미 있어요 ({clash[0]['source']}). 파일 이름을 바꾸거나 다른 --data를 쓰세요.")
        kept, same, last = 0, 0, None
        for t, im in frames_of(src, a.every, a.fps):
            im = cv2.rotate(im, cv2.ROTATE_180) if a.rotate180 else im
            sig = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (64, 48), interpolation=cv2.INTER_AREA).astype(np.int16)
            if a.min_diff and last is not None and np.abs(sig - last).mean() < a.min_diff:
                same += 1
                continue
            stem = f"{ses}__{kept:06d}"
            write_jpg(root / "images" / f"{stem}.jpg", im)
            frames[stem] = {"session": ses, "source": src.name, "t": round(t, 2), "place": a.place, "height_m": a.height, "persons": a.persons}
            last, kept = sig, kept + 1
            if kept >= a.max:
                break
        save_frames(root, frames)
        print(f"{src.name}: {kept}장 저장, 거의 같은 장면 {same}장 건너뜀 (세션 {ses})")
    print(f"모두 {len(frames)}장 · 세션 {len({f['session'] for f in frames.values()})}개 · {root}")
    print("다음: draft_labels.py (초안) -> review_labels.py (확인) -> score_overhead.py (채점)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
