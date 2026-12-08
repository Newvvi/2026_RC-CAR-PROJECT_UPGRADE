"""v1_grouped dataset statistics for planning (read-only).
usage: python dataset_stats.py <v1_grouped_root> <split_manifest.csv> <clean_unseen_509.txt> <out.json>
Box size = box HEIGHT in a letterboxed frame (same definition as rc_detector.metrics size bins)."""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

root, manifest, clean_list, out = map(Path, sys.argv[1:5])
FRAMES = {"448x336": (448, 336), "384x288": (384, 288), "320x240": (320, 240)}
BINS = [("tiny<16", 0, 16), ("small16-32", 16, 32), ("medium32-96", 32, 96), ("large>=96", 96, 1e9)]

# ---- source / domain guess from group ids --------------------------------------------------------
KW = {
    "indoor": r"room|office|meeting|conference|class|kitchen|home|indoor|desk|laptop|restaurant|cafe|coffee|"
              r"mall|store|shop|gym|hospital|bar|interior|bedroom|living|team|business|work|startup|studio|"
              r"lecture|library|church|airport|station|subway|metro",
    "outdoor": r"street|park|beach|road|outdoor|playground|field|city|walk|crowd|market|festival|sport|football|"
               r"soccer|run|race|square|traffic|pedestrian|hike|mountain|snow|garden|plaza|parade|marathon|"
               r"basketball|tennis|baseball|stadium|campus|school|yard|sidewalk|crosswalk|town",
}
VOC = re.compile(r"^(19|20)\d{2}_\d{6}")
FRAME = re.compile(r"frame|video|vid_|clip|cam\d|_\d{4,6}$")


def domain_of(group: str) -> str:
    g = group.lower()
    if VOC.match(g):
        return "pascal_voc_like"
    hits = [k for k, rx in KW.items() if re.search(rx, g)]
    if len(hits) == 1:
        return hits[0]
    if len(hits) == 2:
        return "both_kw"
    if FRAME.search(g):
        return "video_frame_like"
    return "unknown"


rows = list(csv.DictReader(open(manifest, encoding="utf-8-sig")))
img2group = {Path(r["output_image"].replace("\\", "/")).name: r["group_id"] for r in rows}
clean = {l.strip().split("/")[-1] for l in open(clean_list, encoding="utf-8") if l.strip()}


def stats_for(paths: list[Path]) -> dict:
    hs = {k: [] for k in FRAMES}
    asp, per_img, img_ar, img_res, edge, closeup, empty = [], [], [], [], 0, 0, 0
    groups = Counter()
    for p in paths:
        with Image.open(p) as im:
            iw, ih = im.size
        img_ar.append(iw / ih)
        img_res.append(max(iw, ih))
        groups[img2group.get(p.name, "?")] += 1
        lab = p.parent.parent / "labels" / (p.stem + ".txt")
        n = 0
        for line in lab.read_text().split("\n") if lab.exists() else []:
            t = line.split()
            if len(t) < 5:
                continue
            cx, cy, w, h = map(float, t[1:5])
            bw, bh = w * iw, h * ih  # original px
            if bw <= 0 or bh <= 0:
                continue
            n += 1
            asp.append(bh / bw)
            x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
            edge += (x1 <= 0.01) or (y1 <= 0.01) or (x2 >= 0.99) or (y2 >= 0.99)
            closeup += h >= 0.6  # person spans >=60% of image height
            for k, (W, H) in FRAMES.items():
                s = min(W / iw, H / ih)
                hs[k].append(bh * s)
        per_img.append(n)
        empty += n == 0
    asp_a, per = np.array(asp), np.array(per_img)
    res = {"images": len(paths), "boxes": int(per.sum()), "empty_images": empty,
           "unique_groups": len(groups),
           "imgs_per_group_mean": round(len(paths) / max(len(groups), 1), 2),
           "boxes_per_img": {"mean": round(float(per.mean()), 2), "median": float(np.median(per)),
                             "p90": float(np.percentile(per, 90)), "frac_ge10": round(float((per >= 10).mean()), 3)},
           "box_h_over_w": {"median": round(float(np.median(asp_a)), 2),
                            "frac_lt1.5 (squat/upper-body/partial)": round(float((asp_a < 1.5).mean()), 3),
                            "frac_ge2.0 (standing full body)": round(float((asp_a >= 2.0).mean()), 3)},
           "frac_boxes_touching_edge": round(edge / max(len(asp), 1), 3),
           "frac_boxes_h_ge_60pct_img (close-up)": round(closeup / max(len(asp), 1), 3),
           "img_aspect": {"4:3(1.30-1.36)": round(float(np.mean([(1.30 <= a <= 1.36) for a in img_ar])), 3),
                          "16:9(1.74-1.80)": round(float(np.mean([(1.74 <= a <= 1.80) for a in img_ar])), 3),
                          "square(0.95-1.05)": round(float(np.mean([(0.95 <= a <= 1.05) for a in img_ar])), 3),
                          "portrait(<0.95)": round(float(np.mean([a < 0.95 for a in img_ar])), 3)},
           "img_maxside_median": float(np.median(img_res)),
           "size_bins_by_height": {}}
    for k in FRAMES:
        h = np.array(hs[k])
        res["size_bins_by_height"][k] = {name: round(float(((h >= lo) & (h < hi)).mean()), 3) for name, lo, hi in BINS}
        res["size_bins_by_height"][k]["frac_lt8px"] = round(float((h < 8).mean()), 3)
    dom = Counter(domain_of(g) for g in groups)
    res["domain_guess_by_group"] = {k: round(v / max(len(groups), 1), 3) for k, v in dom.most_common()}
    return res


report = {}
for split in ("train", "valid", "test"):
    paths = sorted((root / split / "images").glob("*.jpg"))
    report[split] = stats_for(paths)
    print(split, "done", len(paths), flush=True)
cp = [root / sp / "images" / n for n in sorted(clean) for sp in ("valid", "test") if (root / sp / "images" / n).exists()]
report["clean_unseen_509"] = stats_for(cp)

# examples of group ids per domain (for a sanity look)
ex = defaultdict(list)
for g in sorted({r["group_id"] for r in rows}):
    d = domain_of(g)
    if len(ex[d]) < 6:
        ex[d].append(g[:70])
report["domain_examples"] = ex
json.dump(report, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(report, ensure_ascii=False, indent=1))
