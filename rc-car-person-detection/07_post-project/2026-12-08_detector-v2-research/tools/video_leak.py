"""Check whether frames of the same video/source land in different splits (scene leakage beyond exact-image grouping)."""
import csv, re, sys
from collections import defaultdict
rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8-sig")))
VOC = re.compile(r"^(19|20)\d{2}_\d{6}")
def video_key(g):
    g = g.lower()
    if VOC.match(g): return None                       # independent photos
    # strip a trailing frame index like '-13_jpg', '_0042_jpg', '-frame12_jpg'
    k = re.sub(r"([-_ ]?(frame|img|image)?[-_ ]?\d{1,6})(_jpe?g|_png)?$", "", g)
    return k if k != g else None                        # only keys that actually had a frame index
splits_by_key, imgs_by_key = defaultdict(set), defaultdict(lambda: defaultdict(int))
for r in rows:
    k = video_key(r["group_id"])
    if k: splits_by_key[k].add(r["new_split"]); imgs_by_key[k][r["new_split"]] += 1
multi = {k: v for k, v in splits_by_key.items() if len(v) > 1}
tot = {s: sum(1 for r in rows if r["new_split"] == s) for s in ("train", "valid", "test")}
print("sequence-like keys:", len(splits_by_key), "| spanning >1 split:", len(multi))
for s in ("valid", "test"):
    n = sum(imgs_by_key[k][s] for k in multi if "train" in splits_by_key[k])
    print(f"{s}: images whose video/sequence also has frames in train = {n} / {tot[s]} ({100*n/tot[s]:.1f}%)")
for k in sorted(multi, key=lambda k: -sum(imgs_by_key[k].values()))[:8]:
    print("  ", k[:60], dict(imgs_by_key[k]))
