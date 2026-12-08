"""Build the rc_detector v2 training package: v1_grouped (640 px) + an auto-selected COCO person subset -> one zip.

Run locally once, then upload <work>/rc_v2_data.zip (and rc_v2_code.zip from tools/pack_code.py) to
Google Drive  MyDrive/rc_v2/ .  Re-running is safe: downloads are cached and finished steps are skipped.

  python -s tools/prepare_coco_person.py                     # full build (defaults below, ~3.5 GB zip)
  python -s tools/prepare_coco_person.py --positives 200 --negatives 20 --val-limit 50 --v1-limit 100 --work D:/tmp/rc_small   # quick test

What it does
  1. downloads COCO 2017 annotations (241 MB) and reads instances_train2017 / instances_val2017
  2. selects COCO train images with people, by quota (RESEARCH_SPEC §10, Q3/Q6):
       closeup     a person >= 60% of image height                   (default 30%)
       upper_trunc a visible person (h >= 20% img) with h/w < 1.5 or touching an edge   (25%)
       indoor      an indoor object in the scene (bed, couch, tv, dining table, ...)   (20%)
       general     everything else, outdoor scenes first                               (25%)
     skipped: images with an iscrowd person region (unlabeled people) and > 15 people (v1 already has
     plenty of tiny crowds).  Plus --negatives person-free images (half indoor) as hard negatives.
  3. downloads only the selected images (images.cocodataset.org, parallel, resumable)
  4. contamination check: 16x16 gray signature (+h-flip), L1 < 8 (same rule as find_teacher_overlap.py):
       COCO train subset vs v1_grouped valid+test  -> dropped
       COCO val E3 set   vs v1_grouped train       -> dropped (keeps E3 honest)
  5. writes the package
       rc_v2_data/v1_grouped/{train,valid}/{images,labels}   long side <= 640 (INTER_AREA, q95) = Pi camera scale
       rc_v2_data/coco_person/train/{images,labels}          YOLO txt, class 0; negatives have empty txt
       rc_v2_data/groups.csv  rc_v2_data/index.json  rc_v2_data/data_info.json
       coco_val_person/{images,labels,meta.json}             E3 eval set (local only, not zipped)
     v1_grouped/test is NOT packed (final evaluation happens locally, once); --include-test overrides.
  6. zips rc_v2_data/ (stored, no recompression) -> <work>/rc_v2_data.zip
Licenses: COCO annotations CC BY 4.0; images keep their Flickr licenses (research use).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import sys
import time
import urllib.request
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

V1_ROOT = Path(os.environ.get("RC_V1_ROOT", r"C:/Users/Parkj/Desktop/folder/2026_01/deeplearning/01_model/data/processed/v1_grouped"))
WORK = Path(os.environ.get("RC_V2_BUILD", r"C:/Users/Parkj/Desktop/folder/2026_01/deeplearning/01_model/data/processed/rc_v2_build"))
ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
IMG_URL = "http://images.cocodataset.org/{split}/{file}"
UA = {"User-Agent": "rc-v2-dataset-builder/1.0"}
INDOOR = {"bed", "couch", "tv", "dining table", "refrigerator", "oven", "microwave", "sink", "toilet", "laptop",
          "keyboard", "book", "toaster"}
OUTDOOR = {"car", "bus", "truck", "bicycle", "motorcycle", "traffic light", "stop sign", "fire hydrant", "parking meter",
           "bench", "train", "boat", "airplane", "horse", "cow", "sheep", "kite", "skis", "snowboard", "surfboard",
           "skateboard", "sports ball"}
LONG = 640


def log(*a: object) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---- 1. annotations -----------------------------------------------------------------------------------
def download(url: str, dst: Path, retries: int = 4) -> bool:
    if dst.exists() and dst.stat().st_size > 0:
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    for i in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            tmp.replace(dst)
            return True
        except Exception as e:  # noqa: BLE001 - network: retry then report
            if i == retries - 1:
                log(f"  download failed {url}: {e}")
            time.sleep(1.5 * (i + 1))
    return False


def load_annotations(cache: Path) -> tuple[dict, dict]:
    ann_dir = cache / "annotations"
    need = [ann_dir / "instances_train2017.json", ann_dir / "instances_val2017.json"]
    if not all(p.exists() for p in need):
        z = cache / "annotations_trainval2017.zip"
        log("downloading COCO annotations (241 MB) ...")
        if not download(ANN_URL, z):
            raise SystemExit("could not download COCO annotations")
        with zipfile.ZipFile(z) as zf:
            for p in need:
                zf.extract(f"annotations/{p.name}", cache)
    log("reading annotations ...")
    return tuple(json.loads(p.read_text(encoding="utf-8")) for p in need)  # type: ignore[return-value]


# ---- 2. selection -------------------------------------------------------------------------------------
def image_table(coco: dict) -> dict[int, dict]:
    """image id -> {file, w, h, persons [[x,y,w,h]], crowd [[x,y,w,h]], cats set, flags}"""
    names = {c["id"]: c["name"] for c in coco["categories"]}
    tab = {im["id"]: {"file": im["file_name"], "w": im["width"], "h": im["height"], "persons": [], "crowd": [], "cats": set()}
           for im in coco["images"]}
    for a in coco["annotations"]:
        t = tab[a["image_id"]]
        n = names[a["category_id"]]
        t["cats"].add(n)
        if n == "person":
            (t["crowd"] if a.get("iscrowd") else t["persons"]).append(a["bbox"])
    for t in tab.values():
        w, h = t["w"], t["h"]
        b = np.asarray(t["persons"], np.float32).reshape(-1, 4)
        bh, bw = b[:, 3], b[:, 2]
        edge = (b[:, 0] <= 0.01 * w) | (b[:, 1] <= 0.01 * h) | (b[:, 0] + bw >= 0.99 * w) | (b[:, 1] + bh >= 0.99 * h)
        vis = bh >= 0.2 * h
        t["closeup"] = bool((bh >= 0.6 * h).any())
        t["upper_trunc"] = bool((vis & ((bh / np.maximum(bw, 1e-6) < 1.5) | edge)).any())
        t["indoor"] = bool(t["cats"] & INDOOR)
        t["outdoor"] = bool(t["cats"] & OUTDOOR) and not t["indoor"]
    return tab


def select(tab: dict[int, dict], n_pos: int, n_neg: int, quotas: dict[str, float], seed: int) -> tuple[list[int], list[int], Counter]:
    rng = random.Random(seed)
    pos = [i for i, t in tab.items() if t["persons"] and not t["crowd"] and len(t["persons"]) <= 15]
    chosen: list[int] = []
    taken: set[int] = set()
    why: Counter = Counter()
    pools = {
        "closeup": [i for i in pos if tab[i]["closeup"]],
        "upper_trunc": [i for i in pos if tab[i]["upper_trunc"]],
        "indoor": [i for i in pos if tab[i]["indoor"]],
        "general": sorted(pos, key=lambda i: not tab[i]["outdoor"]),   # outdoor scenes first, then the rest
    }
    carry = 0
    for name, frac in quotas.items():
        want = int(round(frac * n_pos)) + carry
        pool = [i for i in pools[name] if i not in taken]
        if name != "general":
            rng.shuffle(pool)
        else:   # keep outdoor-first order but shuffle within the two blocks
            od = [i for i in pool if tab[i]["outdoor"]]; rest = [i for i in pool if not tab[i]["outdoor"]]
            rng.shuffle(od); rng.shuffle(rest); pool = od + rest
        got = pool[:want]
        carry = want - len(got)
        chosen += got; taken.update(got); why[name] += len(got)
    negs = [i for i, t in tab.items() if not t["persons"] and not t["crowd"]]
    neg_in = [i for i in negs if tab[i]["indoor"]]; neg_out = [i for i in negs if not tab[i]["indoor"]]
    rng.shuffle(neg_in); rng.shuffle(neg_out)
    neg = neg_in[: n_neg // 2] + neg_out[: n_neg - min(len(neg_in), n_neg // 2)]
    why["negative"] = len(neg)
    return chosen, neg, why


# ---- 4. contamination ---------------------------------------------------------------------------------
def signature(path: Path) -> np.ndarray:
    g = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
    return cv2.resize(g, (16, 16), interpolation=cv2.INTER_LINEAR).astype(np.float32).ravel()   # [256]


def signatures(paths: list[Path], workers: int) -> np.ndarray:
    with ThreadPoolExecutor(workers) as ex:
        return np.stack(list(ex.map(signature, paths))) if paths else np.zeros((0, 256), np.float32)   # [N,256]


def near_duplicates(query: np.ndarray, ref: np.ndarray, thr: float = 8.0) -> np.ndarray:
    """query [Nq,256] vs ref [Nr,256] (and ref h-flipped) -> [Nq] bool (min mean L1 < thr)."""
    if not len(query) or not len(ref):
        return np.zeros(len(query), bool)
    reff = ref.reshape(-1, 16, 16)[:, :, ::-1].reshape(len(ref), -1)
    best = np.full(len(query), 1e9, np.float32)
    for i in range(0, len(query), 256):
        q = query[i:i + 256]
        for r in (ref, reff):
            for j in range(0, len(r), 2048):
                d = np.abs(q[:, None, :] - r[None, j:j + 2048]).mean(-1)                         # [256, 2048]
                best[i:i + 256] = np.minimum(best[i:i + 256], d.min(1))
    return best < thr


# ---- 5. writing ---------------------------------------------------------------------------------------
def yolo_lines(boxes_xywh: list, w: int, h: int) -> str:
    out = []
    for x, y, bw, bh in boxes_xywh:
        x1, y1, x2, y2 = max(0.0, x), max(0.0, y), min(float(w), x + bw), min(float(h), y + bh)
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        out.append(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    return "\n".join(out) + ("\n" if out else "")


def put_image(src: Path, dst: Path, long: int = LONG) -> tuple[int, int]:
    """copy src -> dst; re-encode (INTER_AREA, q95) only if the long side > long.  returns (w, h) written."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    im = cv2.imdecode(np.fromfile(str(src), np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if im is None:
        raise ValueError(f"unreadable image {src}")
    h, w = im.shape[:2]
    if max(w, h) <= long:
        if not dst.exists():
            shutil.copyfile(src, dst)
        return w, h
    s = long / max(w, h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    if not dst.exists():
        ok, buf = cv2.imencode(".jpg", cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise ValueError(f"encode failed {src}")
        buf.tofile(str(dst))
    return nw, nh


def pack_v1(out: Path, splits: list[str], workers: int, limit: int = 0) -> tuple[list[dict], list[tuple[str, str, str]]]:
    man = V1_ROOT / "reports" / "split_manifest.csv"
    with open(man, encoding="utf-8-sig") as f:
        g = {Path(r["output_image"].replace("\\", "/")).name: r["group_id"] for r in csv.DictReader(f)}
    index, groups = [], []
    for sp in splits:
        imgs = sorted((V1_ROOT / sp / "images").glob("*.jpg"))[: limit or None]
        log(f"packing v1_grouped/{sp}: {len(imgs)} images (long side <= {LONG}) ...")

        def one(p: Path) -> dict:
            rel = f"v1_grouped/{sp}/images/{p.name}"
            w, h = put_image(p, out / rel)
            lab_src = V1_ROOT / sp / "labels" / (p.stem + ".txt")
            lab_dst = out / f"v1_grouped/{sp}/labels/{p.stem}.txt"
            lab_dst.parent.mkdir(parents=True, exist_ok=True)
            txt = lab_src.read_text() if lab_src.exists() else ""
            lab_dst.write_text(txt)
            return {"img": rel, "w": w, "h": h, "n": sum(1 for ln in txt.splitlines() if ln.strip()),
                    "group": g.get(p.name, p.name), "src": f"v1_{sp}"}

        with ThreadPoolExecutor(workers) as ex:
            rows = list(ex.map(one, imgs))
        index += rows
        groups += [(Path(r["img"]).name, r["group"], sp) for r in rows]
    return index, groups


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, default=WORK)
    ap.add_argument("--cache", type=Path, default=None, help="download cache (default <work>/cache)")
    ap.add_argument("--v1-limit", type=int, default=0, help="pack only the first N images per v1 split (testing)")
    ap.add_argument("--positives", type=int, default=15000)
    ap.add_argument("--negatives", type=int, default=1500)
    ap.add_argument("--quotas", default="closeup=0.30,upper_trunc=0.25,indoor=0.20,general=0.25")
    ap.add_argument("--val-limit", type=int, default=0, help="cap the E3 COCO val set (0 = all person images)")
    ap.add_argument("--include-test", action="store_true", help="also pack v1_grouped/test (normally kept local)")
    ap.add_argument("--no-zip", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    cache, out = (a.cache or a.work / "cache"), a.work / "rc_v2_data"
    quotas = {k: float(v) for k, v in (kv.split("=") for kv in a.quotas.split(","))}
    if abs(sum(quotas.values()) - 1) > 1e-6 or list(quotas)[-1] != "general":
        raise SystemExit("--quotas must sum to 1 and end with general")

    train_js, val_js = load_annotations(cache)
    tab = image_table(train_js); del train_js
    pos, neg, why = select(tab, a.positives, a.negatives, quotas, a.seed)
    log(f"selected COCO train: {dict(why)}")

    # 3. download selected train images + E3 val person images
    vtab = image_table(val_js); del val_js
    val_ids = sorted(i for i, t in vtab.items() if t["persons"])
    if a.val_limit:
        val_ids = val_ids[: a.val_limit]
    jobs = [(IMG_URL.format(split="train2017", file=tab[i]["file"]), cache / "train2017" / tab[i]["file"]) for i in pos + neg]
    jobs += [(IMG_URL.format(split="val2017", file=vtab[i]["file"]), cache / "val2017" / vtab[i]["file"]) for i in val_ids]
    todo = [j for j in jobs if not j[1].exists()]
    log(f"downloading {len(todo)} images ({len(jobs) - len(todo)} cached) ...")
    done = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for ok in ex.map(lambda j: download(*j), todo):
            done += 1
            if done % 1000 == 0:
                log(f"  {done}/{len(todo)}")
    have = lambda split, t: (cache / split / t["file"]).exists()  # noqa: E731
    pos = [i for i in pos if have("train2017", tab[i])]; neg = [i for i in neg if have("train2017", tab[i])]
    val_ids = [i for i in val_ids if have("val2017", vtab[i])]

    # 4. contamination
    log("contamination check (16x16 gray signature) ...")
    v1_eval = sorted((V1_ROOT / "valid" / "images").glob("*.jpg")) + sorted((V1_ROOT / "test" / "images").glob("*.jpg"))
    s_eval = signatures(v1_eval, a.workers)
    sel = pos + neg
    dup = near_duplicates(signatures([cache / "train2017" / tab[i]["file"] for i in sel], a.workers), s_eval)
    drop = {i for i, d in zip(sel, dup) if d}
    pos = [i for i in pos if i not in drop]; neg = [i for i in neg if i not in drop]
    s_v1train = signatures(sorted((V1_ROOT / "train" / "images").glob("*.jpg")), a.workers)
    vdup = near_duplicates(signatures([cache / "val2017" / vtab[i]["file"] for i in val_ids], a.workers), s_v1train)
    val_drop = sum(vdup)
    val_ids = [i for i, d in zip(val_ids, vdup) if not d]
    log(f"  dropped {len(drop)} COCO train (match v1 valid/test), {val_drop} COCO val (match v1 train)")

    # 5. package
    splits = ["train", "valid"] + (["test"] if a.include_test else [])
    index, groups = pack_v1(out, splits, a.workers, a.v1_limit)
    log(f"writing coco_person/train: {len(pos)} positives + {len(neg)} negatives ...")

    def coco_one(i: int) -> dict:
        t = tab[i]
        rel = f"coco_person/train/images/coco_{i:012d}.jpg"
        w, h = put_image(cache / "train2017" / t["file"], out / rel)
        s = w / t["w"]
        lab = out / f"coco_person/train/labels/coco_{i:012d}.txt"
        lab.parent.mkdir(parents=True, exist_ok=True)
        lab.write_text(yolo_lines([[v * s for v in b] for b in t["persons"]], w, h))
        return {"img": rel, "w": w, "h": h, "n": len(t["persons"]), "group": f"coco_{i}", "src": "coco_neg" if not t["persons"] else "coco",
                **{k: t[k] for k in ("closeup", "upper_trunc", "indoor", "outdoor")}}

    with ThreadPoolExecutor(a.workers) as ex:
        coco_rows = list(ex.map(coco_one, pos + neg))
    index += coco_rows
    groups += [(Path(r["img"]).name, r["group"], "train") for r in coco_rows]
    with open(out / "groups.csv", "w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f); wr.writerow(["name", "group", "split"]); wr.writerows(groups)
    (out / "index.json").write_text(json.dumps(index), encoding="utf-8")
    info = {"built": time.strftime("%Y-%m-%d %H:%M"), "long_side": LONG, "seed": a.seed, "quotas": quotas,
            "coco_selected": dict(why), "coco_dropped_contamination": len(drop), "coco_pos": len(pos), "coco_neg": len(neg),
            "v1_splits": splits, "counts": dict(Counter(r["src"] for r in index)),
            "license": "COCO annotations CC BY 4.0; images under their Flickr licenses"}
    (out / "data_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")

    # E3 set (original COCO val images; crowd regions kept as ignore boxes)
    vroot = a.work / "coco_val_person"
    log(f"writing E3 coco_val_person: {len(val_ids)} images ...")
    meta = {}
    for i in val_ids:
        t = vtab[i]
        stem = f"coco_val_{i:012d}"
        put_image(cache / "val2017" / t["file"], vroot / "images" / f"{stem}.jpg", long=10 ** 6)
        (vroot / "labels").mkdir(parents=True, exist_ok=True)
        (vroot / "labels" / f"{stem}.txt").write_text(yolo_lines(t["persons"], t["w"], t["h"]))
        meta[stem] = {"indoor": t["indoor"], "crowd": [[(x + bw / 2) / t["w"], (y + bh / 2) / t["h"], bw / t["w"], bh / t["h"]]
                                                       for x, y, bw, bh in t["crowd"]]}
    (vroot / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    # 6. zip
    if not a.no_zip:
        z = a.work / "rc_v2_data.zip"
        log(f"zipping -> {z} ...")
        files = sorted(p for p in out.rglob("*") if p.is_file())
        with zipfile.ZipFile(z, "w", zipfile.ZIP_STORED, allowZip64=True) as zf:
            for p in files:
                zf.write(p, p.relative_to(a.work).as_posix())
        log(f"zip {z.stat().st_size / 2**30:.2f} GB, {len(files)} files")
    log(f"done in {(time.time() - t0) / 60:.1f} min. counts: {info['counts']}")
    print(f"\nNEXT: upload {a.work / 'rc_v2_data.zip'} to Google Drive  MyDrive/rc_v2/rc_v2_data.zip")


if __name__ == "__main__":
    sys.exit(main())
