"""Training / validation data for rc_detector v2 (package built by tools/prepare_coco_person.py).

Train sample = one 4:3 canvas [H, W] built by mosaic (4 images) or a single image with random scale/translate
(or a close-up zoom crop), then flip, HSV/contrast, blur/noise/JPEG degradation and CoarseDropout occlusion.
GT boxes (and optional KD teacher boxes with scores) go through exactly the same geometric transforms.
Validation = rc_car_v2 letterbox (preprocess.letterbox), boxes kept in source px.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .preprocess import PAD_VALUE, letterbox, read_bgr


# ---- index ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Entry:
    img: str            # path relative to the data root
    w: int
    h: int
    src: str            # v1_train | v1_valid | coco | coco_neg | ...
    group: str


def label_path(root: Path, img_rel: str) -> Path:
    p = Path(img_rel)
    return root / p.parent.parent / "labels" / (p.stem + ".txt")


def load_index(root: Path) -> list[Entry]:
    """index.json from the packer; falls back to scanning */{train,valid}/images (sizes read from headers)."""
    idx = root / "index.json"
    if idx.exists():
        return [Entry(r["img"], r["w"], r["h"], r["src"], r.get("group", r["img"])) for r in json.loads(idx.read_text(encoding="utf-8"))]
    from PIL import Image
    out = []
    for p in sorted(root.glob("*/*/images/*.jpg")):
        src_name, split = p.parent.parent.parent.name, p.parent.parent.name
        src = f"v1_{split}" if src_name == "v1_grouped" else ("coco" if src_name.startswith("coco") else f"{src_name}_{split}")
        with Image.open(p) as im:
            w, h = im.size
        out.append(Entry(p.relative_to(root).as_posix(), w, h, src, p.name))
    return out


def read_labels(root: Path, e: Entry, w: int, h: int) -> np.ndarray:
    """YOLO txt -> [G, 4] xyxy px of an image of size (w, h)."""
    lp = label_path(root, e.img)
    out = []
    if lp.exists():
        for line in lp.read_text().splitlines():
            t = line.split()
            if len(t) >= 5:
                cx, cy, bw, bh = (float(v) for v in t[1:5])
                out.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return np.asarray(out, np.float32).reshape(-1, 4)


def preload_labels(root: Path, entries: list[Entry], workers: int = 8) -> list[np.ndarray]:
    """all label files once -> [G, 4] normalised xyxy per entry (no per-sample file I/O during training)."""
    from concurrent.futures import ThreadPoolExecutor
    def one(e: Entry) -> np.ndarray:
        return read_labels(root, e, 1, 1)
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(one, entries))


def build_jpeg_cache(root: Path, entries: list[Entry], w: int, h: int, cache_dir: Path, workers: int = 4) -> dict:
    """Every training image decoded once, resized to fit (w, h) (letterbox scale, INTER_AREA) and re-encoded as
    JPEG q95 into one binary file -> per-sample decode of a ~320 px JPEG instead of a 640 px one + file opens.
    Reused across runs with the same input size (key = size + image list)."""
    import hashlib
    from concurrent.futures import ThreadPoolExecutor
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.md5(("\n".join(e.img for e in entries) + f"{w}x{h}").encode()).hexdigest()[:12]
    bin_p, meta_p = cache_dir / f"img_{w}x{h}_{key}.bin", cache_dir / f"img_{w}x{h}_{key}.json"
    if bin_p.exists() and meta_p.exists():
        return {"bin": str(bin_p), **json.loads(meta_p.read_text())}

    def enc(e: Entry) -> bytes:
        img = read_bgr(str(root / e.img), _reduce_for(e, max(w, h)))
        h0, w0 = img.shape[:2]
        s = min(w / w0, h / h0)
        nw, nh = max(1, round(w0 * s)), max(1, round(h0 * s))
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()

    offs, lens = [], []
    tmp = bin_p.with_suffix(".part")
    with open(tmp, "wb") as f, ThreadPoolExecutor(workers) as ex:
        pos = 0
        for b in ex.map(enc, entries, chunksize=64):
            offs.append(pos); lens.append(len(b)); f.write(b); pos += len(b)
    tmp.replace(bin_p)
    meta = {"offsets": offs, "lengths": lens}
    meta_p.write_text(json.dumps(meta))
    return {"bin": str(bin_p), **meta}


def _reduce_for(e: Entry, need_long: float) -> int:
    """largest JPEG DCT downscale (1/2/4/8) that still decodes >= need_long px on the long side."""
    r = 1
    while r < 8 and max(e.w, e.h) / (r * 2) >= need_long:
        r *= 2
    return r


# ---- geometric helpers ----------------------------------------------------------------------------------
def _affine_boxes(b: np.ndarray, s: float, tx: float, ty: float) -> np.ndarray:
    """x' = s*x + tx (no rotation/shear -> exact for boxes).  b [K, >=4]; extra columns pass through."""
    o = b.copy()
    o[:, [0, 2]] = b[:, [0, 2]] * s + tx
    o[:, [1, 3]] = b[:, [1, 3]] * s + ty
    return o


def _clip_filter(b: np.ndarray, w: int, h: int, min_px: float, min_vis: float = 0.25) -> np.ndarray:
    """clip to the canvas; keep boxes with >= min_vis of their area visible (or tall partial people) and >= min_px."""
    if not len(b):
        return b
    area0 = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    c = b.copy()
    c[:, [0, 2]] = c[:, [0, 2]].clip(0, w)
    c[:, [1, 3]] = c[:, [1, 3]].clip(0, h)
    bw, bh = c[:, 2] - c[:, 0], c[:, 3] - c[:, 1]
    vis = bw * bh / np.maximum(area0, 1e-6)
    keep = (bw >= min_px) & (bh >= min_px) & ((vis >= min_vis) | (bh >= 0.4 * h))
    return c[keep]


# ---- dataset ----------------------------------------------------------------------------------------------
class TrainDataset(Dataset):
    """items: list of Entry indices for this epoch (set by the trainer); returns (img uint8 [H,W,3] BGR, gt [G,4], kd [K,5])."""

    def __init__(self, root: Path, entries: list[Entry], w: int, h: int, aug: dict[str, Any], min_box: float = 2.0,
                 kd: dict[str, list] | None = None, labels: list[np.ndarray] | None = None, cache: dict | None = None) -> None:
        self.root, self.entries, self.W, self.H, self.aug, self.min_box = root, entries, w, h, aug, min_box
        self.kd = kd
        self.labels = labels                     # preloaded normalised xyxy (None = read files)
        self.cache = cache                       # build_jpeg_cache() result (None = decode originals)
        self._mm: np.memmap | None = None
        self.items: list[int] = list(range(len(entries)))
        self.mosaic_on = True
        self.epoch = 0

    def set_epoch(self, items: list[int], mosaic_on: bool, epoch: int) -> None:
        self.items, self.mosaic_on, self.epoch = items, mosaic_on, epoch

    def __len__(self) -> int:
        return len(self.items)

    def __getstate__(self) -> dict:                 # never pickle the memmap (Windows spawn workers)
        d = dict(self.__dict__); d["_mm"] = None
        return d

    # -- loading
    def _load(self, i: int, need_long: float, original: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        e = self.entries[i]
        if self.cache is not None and not original:
            if self._mm is None:
                self._mm = np.memmap(self.cache["bin"], np.uint8, mode="r")
            o, n = self.cache["offsets"][i], self.cache["lengths"][i]
            img = cv2.imdecode(np.asarray(self._mm[o:o + n]), cv2.IMREAD_COLOR)
        else:
            img = read_bgr(str(self.root / e.img), _reduce_for(e, need_long))
        h, w = img.shape[:2]
        gt = (self.labels[i] * np.array([w, h, w, h], np.float32)) if self.labels is not None else read_labels(self.root, e, w, h)
        kd = np.zeros((0, 5), np.float32)
        if self.kd is not None and e.img in self.kd:
            k = np.asarray(self.kd[e.img], np.float32).reshape(-1, 5)                  # normalized xyxy + score
            kd = k * np.array([w, h, w, h, 1], np.float32)
        return img, gt, kd

    # -- single image: random scale/translate (or close-up zoom crop) in one warp
    def _single(self, i: int, rng: random.Random) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        W, H, A = self.W, self.H, self.aug
        zoom = rng.random() < A["zoom_crop"]
        img, gt, kd = self._load(i, max(W, H) * A["scale"][1], original=zoom)
        h, w = img.shape[:2]
        if len(gt) and zoom:
            big = np.nonzero((gt[:, 3] - gt[:, 1]) >= 8)[0]
            if len(big):
                b = gt[rng.choice(list(big))]
                r = rng.uniform(*A["zoom_ratio"])                        # person height / crop height
                ch = (b[3] - b[1]) / r
                cw = ch * W / H
                cx = (b[0] + b[2]) / 2 + rng.uniform(-0.5, 0.5) * max(cw - (b[2] - b[0]), 0)
                cy = (b[1] + b[3]) / 2 + rng.uniform(-0.5, 0.5) * max(ch - (b[3] - b[1]), 0)
                s = H / ch
                tx, ty = W / 2 - s * cx, H / 2 - s * cy
                return self._warp(img, gt, kd, s, tx, ty)
        s = min(W / w, H / h) * rng.uniform(*A["scale"])
        tx = (W - s * w) / 2 + rng.uniform(-1, 1) * A["translate"] * W
        ty = (H - s * h) / 2 + rng.uniform(-1, 1) * A["translate"] * H
        return self._warp(img, gt, kd, s, tx, ty)

    def _warp(self, img, gt, kd, s, tx, ty):
        M = np.array([[s, 0, tx], [0, s, ty]], np.float32)
        interp = cv2.INTER_AREA if s < 0.5 else cv2.INTER_LINEAR
        out = cv2.warpAffine(img, M, (self.W, self.H), flags=interp, borderValue=(PAD_VALUE,) * 3)
        return out, _affine_boxes(gt, s, tx, ty), _affine_boxes(kd, s, tx, ty)

    # -- mosaic: 4 images fitted to W x H around a random centre of a 2W x 2H canvas, then scale/crop to W x H
    def _mosaic(self, i: int, rng: random.Random) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        W, H, A = self.W, self.H, self.aug
        ids = [i] + [self.items[rng.randrange(len(self.items))] for _ in range(3)]
        xc, yc = int(rng.uniform(0.5, 1.5) * W), int(rng.uniform(0.5, 1.5) * H)
        canvas = np.full((2 * H, 2 * W, 3), PAD_VALUE, np.uint8)
        gts, kds = [], []
        for k, j in enumerate(ids):
            img, gt, kd = self._load(j, max(W, H))
            h0, w0 = img.shape[:2]
            s0 = min(W / w0, H / h0)
            nw, nh = max(1, round(w0 * s0)), max(1, round(h0 * s0))
            img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s0 < 1 else cv2.INTER_LINEAR)
            x1 = xc - nw if k in (0, 2) else xc                         # 0 TL, 1 TR, 2 BL, 3 BR
            y1 = yc - nh if k in (0, 1) else yc
            cx1, cy1, cx2, cy2 = max(x1, 0), max(y1, 0), min(x1 + nw, 2 * W), min(y1 + nh, 2 * H)
            canvas[cy1:cy2, cx1:cx2] = img[cy1 - y1:cy2 - y1, cx1 - x1:cx2 - x1]
            g = _affine_boxes(gt, s0, x1, y1)
            q = _affine_boxes(kd, s0, x1, y1)
            # restrict to the pasted tile area
            gts.append(_clip_tile(g, cx1, cy1, cx2, cy2)); kds.append(_clip_tile(q, cx1, cy1, cx2, cy2))
        s = rng.uniform(*A["scale"])
        tx = W / 2 - s * W + rng.uniform(-1, 1) * A["translate"] * W
        ty = H / 2 - s * H + rng.uniform(-1, 1) * A["translate"] * H
        return self._warp(canvas, np.concatenate(gts), np.concatenate(kds), s, tx, ty)

    def __getitem__(self, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rng = random.Random((torch.initial_seed() * 1_000_003 + self.epoch * 104_729 + n * 7919) % 2**63)
        i = self.items[n]
        A = self.aug
        if self.mosaic_on and rng.random() < A["mosaic"]:
            img, gt, kd = self._mosaic(i, rng)
        else:
            img, gt, kd = self._single(i, rng)
        if rng.random() < A["flip"]:
            img = img[:, ::-1]
            for b in (gt, kd):
                if len(b):
                    b[:, [0, 2]] = self.W - b[:, [2, 0]]
        gt = _clip_filter(gt, self.W, self.H, self.min_box)
        kd = _clip_filter(kd, self.W, self.H, self.min_box)
        img = photometric(np.ascontiguousarray(img), A, rng)
        img = coarse_dropout(img, gt, A, rng)
        return img, gt.astype(np.float32), kd.astype(np.float32)


def _clip_tile(b: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    if not len(b):
        return b
    c = b.copy()
    c[:, [0, 2]] = c[:, [0, 2]].clip(x1, x2)
    c[:, [1, 3]] = c[:, [1, 3]].clip(y1, y2)
    return c[(c[:, 2] - c[:, 0] > 1) & (c[:, 3] - c[:, 1] > 1)]


# ---- photometric / occlusion --------------------------------------------------------------------------------
def photometric(img: np.ndarray, A: dict[str, Any], rng: random.Random) -> np.ndarray:
    hg, sg, vg = A["hsv"]
    if hg or sg or vg:
        r = [rng.uniform(-1, 1) * g + 1 for g in (hg, sg, vg)]
        hue, sat, val = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
        x = np.arange(256, dtype=np.float32)
        lut_h = ((x * r[0]) % 180).astype(np.uint8)
        lut_s = np.clip(x * r[1], 0, 255).astype(np.uint8)
        lut_v = np.clip(x * r[2], 0, 255).astype(np.uint8)
        img = cv2.cvtColor(cv2.merge((cv2.LUT(hue, lut_h), cv2.LUT(sat, lut_s), cv2.LUT(val, lut_v))), cv2.COLOR_HSV2BGR)
    if A["contrast"] and rng.random() < 0.5:
        c = 1 + rng.uniform(-1, 1) * A["contrast"]
        m = float(img.mean())
        img = cv2.convertScaleAbs(img, alpha=c, beta=m * (1 - c))
    if rng.random() < A["blur"]:
        if rng.random() < 0.5:
            k = rng.choice((3, 5))
            img = cv2.GaussianBlur(img, (k, k), 0)
        else:                                                       # motion blur (moving car)
            k = rng.choice((5, 7, 9))
            ker = np.zeros((k, k), np.float32)
            ker[k // 2] = 1.0 / k
            M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1.0)
            ker = cv2.warpAffine(ker, M, (k, k))
            img = cv2.filter2D(img, -1, ker / max(ker.sum(), 1e-6))
    if rng.random() < A["noise"]:
        sigma = rng.uniform(3, 12)
        n = np.random.default_rng(rng.randrange(2**31)).normal(0, sigma, img.shape).astype(np.float32)
        img = np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)
    if rng.random() < A["jpeg"]:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(*A["jpeg_q"]))])
        if ok:
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img


def coarse_dropout(img: np.ndarray, gt: np.ndarray, A: dict[str, Any], rng: random.Random) -> np.ndarray:
    """1-3 rectangles (gray or noise).  A hole that would cover >= 70% of any person box is skipped
    (the label would become wrong); partial occlusion of people is the point."""
    if rng.random() >= A["dropout"]:
        return img
    H, W = img.shape[:2]
    for _ in range(rng.randint(*A["dropout_holes"])):
        hw, hh = int(rng.uniform(*A["dropout_size"]) * W), int(rng.uniform(*A["dropout_size"]) * H)
        x1, y1 = rng.randrange(0, max(W - hw, 1)), rng.randrange(0, max(H - hh, 1))
        if len(gt):
            ix = np.clip(np.minimum(gt[:, 2], x1 + hw) - np.maximum(gt[:, 0], x1), 0, None)
            iy = np.clip(np.minimum(gt[:, 3], y1 + hh) - np.maximum(gt[:, 1], y1), 0, None)
            area = np.maximum((gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1]), 1e-6)
            if ((ix * iy) / area).max() >= 0.7:
                continue
        if rng.random() < 0.5:
            img[y1:y1 + hh, x1:x1 + hw] = PAD_VALUE
        else:
            img[y1:y1 + hh, x1:x1 + hw] = np.random.default_rng(rng.randrange(2**31)).integers(0, 256, (hh, hw, 3), dtype=np.uint8)
    return img


def collate_train(batch: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> dict[str, torch.Tensor]:
    """-> images uint8 [B,3,H,W] RGB, gt [B,M,4] + gt_mask [B,M], kd [B,K,5] + kd_mask [B,K]."""
    imgs = torch.from_numpy(np.stack([b[0][:, :, ::-1].transpose(2, 0, 1) for b in batch]).copy())   # [B,3,H,W]
    def pad(xs: list[np.ndarray], d: int) -> tuple[torch.Tensor, torch.Tensor]:
        m = max(1, max(len(x) for x in xs))
        out = torch.zeros(len(xs), m, d)
        mask = torch.zeros(len(xs), m, dtype=torch.bool)
        for i, x in enumerate(xs):
            if len(x):
                out[i, :len(x)] = torch.from_numpy(x[:, :d])
                mask[i, :len(x)] = True
        return out, mask
    gt, gm = pad([b[1] for b in batch], 4)
    kd, km = pad([b[2] for b in batch], 5)
    return {"images": imgs, "gt": gt, "gt_mask": gm, "kd": kd, "kd_mask": km}


def epoch_items(entries: list[Entry], coco_ratio: float, neg_ratio: float, n_total: int, rng: random.Random) -> list[int]:
    """all v1 train images once + COCO draws so that COCO is coco_ratio of the epoch (neg_ratio of those negatives)."""
    v1 = [i for i, e in enumerate(entries) if e.src == "v1_train"]
    pos = [i for i, e in enumerate(entries) if e.src == "coco"]
    neg = [i for i, e in enumerate(entries) if e.src == "coco_neg"]
    n_coco = int(round(len(v1) * coco_ratio / max(1 - coco_ratio, 1e-6))) if (pos or neg) and coco_ratio > 0 else 0
    if n_total:
        n_coco = int(round(n_total * coco_ratio)) if (pos or neg) else 0
        v1 = [v1[rng.randrange(len(v1))] for _ in range(n_total - n_coco)] if len(v1) < n_total - n_coco else rng.sample(v1, n_total - n_coco)
    n_neg = int(round(n_coco * neg_ratio)) if neg else 0
    items = list(v1)
    items += [pos[rng.randrange(len(pos))] for _ in range(n_coco - n_neg)] if pos else []
    items += [neg[rng.randrange(len(neg))] for _ in range(n_neg)]
    rng.shuffle(items)
    return items


def mix_items(entries: list[Entry], mix: dict[str, float], n_total: int, rng: random.Random) -> list[int]:
    """data.mix: n_total draws, `share` of them from each source.  Shares of sources that have no images are spread over
    the rest (e.g. no person-free frames yet).  A source smaller than its quota is repeated evenly, not at random."""
    pools = {s: [i for i, e in enumerate(entries) if e.src == s] for s in mix}
    have = {s: float(r) for s, r in mix.items() if pools[s] and r > 0}
    if not have or n_total <= 0:
        raise ValueError(f"data.mix needs data.samples_per_epoch > 0 and images for at least one of {sorted(mix)}")
    total = sum(have.values())
    items: list[int] = []
    for s, r in have.items():
        k, pool = round(n_total * r / total), pools[s]
        items += pool * (k // len(pool)) + rng.sample(pool, k % len(pool))
    rng.shuffle(items)
    return items


class ValDataset(Dataset):
    """rc_car_v2 letterbox (cv2 INTER_LINEAR, pad 114) -> (img uint8 [H,W,3] BGR, gt source px [G,4], letterbox, src size)."""

    def __init__(self, root: Path, entries: list[Entry], w: int, h: int, stretch: bool = False) -> None:
        self.root, self.entries, self.W, self.H, self.stretch = root, entries, w, h, stretch

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, i: int):
        e = self.entries[i]
        bgr = read_bgr(str(self.root / e.img))
        h0, w0 = bgr.shape[:2]
        canvas, lb = letterbox(bgr, self.W, self.H, self.stretch)
        return canvas, read_labels(self.root, e, w0, h0), lb, (w0, h0)


def collate_val(batch):
    imgs = torch.from_numpy(np.stack([b[0][:, :, ::-1].transpose(2, 0, 1) for b in batch]).copy())   # [B,3,H,W] uint8 RGB
    return imgs, [b[1] for b in batch], [b[2] for b in batch], [b[3] for b in batch]


def seed_worker(worker_id: int) -> None:
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)
    cv2.setNumThreads(0)


def steps_per_epoch(n_items: int, batch: int) -> int:
    return max(1, math.floor(n_items / batch))


class ValCache:
    """validation canvases decoded + letterboxed once (uint8 [N,3,H,W] RGB) with GT and mappings kept in memory."""

    def __init__(self, root: Path, entries: list[Entry], w: int, h: int, workers: int = 4) -> None:
        from concurrent.futures import ThreadPoolExecutor
        ds = ValDataset(root, entries, w, h)
        with ThreadPoolExecutor(workers) as ex:
            items = list(ex.map(ds.__getitem__, range(len(ds))))
        self.images = torch.from_numpy(np.stack([c[:, :, ::-1].transpose(2, 0, 1) for c, *_ in items]).copy())  # [N,3,H,W]
        self.gts = [g for _, g, _, _ in items]
        self.lbs = [lb for _, _, lb, _ in items]
        self.sizes = [sz for *_, sz in items]
