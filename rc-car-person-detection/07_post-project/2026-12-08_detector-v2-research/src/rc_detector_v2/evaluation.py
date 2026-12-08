"""Group-bootstrap detection metrics (pure NumPy; shared by tools/eval_v2.py and the training loop).

Point estimates reproduce rc_detector.metrics.DetectionEvaluator: greedy per-image matching in score order,
COCO 101-point interpolated AP at IoU 0.50:0.05:0.95, size bins by GT box HEIGHT in the reference frame.
Additions: Recall@Precision>=p, foot-point error, GT/image slices, COCO crowd-ignore regions,
FP/image on person-free images, and a paired group bootstrap (all models share the same resampled groups).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

IOU_THRS = np.round(np.linspace(0.5, 0.95, 10), 2)  # [T]
SIZE_BINS: dict[str, tuple[float, float]] = {
    "tiny_lt16": (0.0, 16.0), "small_16_32": (16.0, 32.0), "medium_32_96": (32.0, 96.0), "large_ge96": (96.0, np.inf),
}
_RP = np.linspace(0, 1, 101)
REF_W, REF_H = 448, 336   # common reference frame (camera / model-card frame) for size bins
EDGE, CLOSEUP = 0.01, 0.6  # same slice definitions as tools/dataset_stats.py


def to_ref(boxes_src: np.ndarray, w: int, h: int) -> np.ndarray:
    """source px [K,4] -> 448x336 letterboxed reference frame (same as the zoo's eval_onnx.py)."""
    rs = min(REF_W / w, REF_H / h)
    rpx, rpy = (REF_W - max(1, round(w * rs))) // 2, (REF_H - max(1, round(h * rs))) // 2
    return boxes_src.reshape(-1, 4) * rs + np.array([rpx, rpy, rpx, rpy], np.float32)


def slices_for(gt_src: np.ndarray, w: int, h: int) -> dict[str, np.ndarray]:
    """GT slices in source px: close-up (h >= 60% image), upper-body/truncated (h/w < 1.5 or touching an edge)."""
    g = gt_src.reshape(-1, 4)
    bw, bh = g[:, 2] - g[:, 0], g[:, 3] - g[:, 1]
    edge = (g[:, 0] <= EDGE * w) | (g[:, 1] <= EDGE * h) | (g[:, 2] >= (1 - EDGE) * w) | (g[:, 3] >= (1 - EDGE) * h)
    return {"closeup": bh >= CLOSEUP * h, "upper_trunc": (bh / np.maximum(bw, 1e-6) < 1.5) | edge}


@dataclass
class ImageRecord:
    """One evaluated image.  All boxes are xyxy in the same (reference) frame."""

    group: str
    gt: np.ndarray                                   # [G, 4]
    det: np.ndarray                                  # [D, 4]
    scores: np.ndarray                               # [D]
    gt_slices: dict[str, np.ndarray] = field(default_factory=dict)  # slice -> [G] bool
    img_slices: frozenset[str] = frozenset()         # image-level tags (e.g. "indoor")
    ignore: np.ndarray | None = None                 # [K, 4] crowd regions (COCO iscrowd)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """[N,4] x [M,4] -> [N,M] IoU."""
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)                                   # [N, M]
    area_a = np.clip(a[:, 2:] - a[:, :2], 0, None).prod(-1)
    area_b = np.clip(b[:, 2:] - b[:, :2], 0, None).prod(-1)
    return inter / np.maximum(area_a[:, None] + area_b[None] - inter, 1e-9)


def _ioa(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """intersection over area(a): [N,4] x [K,4] -> [N,K]."""
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    return inter / np.maximum(np.clip(a[:, 2:] - a[:, :2], 0, None).prod(-1)[:, None], 1e-9)


def match_image(det: np.ndarray, scores: np.ndarray, gt: np.ndarray, ignore: np.ndarray | None = None
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Greedy matching at every IoU threshold.  det must be sorted by score desc (stable).

    returns tp [D,T] bool, ign [D,T] bool (unmatched det inside a crowd region), gt_idx50 [D] int (-1 = FP),
    iou50 [D] float (best IoU vs. still-free GTs at 0.5, DetectionEvaluator.matched_ious semantics)."""
    D, G, T = len(det), len(gt), len(IOU_THRS)
    tp = np.zeros((D, T), bool)
    gt_idx50 = np.full(D, -1, np.int64)
    iou50 = np.zeros(D, np.float32)
    if D and G:
        ious = box_iou(det, gt)                                                 # [D, G]
        used = np.zeros((T, G), bool)
        for d in range(D):
            m = np.where(used, -1.0, ious[d][None, :])                          # [T, G]
            best = m.argmax(1)                                                  # [T]
            biou = m[np.arange(T), best]
            hit = biou >= IOU_THRS
            tp[d] = hit
            used[np.arange(T)[hit], best[hit]] = True
            iou50[d] = max(biou[0], 0.0)
            if hit[0]:
                gt_idx50[d] = best[0]
    ign = np.zeros((D, T), bool)
    if D and ignore is not None and len(ignore):
        ign = (~tp) & (_ioa(det, ignore).max(1) >= 0.5)[:, None]
    return tp, ign, gt_idx50, iou50


class GroupEval:
    """Flattened, score-sorted detections of one model over a fixed image list; weighted metric evaluation."""

    def __init__(self, records: list[ImageRecord]) -> None:
        self.n_img = len(records)
        groups = sorted({r.group for r in records})
        gidx = {g: i for i, g in enumerate(groups)}
        self.groups = groups
        self.img_group = np.array([gidx[r.group] for r in records], np.int64)       # [I]
        det_img, det_score, tp, ign, gt_glob, iou50, det_box = [], [], [], [], [], [], []
        gt_img, gt_box, gt_slices = [], [], {}
        img_slices: dict[str, list[int]] = {}
        g_off = 0
        slice_names = sorted({k for r in records for k in r.gt_slices})
        for i, r in enumerate(records):
            order = np.argsort(-r.scores, kind="stable")
            det, sc = r.det[order].reshape(-1, 4), r.scores[order]
            t, ig, gi, io = match_image(det, sc, r.gt.reshape(-1, 4), r.ignore)
            det_img.append(np.full(len(det), i)); det_score.append(sc); tp.append(t); ign.append(ig)
            gt_glob.append(np.where(gi >= 0, gi + g_off, -1)); iou50.append(io); det_box.append(det)
            gt_img.append(np.full(len(r.gt), i)); gt_box.append(r.gt.reshape(-1, 4))
            for k in slice_names:
                gt_slices.setdefault(k, []).append(r.gt_slices.get(k, np.zeros(len(r.gt), bool)))
            for k in r.img_slices:
                img_slices.setdefault(k, []).append(i)
            g_off += len(r.gt)
        cat = lambda xs, dt, shape=(0,): np.concatenate(xs).astype(dt) if xs else np.zeros(shape, dt)  # noqa: E731
        score = cat(det_score, np.float32)
        order = np.argsort(-score, kind="stable")                                       # global score order
        self.score = score[order]                                                       # [N]
        self.det_img = cat(det_img, np.int64)[order]                                    # [N]
        self.tp = cat(tp, bool, (0, len(IOU_THRS)))[order]                              # [N, T]
        self.ign = cat(ign, bool, (0, len(IOU_THRS)))[order]                            # [N, T]
        self.gt_glob = cat(gt_glob, np.int64)[order]                                    # [N] global GT id at 0.5
        self.iou50 = cat(iou50, np.float32)[order]
        self.det_box = cat(det_box, np.float32, (0, 4))[order]                          # [N, 4]
        self.gt_img = cat(gt_img, np.int64)                                             # [M]
        self.gt_box = cat(gt_box, np.float32, (0, 4))                                   # [M, 4]
        self.gt_h = self.gt_box[:, 3] - self.gt_box[:, 1]                               # [M]
        self.gt_slices = {k: cat(v, bool) for k, v in gt_slices.items()}                # slice -> [M]
        self.img_slices = {k: np.array(v, np.int64) for k, v in img_slices.items()}
        self.empty_img = np.array([len(r.gt) == 0 for r in records], bool)              # [I]

    # ---- curves -----------------------------------------------------------------------------------------
    def _pr(self, w_img: np.ndarray, t: int, img_mask: np.ndarray | None = None
            ) -> tuple[np.ndarray, np.ndarray, float]:
        """weighted precision/recall along the global score order at IoU index t."""
        wd = w_img[self.det_img] * ~self.ign[:, t]                                     # [N]
        wg = w_img[self.gt_img]                                                        # [M]
        if img_mask is not None:
            wd = wd * img_mask[self.det_img]
            wg = wg * img_mask[self.gt_img]
        tpc = np.cumsum(wd * self.tp[:, t])
        fpc = np.cumsum(wd * ~self.tp[:, t])
        npos = float(wg.sum())
        return tpc / np.maximum(tpc + fpc, 1e-9), tpc / max(npos, 1e-9), npos

    @staticmethod
    def _ap101(prec: np.ndarray, rec: np.ndarray) -> float:
        if not len(prec):
            return 0.0
        env = np.maximum.accumulate(prec[::-1])[::-1]
        idx = np.searchsorted(rec, _RP, side="left")
        return float(np.where(idx < len(env), env[np.minimum(idx, len(env) - 1)], 0.0).mean())

    # ---- metrics ----------------------------------------------------------------------------------------
    def metrics(self, w_img: np.ndarray | None = None, op_thr: float | None = None, p_target: float = 0.75,
                img_mask: np.ndarray | None = None) -> dict[str, float]:
        """All scalar metrics for image weights w_img [I] (bootstrap counts; None = 1).
        op_thr: operating score threshold for size/slice recall + foot error (None = best-F1 threshold)."""
        w = np.ones(self.n_img) if w_img is None else w_img.astype(np.float64)
        out: dict[str, float] = {}
        aps = []
        for t in range(len(IOU_THRS)):
            p, r, npos = self._pr(w, t, img_mask)
            aps.append(self._ap101(p, r))
            if t == 0:
                p50, r50 = p, r
        out["map50_95"], out["ap50"], out["ap75"] = float(np.mean(aps)), aps[0], aps[5]
        if len(p50):
            f1 = 2 * p50 * r50 / np.maximum(p50 + r50, 1e-9)
            bi = int(f1.argmax())
            out["best_f1"], out["best_f1_thr"] = float(f1[bi]), float(self.score[bi])
            ok = np.nonzero(p50 >= p_target)[0]
            j = int(ok[r50[ok].argmax()]) if len(ok) else -1
            out[f"recall@p{p_target:g}"] = float(r50[j]) if j >= 0 else 0.0
            out[f"recall@p{p_target:g}_thr"] = float(self.score[j]) if j >= 0 else 1.0
        else:
            out.update(best_f1=0.0, best_f1_thr=1.0, **{f"recall@p{p_target:g}": 0.0, f"recall@p{p_target:g}_thr": 1.0})
        thr = out["best_f1_thr"] if op_thr is None else op_thr
        out["op_thr"] = float(thr)
        on = self.score >= thr                                                         # [N]
        wd = w[self.det_img] * (img_mask[self.det_img] if img_mask is not None else 1.0)
        wg = w[self.gt_img] * (img_mask[self.gt_img] if img_mask is not None else 1.0)
        hit = on & self.tp[:, 0]
        tp_w = float((wd * hit).sum())
        fp_w = float((wd * (on & ~self.tp[:, 0] & ~self.ign[:, 0])).sum())
        npos = float(wg.sum())
        out["precision"] = tp_w / max(tp_w + fp_w, 1e-9)
        out["recall"] = tp_w / max(npos, 1e-9)
        out["f1"] = 2 * out["precision"] * out["recall"] / max(out["precision"] + out["recall"], 1e-9)
        matched = np.zeros(len(self.gt_img), bool)
        matched[self.gt_glob[hit]] = True                                              # [M]
        for name, (lo, hi) in SIZE_BINS.items():
            m = (self.gt_h >= lo) & (self.gt_h < hi)
            out[f"recall_{name}"] = float((wg * (matched & m)).sum() / max((wg * m).sum(), 1e-9))
        for name, m in self.gt_slices.items():
            out[f"recall_slice_{name}"] = float((wg * (matched & m)).sum() / max((wg * m).sum(), 1e-9))
        for name, idx in self.img_slices.items():
            m = np.isin(self.gt_img, idx)
            out[f"recall_img_{name}"] = float((wg * (matched & m)).sum() / max((wg * m).sum(), 1e-9))
        # foot point: |y2_pred - y2_gt| / h_gt over TPs at the operating point
        if hit.any():
            g = self.gt_glob[hit]
            err = np.abs(self.det_box[hit, 3] - self.gt_box[g, 3]) / np.maximum(self.gt_h[g], 1e-6)
            ew = wd[hit]
            o = np.argsort(err)
            cw = np.cumsum(ew[o])
            tot = cw[-1] if len(cw) else 0.0
            out["foot_err_median"] = float(err[o][np.searchsorted(cw, 0.5 * tot)]) if tot > 0 else float("nan")
            out["foot_err_p90"] = float(err[o][min(np.searchsorted(cw, 0.9 * tot), len(o) - 1)]) if tot > 0 else float("nan")
            out["mean_tp_iou"] = float((self.iou50[hit] * ew).sum() / max(ew.sum(), 1e-9))
        if self.empty_img.any():
            e = self.empty_img
            fp_img = np.bincount(self.det_img[on], minlength=self.n_img)               # [I]
            out["fp_per_empty_img"] = float((w * e * fp_img).sum() / max((w * e).sum(), 1e-9))
        out["n_img_w"], out["n_gt_w"] = float(w.sum()), npos
        return out

    def group_weights(self, counts: np.ndarray) -> np.ndarray:
        """bootstrap group counts [n_groups] -> image weights [I]."""
        return counts[self.img_group].astype(np.float64)


KEY_METRICS = ("map50_95", "ap50", "ap75", "best_f1", "recall@p0.75", "recall_small_16_32", "foot_err_median")


def bootstrap(evals: list[GroupEval], n_boot: int = 1000, seed: int = 0, op_thrs: list[float | None] | None = None,
              keys: tuple[str, ...] = KEY_METRICS) -> list[dict]:
    """Paired group bootstrap.  All GroupEvals must cover the same image list (same groups).
    returns per model: point metrics + '<k>_ci' [2.5, 97.5] percentiles; models 1.. also get 'd_<k>' vs model 0
    with 'd_<k>_ci' and 'd_<k>_p_le0' (fraction of replicates where model k is not better)."""
    assert all(e.groups == evals[0].groups and np.array_equal(e.img_group, evals[0].img_group) for e in evals)
    op_thrs = op_thrs or [None] * len(evals)
    points = [e.metrics(op_thr=t) for e, t in zip(evals, op_thrs)]
    fixed = [p["op_thr"] for p in points]                     # operating point is a model property: fix it
    rng = np.random.default_rng(seed)
    ng = len(evals[0].groups)
    reps = np.full((len(evals), n_boot, len(keys)), np.nan)
    for b in range(n_boot):
        counts = rng.multinomial(ng, np.full(ng, 1.0 / ng))
        for k, e in enumerate(evals):
            m = e.metrics(e.group_weights(counts), op_thr=fixed[k])
            reps[k, b] = [m.get(key, np.nan) for key in keys]
    res = []
    for k, p in enumerate(points):
        r = dict(p)
        for j, key in enumerate(keys):
            if key in p:
                r[f"{key}_ci"] = [float(np.nanpercentile(reps[k, :, j], 2.5)), float(np.nanpercentile(reps[k, :, j], 97.5))]
                if k > 0:
                    d = reps[k, :, j] - reps[0, :, j]
                    sign = -1.0 if key.startswith("foot_err") else 1.0       # lower foot error is better
                    r[f"d_{key}"] = float(p[key] - points[0][key])
                    r[f"d_{key}_ci"] = [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))]
                    r[f"d_{key}_p_le0"] = float(np.nanmean(sign * d <= 0))
        res.append(r)
    return res
