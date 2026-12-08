"""Losses for rc_detector v2: task-aligned assignment (TAL) + Quality Focal Loss + CIoU, and box-level KD.

Assignment (per GT): candidates = points inside the box OR within `center_radius` strides of its centre
(the radius keeps tiny people, smaller than a stride, from getting zero positives); align = s^alpha * IoU^beta;
top-k candidates per GT; a point claimed by several GTs keeps the one with the highest IoU.  Classification
target = IoU-aware soft score (align normalised per GT, scaled by its max IoU, times the GT weight).
KD: teacher detections (score >= min_score) are assigned exactly like GT with weight = teacher score, giving
soft classification targets + box regression toward the teacher (architecture-agnostic pseudo-label KD).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


# ---- flatten head outputs ------------------------------------------------------------------------------
@dataclass
class Flat:
    points: torch.Tensor          # [N, 2] (x, y) input px
    strides: torch.Tensor         # [N]
    cls: torch.Tensor             # [B, N] logits
    quality: torch.Tensor | None  # [B, N] logits
    dist: torch.Tensor            # [B, N, 4] l t r b px
    boxes: torch.Tensor           # [B, N, 4] xyxy px


def flatten(pred: dict, strides: dict[str, int]) -> Flat:
    pts, strs, cls, qs, ds = [], [], [], [], []
    for lv, o in pred.items():
        s = strides[lv]
        c, q, d = o["cls"], o["quality"], o["dist"]                        # [B,1,h,w], [B,1,h,w]|None, [B,4,h,w]
        b, (h, w) = c.shape[0], c.shape[-2:]
        ys, xs = torch.meshgrid((torch.arange(h, device=c.device) + 0.5) * s,
                                (torch.arange(w, device=c.device) + 0.5) * s, indexing="ij")
        pts.append(torch.stack((xs.reshape(-1), ys.reshape(-1)), 1))       # [h*w, 2]
        strs.append(torch.full((h * w,), float(s), device=c.device))
        cls.append(c.reshape(b, -1))
        qs.append(q.reshape(b, -1) if q is not None else None)
        ds.append(d.permute(0, 2, 3, 1).reshape(b, -1, 4))
    points = torch.cat(pts).float()
    dist = torch.cat(ds, 1).float()
    boxes = torch.cat((points[None] - dist[..., :2], points[None] + dist[..., 2:]), -1)   # [B, N, 4]
    quality = torch.cat(qs, 1).float() if qs[0] is not None else None
    return Flat(points, torch.cat(strs), torch.cat(cls, 1).float(), quality, dist, boxes)


# ---- IoU ---------------------------------------------------------------------------------------------------
def iou_pairwise(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """a [B, M, 4], b [B, N, 4] -> [B, M, N]."""
    lt = torch.maximum(a[:, :, None, :2], b[:, None, :, :2])
    rb = torch.minimum(a[:, :, None, 2:], b[:, None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    aa = (a[..., 2:] - a[..., :2]).clamp(min=0).prod(-1)
    ab = (b[..., 2:] - b[..., :2]).clamp(min=0).prod(-1)
    return inter / (aa[:, :, None] + ab[:, None, :] - inter + eps)


def ciou(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-7) -> tuple[torch.Tensor, torch.Tensor]:
    """element-wise a [K,4], b [K,4] -> (CIoU [K], IoU [K])."""
    lt, rb = torch.maximum(a[:, :2], b[:, :2]), torch.minimum(a[:, 2:], b[:, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    wa, ha = (a[:, 2] - a[:, 0]).clamp(min=eps), (a[:, 3] - a[:, 1]).clamp(min=eps)
    wb, hb = (b[:, 2] - b[:, 0]).clamp(min=eps), (b[:, 3] - b[:, 1]).clamp(min=eps)
    iou = inter / (wa * ha + wb * hb - inter + eps)
    elt, erb = torch.minimum(a[:, :2], b[:, :2]), torch.maximum(a[:, 2:], b[:, 2:])
    c2 = ((erb - elt) ** 2).sum(-1) + eps                                   # enclosing diagonal^2
    rho2 = (((a[:, :2] + a[:, 2:]) - (b[:, :2] + b[:, 2:])) ** 2).sum(-1) / 4
    v = (4 / math.pi ** 2) * (torch.atan(wb / hb) - torch.atan(wa / ha)) ** 2
    with torch.no_grad():
        alpha = v / (v - iou + 1 + eps)
    return iou - (rho2 / c2 + v * alpha), iou


# ---- assignment ------------------------------------------------------------------------------------------
@torch.no_grad()
def assign(scores: torch.Tensor, boxes: torch.Tensor, points: torch.Tensor, strides: torch.Tensor,
           gt: torch.Tensor, gt_w: torch.Tensor, gt_mask: torch.Tensor, topk: int = 10, alpha: float = 1.0,
           beta: float = 6.0, radius: float = 2.5, chunk_elems: int = 24_000_000
           ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """scores [B,N] (prob), boxes [B,N,4], points [N,2], strides [N], gt [B,M,4], gt_w [B,M], gt_mask [B,M]
    -> target_score [B,N], target_box [B,N,4], fg [B,N] bool.   Processed in batch chunks to bound memory."""
    B, N = scores.shape
    M = gt.shape[1]
    ts = scores.new_zeros(B, N)
    tb = boxes.new_zeros(B, N, 4)
    fg = torch.zeros(B, N, dtype=torch.bool, device=scores.device)
    if M == 0 or not gt_mask.any():
        return ts, tb, fg
    step = max(1, chunk_elems // max(M * N, 1))
    k = min(topk, N)
    for s0 in range(0, B, step):
        sl = slice(s0, min(B, s0 + step))
        g, gm, gw = gt[sl], gt_mask[sl], gt_w[sl]                                # [b,M,4], [b,M], [b,M]
        px, py = points[:, 0], points[:, 1]                                       # [N]
        inside = (px[None, None] > g[..., 0:1]) & (px[None, None] < g[..., 2:3]) & \
                 (py[None, None] > g[..., 1:2]) & (py[None, None] < g[..., 3:4])  # [b,M,N]
        cx, cy = (g[..., 0:1] + g[..., 2:3]) / 2, (g[..., 1:2] + g[..., 3:4]) / 2
        r = radius * strides[None, None]
        near = ((px[None, None] - cx).abs() < r) & ((py[None, None] - cy).abs() < r)
        cand = (inside | near) & gm[..., None]                                   # [b,M,N]
        iou = iou_pairwise(g, boxes[sl]).clamp(min=0) * cand                      # [b,M,N]
        align = scores[sl][:, None, :].clamp(min=0).pow(alpha) * iou.pow(beta)   # [b,M,N]
        top = align.topk(k, dim=-1).indices                                       # [b,M,k]
        mk = torch.zeros_like(cand).scatter_(-1, top, True) & cand & (align > 0)
        # resolve points claimed by several GTs: keep max IoU
        multi = mk.sum(1) > 1                                                     # [b,N]
        if multi.any():
            best = iou.argmax(1)                                                  # [b,N]
            keep = torch.zeros_like(mk).scatter_(1, best[:, None, :], True)
            mk = torch.where(multi[:, None, :], keep & cand, mk)
        pos = mk.any(1)                                                           # [b,N]
        gi = mk.float().argmax(1)                                                 # [b,N]
        align_m = align * mk
        amax = align_m.amax(-1, keepdim=True).clamp(min=1e-9)                     # [b,M,1]
        imax = (iou * mk).amax(-1, keepdim=True)                                  # [b,M,1]
        norm = (align_m / amax * imax).amax(1)                                    # [b,N]
        w = torch.gather(gw, 1, gi)                                               # [b,N]
        ts[sl] = norm * w * pos
        tb[sl] = torch.gather(g, 1, gi[..., None].expand(-1, -1, 4))
        fg[sl] = pos
    return ts, tb, fg


# ---- losses ------------------------------------------------------------------------------------------------
def qfl_logits(x: torch.Tensor, t: torch.Tensor, beta: float = 2.0) -> torch.Tensor:
    """Quality Focal Loss on logits x with soft target t (element-wise, unreduced)."""
    p = x.sigmoid()
    return F.binary_cross_entropy_with_logits(x, t, reduction="none") * (p - t).abs().pow(beta)


def qfl_prob(p: torch.Tensor, t: torch.Tensor, beta: float = 2.0) -> torch.Tensor:
    p = p.clamp(1e-6, 1 - 1e-6)
    return -(t * p.log() + (1 - t) * (1 - p).log()) * (p - t).abs().pow(beta)


class DetLoss:
    def __init__(self, cfg: dict, strides: dict[str, int]) -> None:
        self.c, self.strides = cfg, strides
        a = cfg.get("assigner", {})
        self.ak = dict(topk=a.get("topk", 10), alpha=a.get("alpha", 1.0), beta=a.get("beta", 6.0), radius=a.get("center_radius", 2.5))

    def _branch(self, f: Flat, score: torch.Tensor, gt: torch.Tensor, gw: torch.Tensor, gm: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ts, tb, fg = assign(score.detach(), f.boxes.detach(), f.points, f.strides, gt, gw, gm, **self.ak)
        norm = ts.sum().clamp(min=1.0)
        beta = self.c.get("qfl_beta", 2.0)
        if f.quality is None:
            l_cls = qfl_logits(f.cls, ts, beta).sum() / norm
        else:
            l_cls = qfl_prob(score, ts, beta).sum() / norm
        if fg.any():
            ci, _ = ciou(f.boxes[fg], tb[fg])
            l_box = ((1 - ci) * ts[fg]).sum() / norm
        else:
            l_box = f.boxes.sum() * 0
        return l_cls, l_box, fg.sum()

    def __call__(self, pred: dict, batch: dict) -> tuple[torch.Tensor, dict[str, float]]:
        f = flatten(pred, self.strides)
        score = f.cls.sigmoid() if f.quality is None else f.cls.sigmoid() * f.quality.sigmoid()   # [B, N]
        gm = batch["gt_mask"]
        l_cls, l_box, npos = self._branch(f, score, batch["gt"], gm.float(), gm)
        wc, wb = self.c.get("w_cls", 1.0), self.c.get("w_box", 2.5)
        total = wc * l_cls + wb * l_box
        logs = {"cls": l_cls.item(), "box": l_box.item(), "npos": npos.item() / max(gm.shape[0], 1)}
        kd = self.c.get("_kd")
        if kd and batch["kd_mask"].any():
            k, km = batch["kd"], batch["kd_mask"]
            km = km & (k[..., 4] >= kd.get("min_score", 0.25))
            k_cls, k_box, _ = self._branch(f, score, k[..., :4], k[..., 4] * km, km)
            total = total + kd.get("weight", 0.5) * (wc * k_cls + wb * k_box)
            logs.update(kd_cls=k_cls.item(), kd_box=k_box.item())
        return total, logs
