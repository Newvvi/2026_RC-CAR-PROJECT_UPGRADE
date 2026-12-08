"""Anchor-free point head (single class).  Levels with equal channel count share one branch (v1 behaviour)."""
from __future__ import annotations

import math
from collections import OrderedDict

import torch
import torch.nn.functional as F
from torch import nn

from .blocks import make_refine
from .config import STRIDES, HeadConfig


def _tower(kind: str, c: int, depth: int, act: str) -> nn.Module:
    return nn.Sequential(*(make_refine(kind, c, act) for _ in range(depth))) if depth > 0 else nn.Identity()


class HeadBranch(nn.Module):
    """feature [B, C, h, w] -> cls [B,1,h,w], quality [B,1,h,w] | None, raw distances [B,4,h,w]."""

    def __init__(self, cfg: HeadConfig, c: int, act: str, tower: str | None = None) -> None:
        super().__init__()
        self.shared = cfg.shared_trunk
        kind = tower or cfg.tower
        self.cls_tower = _tower(kind, c, cfg.tower_depth, act)
        self.reg_tower = None if self.shared else _tower(kind, c, cfg.tower_depth, act)
        self.cls_out = nn.Conv2d(c, 1, 1)
        self.quality_out = nn.Conv2d(c, 1, 1) if cfg.quality else None
        self.reg_out = nn.Conv2d(c, 4, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        fc = self.cls_tower(x)                                     # [B, C, h, w]
        fr = fc if self.reg_tower is None else self.reg_tower(x)   # [B, C, h, w]
        q = self.quality_out(fr) if self.quality_out is not None else None
        return self.cls_out(fc), q, self.reg_out(fr)               # [B,1,h,w], [B,1,h,w]|None, [B,4,h,w]


class Head(nn.Module):
    """{p_l} -> {l: {"cls": [B,1,h,w], "quality": [B,1,h,w] | None, "dist": [B,4,h,w] (px, l t r b)}}."""

    def __init__(self, cfg: HeadConfig, level_ch: dict[str, int], act: str) -> None:
        super().__init__()
        self.cfg = cfg
        self.levels = tuple(level_ch)
        self.strides = {lv: STRIDES[lv] for lv in self.levels}
        own_p2 = cfg.p2_tower is not None and "p2" in self.levels
        self.branch_key = {lv: "p2" if (own_p2 and lv == "p2") else f"c{level_ch[lv]}" for lv in self.levels}
        self.branches = nn.ModuleDict({
            k: HeadBranch(cfg, level_ch["p2"], act, cfg.p2_tower) if k == "p2" else HeadBranch(cfg, int(k[1:]), act)
            for k in sorted(set(self.branch_key.values()))
        })
        self.scales = nn.ParameterDict({lv: nn.Parameter(torch.zeros(())) for lv in self.levels})
        self._init(cfg.prior_prob)

    def _init(self, prior: float) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        bias = -math.log((1.0 - prior) / prior)
        for br in self.branches.values():
            for conv in (br.cls_out, br.quality_out, br.reg_out):
                if conv is not None:
                    nn.init.normal_(conv.weight, std=0.01)
            nn.init.constant_(br.cls_out.bias, bias)
            if br.quality_out is not None:
                nn.init.constant_(br.quality_out.bias, bias)
            if self.cfg.dist_act == "relu":   # start with positive distances (~1 stride) so ReLU is not dead
                nn.init.constant_(br.reg_out.bias, 1.0)

    def _dist(self, raw: torch.Tensor, lv: str) -> torch.Tensor:
        z = raw * self.scales[lv].exp()                            # [B, 4, h, w]
        if self.cfg.dist_act == "softplus":
            z = F.softplus(z)
        elif self.cfg.dist_act == "relu":
            z = F.relu(z)
        elif self.cfg.dist_act == "exp":
            z = z.clamp(max=8.0).exp()
        else:
            raise ValueError(f"unknown dist_act {self.cfg.dist_act!r}")
        return z * self.strides[lv]                                # [B, 4, h, w] in input px

    def forward(self, feats: dict[str, torch.Tensor]) -> OrderedDict[str, dict[str, torch.Tensor | None]]:
        out: OrderedDict[str, dict[str, torch.Tensor | None]] = OrderedDict()
        for lv in self.levels:
            cls, q, raw = self.branches[self.branch_key[lv]](feats[lv])
            out[lv] = {"cls": cls, "quality": q, "dist": self._dist(raw, lv)}
        return out
