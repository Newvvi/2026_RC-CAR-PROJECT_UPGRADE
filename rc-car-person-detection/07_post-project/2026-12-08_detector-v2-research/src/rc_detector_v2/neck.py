"""FPN / PAN neck over any contiguous subset of P2..P5 (exact-size nearest upsampling, merge by add)."""
from __future__ import annotations

from collections import OrderedDict

import torch
import torch.nn.functional as F
from torch import nn

from .blocks import ConvBNAct, make_refine
from .config import NeckConfig


class Neck(nn.Module):
    """{c2..c5} -> {p_l [B, C_l, H_l, W_l]} for l in cfg.levels (ordered fine -> coarse)."""

    def __init__(self, cfg: NeckConfig, in_ch: dict[str, int], act: str) -> None:
        super().__init__()
        self.levels = tuple(cfg.levels)
        self.pan = cfg.kind == "pan"
        if cfg.kind not in ("fpn", "pan"):
            raise ValueError(f"unknown neck kind {cfg.kind!r}")
        c, c2 = cfg.channels, cfg.p2_channels or cfg.channels
        self.ch = OrderedDict((lv, c2 if lv == "p2" else c) for lv in self.levels)
        self.lateral = nn.ModuleDict(
            {lv: ConvBNAct(in_ch["c" + lv[1]], self.ch[lv], 1, act=None) for lv in self.levels}
        )
        self.td_reduce = ConvBNAct(c, c2, 1, act=None) if ("p2" in self.levels and c2 != c) else None
        rk = {lv: (cfg.p2_refine or cfg.refine) if lv == "p2" else cfg.refine for lv in self.levels}
        self.td_refine = nn.ModuleDict({lv: make_refine(rk[lv], self.ch[lv], act) for lv in self.levels})
        if self.pan:
            pairs = list(zip(self.levels[:-1], self.levels[1:]))
            self.bu_down = nn.ModuleDict(
                {hi: make_refine(rk[lo], self.ch[lo], act, s=2, cout=self.ch[hi]) for lo, hi in pairs}
            )
            self.bu_refine = nn.ModuleDict({hi: make_refine(cfg.refine, self.ch[hi], act) for _, hi in pairs})

    def forward(self, feats: dict[str, torch.Tensor]) -> OrderedDict[str, torch.Tensor]:
        lat = {lv: self.lateral[lv](feats["c" + lv[1]]) for lv in self.levels}   # [B, C_l, H_l, W_l]
        merged = {self.levels[-1]: lat[self.levels[-1]]}
        for hi, lo in zip(reversed(self.levels[1:]), reversed(self.levels[:-1])):  # coarse -> fine
            src = merged[hi]
            if lo == "p2" and self.td_reduce is not None:
                src = self.td_reduce(src)                                         # [B, C2, H_hi, W_hi]
            merged[lo] = lat[lo] + F.interpolate(src, size=lat[lo].shape[-2:], mode="nearest")
        out = {lv: self.td_refine[lv](merged[lv]) for lv in self.levels}
        if self.pan:
            for lo, hi in zip(self.levels[:-1], self.levels[1:]):                # fine -> coarse
                out[hi] = self.bu_refine[hi](out[hi] + self.bu_down[hi](out[lo]))  # [B, C_hi, H_hi, W_hi]
        return OrderedDict((lv, out[lv]) for lv in self.levels)
