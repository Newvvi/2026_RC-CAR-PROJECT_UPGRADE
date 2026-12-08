"""Configurable backbone: stem (s2) + 4 stride-2 stages -> c2..c5 (strides 4, 8, 16, 32)."""
from __future__ import annotations

from collections import OrderedDict

import torch
from torch import nn

from .blocks import BasicRes, ConvBNAct, CSPBlock, DSResidual, RepConv
from .config import BackboneConfig


def _stage(block: str, cin: int, cout: int, depth: int, act: str, expansion: float) -> nn.Sequential:
    """One stage: stride-2 down block + `depth` same-resolution blocks.  [B,Cin,H,W] -> [B,Cout,H/2,W/2]."""
    if block == "ds":
        layers: list[nn.Module] = [DSResidual(cin, cout, 2, expansion, act)]
        layers += [DSResidual(cout, cout, 1, expansion, act) for _ in range(depth)]
    elif block == "rep":
        layers = [RepConv(cin, cout, 2, act)] + [RepConv(cout, cout, 1, act) for _ in range(depth)]
    elif block == "res":
        layers = [ConvBNAct(cin, cout, 3, 2, act=act)] + [BasicRes(cout, act) for _ in range(depth)]
    elif block == "csp":
        layers = [ConvBNAct(cin, cout, 3, 2, act=act)] + ([CSPBlock(cout, cout, depth, act)] if depth > 0 else [])
    else:
        raise ValueError(f"unknown backbone block {block!r}")
    return nn.Sequential(*layers)


class Backbone(nn.Module):
    """images [B, 3, H, W] -> {c2 [B,w0,H/4,W/4], c3 [B,w1,H/8,W/8], c4 [B,w2,H/16,W/16], c5 [B,w3,H/32,W/32]}."""

    def __init__(self, cfg: BackboneConfig, act: str) -> None:
        super().__init__()
        self.stem = ConvBNAct(3, cfg.stem, 3, 2, act=act)                  # [B, stem, H/2, W/2]
        chans = (cfg.stem, *cfg.widths)
        self.stages = nn.ModuleList(
            _stage(cfg.block, chans[i], chans[i + 1], cfg.depths[i], act, cfg.expansion) for i in range(4)
        )
        self.out_channels = OrderedDict((f"c{i + 2}", w) for i, w in enumerate(cfg.widths))

    def forward(self, x: torch.Tensor) -> OrderedDict[str, torch.Tensor]:
        x = self.stem(x)                                                   # [B, stem, H/2, W/2]
        out: OrderedDict[str, torch.Tensor] = OrderedDict()
        for i, stage in enumerate(self.stages):
            x = stage(x)                                                   # [B, w_i, H/2^(i+2), W/2^(i+2)]
            out[f"c{i + 2}"] = x
        return out
