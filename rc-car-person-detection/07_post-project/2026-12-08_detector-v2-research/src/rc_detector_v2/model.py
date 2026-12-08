"""rc_detector v2 = Backbone -> Neck -> Head, plus the ONNX export wrapper (boxes/scores contract)."""
from __future__ import annotations

from collections import OrderedDict

import torch
from torch import nn

from .backbone import Backbone
from .config import ModelConfig
from .head import Head
from .neck import Neck


class Detector(nn.Module):
    """images [B, 3, H, W] (RGB 0-1, letterboxed) -> per-level dict (see Head)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.backbone = Backbone(cfg.backbone, cfg.act)
        self.neck = Neck(cfg.neck, self.backbone.out_channels, cfg.act)
        self.head = Head(cfg.head, self.neck.ch, cfg.act)

    def forward(self, images: torch.Tensor) -> OrderedDict[str, dict[str, torch.Tensor | None]]:
        return self.head(self.neck(self.backbone(images)))


class ExportWrapper(nn.Module):
    """images [1,3,H,W] -> boxes [1,N,4] (xyxy, input px), scores [1,N] (sigmoid; x quality if present).

    Same contract as the Pi 4 model zoo / rc_car_v2 `boxes_scores_xyxy` decoder.  N = sum over levels of h*w.
    """

    def __init__(self, model: Detector) -> None:
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pred = self.model(images)
        boxes, scores = [], []
        for lv, o in pred.items():
            stride = self.model.head.strides[lv]
            cls, q, d = o["cls"], o["quality"], o["dist"]           # [B,1,h,w], [B,1,h,w]|None, [B,4,h,w]
            b, (h, w) = cls.shape[0], cls.shape[-2:]
            xs = (torch.arange(w, dtype=d.dtype, device=d.device) + 0.5) * stride    # [w]
            ys = (torch.arange(h, dtype=d.dtype, device=d.device) + 0.5) * stride    # [h]
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")         # [h, w]
            px, py = gx.reshape(1, -1), gy.reshape(1, -1)          # [1, h*w]
            dd = d.permute(0, 2, 3, 1).reshape(b, -1, 4)            # [B, h*w, 4]
            boxes.append(torch.stack((px - dd[..., 0], py - dd[..., 1], px + dd[..., 2], py + dd[..., 3]), dim=2))
            s = cls[:, 0].sigmoid().reshape(b, -1)                  # [B, h*w]
            if q is not None:
                s = s * q[:, 0].sigmoid().reshape(b, -1)
            scores.append(s)
        return torch.cat(boxes, 1), torch.cat(scores, 1)            # [B, N, 4], [B, N]


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def count_conv_macs(model: nn.Module, images: torch.Tensor) -> int:
    """Conv2d multiply-accumulates for one forward pass (per image)."""
    total = 0

    def hook(m: nn.Conv2d, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal total
        kh, kw = m.kernel_size
        total += out[0].numel() * (m.in_channels // m.groups) * kh * kw

    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, nn.Conv2d)]
    try:
        model(images[:1])
    finally:
        for h in hs:
            h.remove()
    return total
