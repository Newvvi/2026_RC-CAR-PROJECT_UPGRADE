"""Building blocks for rc_detector v2.

Every block takes an activation name so the whole network can be switched between ReLU (fused into
FusedConv by ONNX Runtime on the Pi 4 CPU EP) and SiLU (separate QuickGelu kernel, ~40 % of latency).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

ACTIVATIONS = ("relu", "relu6", "silu", "leaky")


def make_act(name: str | None) -> nn.Module:
    """Activation by name; None -> identity."""
    if name is None:
        return nn.Identity()
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "relu6":
        return nn.ReLU6(inplace=True)
    if name == "silu":
        return nn.SiLU(inplace=True)
    if name == "leaky":
        return nn.LeakyReLU(0.1, inplace=True)
    raise ValueError(f"unknown activation {name!r}; expected one of {ACTIVATIONS}")


class ConvBNAct(nn.Sequential):
    """Conv2d(no bias) -> BN -> act.  x [B, Cin, H, W] -> [B, Cout, H/s, W/s]."""

    def __init__(self, cin: int, cout: int, k: int = 3, s: int = 1, groups: int = 1, act: str | None = "relu") -> None:
        super().__init__(
            nn.Conv2d(cin, cout, k, stride=s, padding=k // 2, groups=groups, bias=False),
            nn.BatchNorm2d(cout),
            make_act(act),
        )


def _fuse_bn(kernel: torch.Tensor, bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold BN into a conv kernel.  kernel [Cout, Cin, k, k] -> (kernel', bias' [Cout])."""
    std = (bn.running_var + bn.eps).sqrt()                      # [Cout]
    t = bn.weight / std                                         # [Cout]
    return kernel * t.reshape(-1, 1, 1, 1), bn.bias - bn.running_mean * t


class RepConv(nn.Module):
    """RepVGG block: train = 3x3-BN + 1x1-BN (+ identity-BN), deploy = one 3x3 conv (+act).

    x [B, Cin, H, W] -> [B, Cout, H/s, W/s].  Call `reparameterize()` before export; the deploy graph is a
    single Conv(+ReLU) that ORT fuses into one FusedConv.
    """

    def __init__(self, cin: int, cout: int, s: int = 1, act: str | None = "relu") -> None:
        super().__init__()
        self.cin, self.cout, self.s = cin, cout, s
        self.conv3 = nn.Conv2d(cin, cout, 3, stride=s, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(cout)
        self.conv1 = nn.Conv2d(cin, cout, 1, stride=s, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.bn_id = nn.BatchNorm2d(cin) if (cin == cout and s == 1) else None
        self.act = make_act(act)
        self.fused: nn.Conv2d | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused is not None:
            return self.act(self.fused(x))                      # [B, Cout, H/s, W/s]
        y = self.bn3(self.conv3(x)) + self.bn1(self.conv1(x))   # [B, Cout, H/s, W/s]
        if self.bn_id is not None:
            y = y + self.bn_id(x)
        return self.act(y)

    @torch.no_grad()
    def reparameterize(self) -> None:
        k3, b3 = _fuse_bn(self.conv3.weight, self.bn3)                          # [Cout, Cin, 3, 3]
        k1, b1 = _fuse_bn(self.conv1.weight, self.bn1)                          # [Cout, Cin, 1, 1]
        k = k3 + F.pad(k1, [1, 1, 1, 1])
        b = b3 + b1
        if self.bn_id is not None:
            ident = torch.zeros_like(k3)
            ident[torch.arange(self.cin), torch.arange(self.cin), 1, 1] = 1.0
            ki, bi = _fuse_bn(ident, self.bn_id)
            k, b = k + ki, b + bi
        conv = nn.Conv2d(self.cin, self.cout, 3, stride=self.s, padding=1, bias=True).to(k.device)
        conv.weight.copy_(k)
        conv.bias.copy_(b)
        self.fused = conv
        for n in ("conv3", "bn3", "conv1", "bn1", "bn_id"):
            if hasattr(self, n):
                delattr(self, n)
        self.bn_id = None


class DSResidual(nn.Module):
    """v1 block: 1x1 expand -> 3x3 depthwise -> 1x1 project(no act) (+identity) -> act.

    x [B, Cin, H, W] -> [B, Cout, H/s, W/s].  Identical to rc_detector v1 `DSResidualBlock`.
    """

    def __init__(self, cin: int, cout: int, s: int = 1, expansion: float = 2.0, act: str = "relu") -> None:
        super().__init__()
        hidden = max(cout, int(round(cin * expansion)))
        self.use_res = s == 1 and cin == cout
        self.expand = ConvBNAct(cin, hidden, 1, act=act)                         # [B, hid, H, W]
        self.depthwise = ConvBNAct(hidden, hidden, 3, s=s, groups=hidden, act=act)  # [B, hid, H/s, W/s]
        self.project = ConvBNAct(hidden, cout, 1, act=None)                      # [B, Cout, H/s, W/s]
        self.out_act = make_act(act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.project(self.depthwise(self.expand(x)))
        if self.use_res:
            y = y + x
        return self.out_act(y)


class BasicRes(nn.Module):
    """ResNet basic block (teacher-model style): 3x3 -> 3x3(no act) + identity -> act.  [B,C,H,W] -> same."""

    def __init__(self, c: int, act: str = "relu") -> None:
        super().__init__()
        self.cv1 = ConvBNAct(c, c, 3, act=act)
        self.cv2 = ConvBNAct(c, c, 3, act=None)
        self.out_act = make_act(act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_act(self.cv2(self.cv1(x)) + x)


class Bottleneck(nn.Module):
    """3x3 -> 3x3 with residual (CSP inner block).  [B,C,H,W] -> same."""

    def __init__(self, c: int, act: str = "relu") -> None:
        super().__init__()
        self.cv1 = ConvBNAct(c, c, 3, act=act)
        self.cv2 = ConvBNAct(c, c, 3, act=act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.cv2(self.cv1(x))


class CSPBlock(nn.Module):
    """C2f-style CSP block with n bottlenecks.  x [B, Cin, H, W] -> [B, Cout, H, W]."""

    def __init__(self, cin: int, cout: int, n: int = 1, act: str = "relu", e: float = 0.5) -> None:
        super().__init__()
        self.c = max(8, int(cout * e))
        self.cv1 = ConvBNAct(cin, 2 * self.c, 1, act=act)                       # [B, 2c, H, W]
        self.m = nn.ModuleList(Bottleneck(self.c, act) for _ in range(n))
        self.cv2 = ConvBNAct((2 + n) * self.c, cout, 1, act=act)                # [B, Cout, H, W]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.cv1(x).split(self.c, dim=1))                             # 2 x [B, c, H, W]
        for m in self.m:
            y.append(m(y[-1]))
        return self.cv2(torch.cat(y, dim=1))                                    # [B, (2+n)c, H, W] -> [B, Cout, H, W]


class DWRefine(nn.Sequential):
    """v1 refinement: 3x3 depthwise -> 1x1 (both with act).  [B,C,H,W] -> [B,C,H/s,W/s]."""

    def __init__(self, c: int, act: str = "relu", s: int = 1, cout: int | None = None) -> None:
        super().__init__(ConvBNAct(c, c, 3, s=s, groups=c, act=act), ConvBNAct(c, cout or c, 1, act=act))


def make_refine(kind: str, c: int, act: str, s: int = 1, cout: int | None = None) -> nn.Module:
    """Neck/head conv unit.  dw = v1 depthwise pair, dense = 3x3 ConvBNAct, rep = RepConv (deploy == dense)."""
    co = cout or c
    if kind == "dw":
        return DWRefine(c, act, s, co)
    if kind == "dense":
        return ConvBNAct(c, co, 3, s=s, act=act)
    if kind == "rep":
        return RepConv(c, co, s=s, act=act)
    raise ValueError(f"unknown refine kind {kind!r}")


def reparameterize(model: nn.Module) -> nn.Module:
    """Fuse every RepConv in-place (eval-mode BN statistics are used)."""
    for m in model.modules():
        if isinstance(m, RepConv) and m.fused is None:
            m.reparameterize()
    return model
