"""Model configuration for rc_detector v2 (JSON-serialisable dataclasses + named presets)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Any

LEVELS = ("p2", "p3", "p4", "p5")
STRIDES = {"p2": 4, "p3": 8, "p4": 16, "p5": 32}


@dataclass(frozen=True)
class BackboneConfig:
    """stem (3x3 s2) + 4 stages; stage i = one stride-2 down block + depths[i] same-resolution blocks.

    block: ds   = v1 DSResidual (down block is a stride-2 DSResidual)
           rep  = RepVGG (down = stride-2 RepConv)        -> deploy: plain 3x3 conv + ReLU
           res  = 3x3 s2 conv down + ResNet basic blocks   (teacher-model style)
           csp  = 3x3 s2 conv down + one C2f-style block with depths[i] bottlenecks
    Outputs c2..c5 at strides 4/8/16/32 with channels `widths`.
    """

    block: str = "rep"
    stem: int = 16
    widths: tuple[int, int, int, int] = (32, 64, 128, 256)
    depths: tuple[int, int, int, int] = (1, 2, 2, 1)
    expansion: float = 2.0          # ds only


@dataclass(frozen=True)
class NeckConfig:
    """fpn = top-down only (v1); pan = top-down + bottom-up.  1x1 laterals (no act), merge by add."""

    kind: str = "pan"
    channels: int = 64
    p2_channels: int | None = None  # thinner P2 branch (None = same as channels)
    refine: str = "rep"             # dw | dense | rep
    p2_refine: str | None = None    # refine kind for the P2 branch only (None = refine)
    levels: tuple[str, ...] = ("p3", "p4", "p5")


@dataclass(frozen=True)
class HeadConfig:
    """Anchor-free point head.  Levels with equal channels share one set of weights (v1 behaviour).

    tower: dw | dense | rep, tower_depth convs per branch (0 = 1x1 outputs directly on the neck feature).
    shared_trunk: one tower for cls+reg (then 1x1 branches) instead of decoupled towers.
    quality: v1-style separate quality logit (score = cls * quality); False = IoU-aware cls (QFL/VFL).
    dist_act: softplus (v1) | relu | exp  applied to raw * exp(scale_level), times stride.
    """

    tower: str = "rep"
    tower_depth: int = 1
    p2_tower: str | None = None     # own (cheaper) tower kind for P2 (None = shared by channel count)
    shared_trunk: bool = False
    quality: bool = False
    dist_act: str = "relu"
    prior_prob: float = 0.01


@dataclass(frozen=True)
class ModelConfig:
    act: str = "relu"
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    neck: NeckConfig = field(default_factory=NeckConfig)
    head: HeadConfig = field(default_factory=HeadConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "ModelConfig":
        bb, nk, hd = d.get("backbone", {}), d.get("neck", {}), d.get("head", {})
        return ModelConfig(
            act=d.get("act", "relu"),
            backbone=BackboneConfig(**{**bb, **{k: tuple(v) for k, v in bb.items() if k in ("widths", "depths")}}),
            neck=NeckConfig(**{**nk, **({"levels": tuple(nk["levels"])} if "levels" in nk else {})}),
            head=HeadConfig(**hd),
        )


# ---- presets -------------------------------------------------------------------------------------------
V1 = ModelConfig(  # exact rc_detector v1 FPN48 (323,546 params) — use act="silu" for the deployed models
    act="silu",
    backbone=BackboneConfig(block="ds", stem=16, widths=(24, 48, 96, 160), depths=(1, 2, 2, 1), expansion=2.0),
    neck=NeckConfig(kind="fpn", channels=48, refine="dw", levels=LEVELS),
    head=HeadConfig(tower="dw", tower_depth=2, quality=True, dist_act="softplus"),
)
D_N = ModelConfig()  # dense RepVGG nano: 16/32/64/128/256, PAN64, P3-P5, decoupled rep tower x1


def _v1(**kw: Any) -> ModelConfig:
    neck = replace(V1.neck, **{k[5:]: v for k, v in kw.items() if k.startswith("neck_")})
    head = replace(V1.head, **{k[5:]: v for k, v in kw.items() if k.startswith("head_")})
    return replace(V1, act=kw.get("act", "relu"), neck=neck, head=head)


def _d(base: ModelConfig = D_N, **kw: Any) -> ModelConfig:
    bb = replace(base.backbone, **{k[3:]: v for k, v in kw.items() if k.startswith("bb_")})
    neck = replace(base.neck, **{k[5:]: v for k, v in kw.items() if k.startswith("neck_")})
    head = replace(base.head, **{k[5:]: v for k, v in kw.items() if k.startswith("head_")})
    return replace(base, act=kw.get("act", base.act), backbone=bb, neck=neck, head=head)


PRESETS: dict[str, ModelConfig] = {
    # v1 lineage (latency anchors / ablations)
    "v1_silu": V1,
    "v1_relu": _v1(),
    "v1_relu_noP2": _v1(neck_levels=("p3", "p4", "p5")),
    "v1_relu_t1": _v1(head_tower_depth=1),
    "v1_relu_noP2_t1": _v1(neck_levels=("p3", "p4", "p5"), head_tower_depth=1),
    # dense ReLU hybrids (v2 candidates)
    "d_n": D_N,
    "d_n_fpn": _d(neck_kind="fpn"),
    "d_n_p2": _d(neck_levels=LEVELS, neck_p2_channels=32),
    "d_n_t2": _d(head_tower_depth=2),
    "d_n_shared": _d(head_shared_trunk=True),
    "d_n_t0": _d(head_tower_depth=0),
    "d_n_dw": _d(neck_refine="dw", head_tower="dw"),
    "d_t": _d(bb_widths=(24, 48, 96, 192), bb_depths=(1, 1, 2, 1), neck_channels=48),
    "d_s": _d(bb_stem=16, bb_widths=(48, 96, 160, 256), bb_depths=(1, 2, 3, 1), neck_channels=80),
    "d_m": _d(bb_stem=24, bb_widths=(64, 128, 192, 320), bb_depths=(1, 2, 3, 2), neck_channels=96),
    "r_n": _d(bb_block="res", bb_depths=(1, 1, 1, 1)),
    "c_n": _d(bb_block="csp", bb_depths=(1, 1, 1, 1)),
    # round 2: cheap-P2 (small objects), dw neck/head on d_t, d_n capacity fill for the 50-70 ms band
    "d_t_dw": _d(bb_widths=(24, 48, 96, 192), bb_depths=(1, 1, 2, 1), neck_channels=48, neck_refine="dw", head_tower="dw"),
    "d_t_p2": _d(bb_widths=(24, 48, 96, 192), bb_depths=(1, 1, 2, 1), neck_channels=48, neck_levels=LEVELS,
                 neck_p2_channels=24, neck_p2_refine="dw", head_p2_tower="dw"),
    "d_n_dw_p2": _d(neck_refine="dw", head_tower="dw", neck_levels=LEVELS, neck_p2_channels=32),
    "d_n_p2dw": _d(neck_levels=LEVELS, neck_p2_channels=24, neck_p2_refine="dw", head_p2_tower="dw"),
    "d_n_dw_s3": _d(bb_depths=(1, 2, 3, 1), neck_refine="dw", head_tower="dw"),
    "d_n_w": _d(bb_widths=(32, 64, 160, 256), bb_depths=(1, 2, 2, 1), neck_channels=64, neck_kind="fpn", head_shared_trunk=True),
}
