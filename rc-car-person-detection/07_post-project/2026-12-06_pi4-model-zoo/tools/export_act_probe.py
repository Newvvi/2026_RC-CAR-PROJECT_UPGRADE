"""Latency probe: export the FPN48 detector with SiLU replaced by another activation.
Weights are random/untrained -> ONLY for timing on the Pi (accuracy needs retraining).
usage: python export_act_probe.py OUT_DIR WxH act1,act2   (act: silu|relu|relu6|hardswish)"""
import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_ckpt import ExportDetector, PersonDetector  # noqa: E402

ACTS = {"silu": torch.nn.SiLU, "relu": torch.nn.ReLU, "relu6": torch.nn.ReLU6, "hardswish": torch.nn.Hardswish}


def swap(mod: torch.nn.Module, act: type) -> None:
    for n, c in mod.named_children():
        if isinstance(c, torch.nn.SiLU): setattr(mod, n, act())
        else: swap(c, act)


out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
W, H = (int(v) for v in sys.argv[2].split("x"))
for a in sys.argv[3].split(","):
    m = PersonDetector(fpn_channels=48, backbone_expansion=2.0).eval(); swap(m, ACTS[a])
    f = out / f"probe_{a}_{W}x{H}.onnx"
    torch.onnx.export(ExportDetector(m).eval(), torch.zeros(1, 3, H, W), str(f), opset_version=17, do_constant_folding=True,
                      input_names=["images"], output_names=["boxes", "scores"], dynamo=False)
    print(f)
