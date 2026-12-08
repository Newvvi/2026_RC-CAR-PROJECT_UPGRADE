"""Export UNTRAINED latency probes (rc_detector v2 presets + Ultralytics YOLO baselines) to ONNX.

Weights are random -> files are ONLY for timing on the Pi 4 (rc_bench).  Every file follows the zoo contract:
input `images` [1,3,H,W] -> `boxes` [1,N,4] xyxy px, `scores` [1,N], opset 17, fixed shape.
usage: python export_probes.py OUT_DIR --sizes 320x240,384x288 [--own a,b|all] [--yolo yolov8n,yolo11n,yolo26n]
       [--yolo-acts silu,relu]
Writes OUT_DIR/manifest.json (params, ONNX-graph conv+matmul MACs, N per file)."""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import numpy_helper, shape_inference
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from rc_detector_v2 import PRESETS, Detector, ExportWrapper, count_params, reparameterize  # noqa: E402


def onnx_macs(path: Path) -> int:
    """Conv + MatMul/Gemm multiply-accumulates of one ONNX model (same rule for every model, incl. zoo files).

    Shapes are read by actually running the graph in ONNX Runtime with every Conv/MatMul tensor exposed as an
    output (static shape inference breaks at traced Resize sizes)."""
    import onnxruntime as ort

    m = onnx.load(str(path))
    inits = {i.name: numpy_helper.to_array(i).shape for i in m.graph.initializer}
    nodes = [n for n in m.graph.node if n.op_type in ("Conv", "MatMul", "Gemm")]
    want = {t for n in nodes for t in (n.output[0], *n.input[:2]) if t not in inits}
    have = {o.name for o in m.graph.output}
    for t in sorted(want - have):
        m.graph.output.append(onnx.ValueInfoProto(name=t))
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    s = ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])
    inp = s.get_inputs()[0]
    outs = s.run(None, {inp.name: np.zeros([d if isinstance(d, int) else 1 for d in inp.shape], np.float32)})
    shapes = {o.name: v.shape for o, v in zip(s.get_outputs(), outs)}
    total = 0
    for n in nodes:
        out = shapes[n.output[0]]
        if n.op_type == "Conv":
            _co, ci_g, kh, kw = inits.get(n.input[1]) or shapes[n.input[1]]   # weight may be a Constant node
            total += int(np.prod(out[1:])) * ci_g * kh * kw          # per image
        else:
            a = shapes.get(n.input[0]) or inits.get(n.input[0])
            total += int(np.prod(out)) * int(a[-1])
    return total


def export(module: nn.Module, f: Path, h: int, w: int) -> None:
    torch.onnx.export(module.eval(), torch.zeros(1, 3, h, w), str(f), opset_version=17, do_constant_folding=True,
                      input_names=["images"], output_names=["boxes", "scores"], dynamo=False)


class YoloWrapper(nn.Module):
    """Ultralytics DetectionModel (export mode) -> boxes [1,N,4] xyxy, scores [1,N] (class 0)."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self.head = model.model[-1]

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y = self.model(images)
        if isinstance(y, (list, tuple)):
            y = y[0]
        if self.head.end2end:                       # [B, max_det, 6]: x1 y1 x2 y2 score cls  (NMS-free, top-k)
            return y[..., :4], y[..., 4]
        return y[:, :4].permute(0, 2, 1), y[:, 4]   # [B, 4+nc, N] with xyxy boxes (head.xyxy=True)


def build_yolo(name: str, act: str) -> nn.Module:
    from ultralytics.nn.modules import Conv
    from ultralytics.nn.tasks import DetectionModel

    Conv.default_act = nn.ReLU() if act == "relu" else nn.SiLU()
    m = DetectionModel(f"{name}.yaml", nc=1, verbose=False)
    Conv.default_act = nn.SiLU()
    if act == "relu":                              # catch any SiLU created outside Conv
        for mod in m.modules():
            for cn, child in mod.named_children():
                if isinstance(child, nn.SiLU):
                    setattr(mod, cn, nn.ReLU())
    m = m.fuse(verbose=False).eval()
    head = m.model[-1]
    head.export, head.format, head.dynamic = True, "onnx", False
    if hasattr(head, "xyxy"):
        head.xyxy = True
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--sizes", default="320x240,384x288")
    ap.add_argument("--own", default="all")
    ap.add_argument("--yolo", default="")
    ap.add_argument("--yolo-acts", default="silu,relu")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    sizes = [tuple(int(v) for v in s.split("x")) for s in a.sizes.split(",") if s]
    own = list(PRESETS) if a.own == "all" else [s for s in a.own.split(",") if s]
    man_path = a.out / "manifest.json"
    manifest = json.loads(man_path.read_text()) if man_path.exists() else {}
    for w, h in sizes:
        for name in own:
            cfg = PRESETS[name]
            m = reparameterize(copy.deepcopy(Detector(cfg).eval()))
            f = a.out / f"{name}_{w}x{h}.onnx"
            export(ExportWrapper(m), f, h, w)
            manifest[f.name] = {"name": name, "family": "rc_v2", "act": cfg.act, "size": f"{w}x{h}",
                                "params": count_params(m), "macs": onnx_macs(f), "cfg": cfg.to_dict()}
            print(f.name, manifest[f.name]["params"], f"{manifest[f.name]['macs'] / 1e6:.0f}M", flush=True)
            man_path.write_text(json.dumps(manifest, indent=1))
        # YOLO needs multiples of 32 (concat after 2x upsample); Ultralytics pads 320x240 -> 320x256 the same way
        yw, yh = -(-w // 32) * 32, -(-h // 32) * 32
        for y in [s for s in a.yolo.split(",") if s]:
            for act in a.yolo_acts.split(","):
                m = build_yolo(y, act)
                f = a.out / f"{y}_{act}_{yw}x{yh}.onnx"
                export(YoloWrapper(m), f, yh, yw)
                manifest[f.name] = {"name": f"{y}_{act}", "family": "yolo", "act": act, "size": f"{yw}x{yh}",
                                    "camera_size": f"{w}x{h}", "params": count_params(m), "macs": onnx_macs(f)}
                print(f.name, manifest[f.name]["params"], f"{manifest[f.name]['macs'] / 1e6:.0f}M", flush=True)
                man_path.write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
