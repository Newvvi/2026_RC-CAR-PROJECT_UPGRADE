"""Export rc_detector checkpoints to ONNX (images [1,3,H,W] RGB 0-1 -> boxes [1,N,4] xyxy px, scores [1,N]).
usage: python export_ckpt.py OUT_DIR [--size WxH] ckpt1.pt ckpt2.pt ...
Native training size is used unless --size is given. Prints one JSON line per checkpoint."""
from __future__ import annotations
import json, sys
from pathlib import Path
import torch

SRC = Path(__file__).resolve().parents[3] / "01_model" / "src"
sys.path.insert(0, str(SRC))
from rc_detector.model import PersonDetector  # noqa: E402

STRIDES = (("p2", 4), ("p3", 8), ("p4", 16), ("p5", 32))


class ExportDetector(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor):  # images [1,3,H,W]
        pred = self.model(images)
        all_b, all_s = [], []
        for level, stride in STRIDES:
            o = pred[level]
            cls, q, d = o["class_logits"], o["quality_logits"], o["distances"]  # [B,1,h,w] [B,1,h,w] [B,4,h,w]
            b, (h, w) = cls.shape[0], cls.shape[-2:]
            xs = (torch.arange(w, dtype=d.dtype) + 0.5) * stride
            ys = (torch.arange(h, dtype=d.dtype) + 0.5) * stride
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            px, py = gx.reshape(1, -1), gy.reshape(1, -1)
            dd = d.permute(0, 2, 3, 1).reshape(b, -1, 4)  # [B,h*w,4]
            all_b.append(torch.stack((px - dd[:, :, 0], py - dd[:, :, 1], px + dd[:, :, 2], py + dd[:, :, 3]), dim=2))
            all_s.append(cls[:, 0].sigmoid().reshape(b, -1) * q[:, 0].sigmoid().reshape(b, -1))
        return torch.cat(all_b, 1), torch.cat(all_s, 1)  # [B,N,4], [B,N]


def main() -> None:
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    args = sys.argv[2:]; size = None
    if args and args[0] == "--size":
        size = tuple(int(v) for v in args[1].lower().split("x")); args = args[2:]
    for p in map(Path, args):
        rec: dict = {"ckpt": str(p)}
        try:
            ck = torch.load(p, map_location="cpu", weights_only=False)
            cfg = ck.get("config", {})
            name = str(cfg.get("experiment_name") or p.parent.parent.name)
            W, H = size or (int(cfg.get("image_width", 320)), int(cfg.get("image_height", 240)))
            m = PersonDetector(fpn_channels=int(cfg.get("fpn_channels", 48)),
                               backbone_expansion=float(cfg.get("backbone_expansion", 2.0)))
            m.load_state_dict(ck["model"], strict=True); m.eval()
            f = out / f"{name}_{W}x{H}_fp32.onnx"
            torch.onnx.export(ExportDetector(m).eval(), torch.zeros(1, 3, H, W), str(f), opset_version=17,
                              do_constant_folding=True, input_names=["images"], output_names=["boxes", "scores"],
                              dynamic_axes=None, dynamo=False)
            rec.update(name=name, size=f"{W}x{H}", epoch=ck.get("epoch"), best_map50_95=ck.get("best_map50_95"),
                       fpn=cfg.get("fpn_channels"), exp=cfg.get("backbone_expansion"), onnx=f.name)
        except Exception as e:  # keep going; report the failure
            rec["error"] = f"{type(e).__name__}: {e}"[:300]
        print(json.dumps(rec, default=str), flush=True)


if __name__ == "__main__":
    main()
