"""Ultralytics YOLO baselines / KD teachers driven by the same JSON config (backend: "yolo").

Q1: YOLO is never the deployed model; it is trained only (1) as an accuracy/latency reference and (2) as the
Phase 3 KD teacher.  Same data mix (fixed sampled list), same input size class, matched augmentation strengths;
YOLO's own optimizer defaults.  ReLU variant = model yaml `activation: nn.ReLU()` + leftover SiLU replaced.
Result: <out>/weights/{last,best}.pt (Ultralytics, resumable) and <out>/model.onnx in the boxes/scores contract,
evaluated with the same rc_car_v2-style letterbox evaluation as rc runs -> <out>/done.json.
"""
from __future__ import annotations

import gc
import json
import random
import time
from pathlib import Path

import torch
from torch import nn

from .data import epoch_items, load_index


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
        if getattr(self.head, "end2end", False):    # [B, max_det, 6]: x1 y1 x2 y2 score cls (NMS-free)
            return y[..., :4], y[..., 4]
        return y[:, :4].permute(0, 2, 1), y[:, 4]   # [B, 4+nc, N] -> boxes [B,N,4], scores [B,N]


def _relu_everywhere(m: nn.Module) -> nn.Module:
    for mod in m.modules():
        for cn, child in mod.named_children():
            if isinstance(child, nn.SiLU):
                setattr(mod, cn, nn.ReLU(inplace=True))
    return m


def export_yolo_onnx(pt: Path, w: int, h: int, path: Path, relu: bool, opset: int = 17) -> dict:
    from ultralytics import YOLO
    m = YOLO(str(pt)).model.float().cpu()
    if relu:
        _relu_everywhere(m)
    m = m.fuse(verbose=False).eval()
    head = m.model[-1]
    head.export, head.format, head.dynamic = True, "onnx", False
    if hasattr(head, "xyxy"):
        head.xyxy = True
    wrap = YoloWrapper(m).eval()
    torch.onnx.export(wrap, torch.zeros(1, 3, h, w), str(path), opset_version=opset, do_constant_folding=True,
                      input_names=["images"], output_names=["boxes", "scores"], dynamo=False)
    return {"onnx": path.name, "params": sum(p.numel() for p in m.parameters())}


def train_yolo(cfg: dict, root: Path, out: Path, device: str) -> dict:
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.nn.tasks import yaml_model_load
    from ultralytics.utils import YAML   # Ultralytics' own YAML (no PyYAML dependency in 8.4)

    from .train import evaluate_onnx

    y, t, d = cfg["yolo"], cfg["train"], cfg["data"]
    W, H = cfg["input"]["w"], cfg["input"]["h"]
    relu = y["act"] == "relu"
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    t_run = time.time()
    entries = load_index(root)
    tr = [e for e in entries if e.src in ("v1_train", "coco", "coco_neg")]
    va = [e for e in entries if e.src == d["val_split"]]
    if d.get("limit"):
        tr, va = tr[: d["limit"]], va[: d["limit"]]
    last = out / "weights" / "last.pt"

    class RcTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):  # noqa: ANN001 - Ultralytics signature
            m = super().get_model(cfg, weights, verbose)
            return _relu_everywhere(m) if relu else m

    dev = 0 if device.startswith("cuda") else "cpu"
    mem = resource_args(cfg)
    if last.exists() and _unfinished(out, t["epochs"]):
        # last.pt stores the old train_args (e.g. cache='ram', workers=2); Ultralytics only lets a whitelisted set of
        # keys (cache, workers, device, ...) override them on resume, so pass ours explicitly.
        print(f"resuming Ultralytics run from {last} with {mem}", flush=True)
        model = YOLO(str(last))
        model.train(resume=True, trainer=RcTrainer, device=dev, **mem)
        _release(model)
    elif not last.exists():
        # fixed sampled training list with the same COCO mix as rc runs (absolute paths)
        items = epoch_items(tr, d["coco_ratio"], d["neg_ratio"], d["samples_per_epoch"], random.Random(t["seed"]))
        (out / "train_list.txt").write_text("\n".join(str((root / tr[i].img).resolve()) for i in items) + "\n")
        (out / "val_list.txt").write_text("\n".join(str((root / e.img).resolve()) for e in va) + "\n")
        YAML.save(out / "data.yaml", {"path": str(root.resolve()), "train": str(out / "train_list.txt"),
                                      "val": str(out / "val_list.txt"), "names": {0: "person"}})
        md = yaml_model_load(f"{y['arch']}.yaml")
        md["nc"] = 1
        if relu:
            md["activation"] = "nn.ReLU()"
        md.pop("yaml_file", None)
        model_yaml = out / f"{y['arch']}_{y['act']}.yaml"           # file stem keeps the scale letter (yolo26n_...)
        YAML.save(model_yaml, md)
        model = YOLO(str(model_yaml))
        model.train(trainer=RcTrainer, device=dev, **yolo_train_args(cfg, out))
        _release(model)
    best = out / "weights" / "best.pt"
    if not best.exists():
        raise SystemExit(f"{best} missing: training did not finish")
    yw, yh = -(-W // 32) * 32, -(-H // 32) * 32                       # YOLO needs multiples of 32 (320x240 -> 320x256)
    info = export_yolo_onnx(best, yw, yh, out / "model.onnx", relu, cfg["export"]["opset"])
    m = evaluate_onnx(out / "model.onnx", root, va, workers=mem["workers"])
    done = {"name": cfg["name"], "backend": "yolo", "arch": y["arch"], "act": y["act"], "pretrained": y["pretrained"],
            "input": f"{yw}x{yh}", "epochs": t["epochs"], **{f"val_{k}": v for k, v in m.items()}, **info,
            "hours": round((time.time() - t_run) / 3600, 3)}
    (out / "done.json").write_text(json.dumps(done, indent=1), encoding="utf-8")
    print("DONE " + json.dumps({k: done[k] for k in ("name", "val_map50_95", "val_best_f1", "onnx")}), flush=True)
    return done


def _cache_value(v: object) -> bool | str:
    """JSON/--set cache value -> Ultralytics `cache`: False | "ram" | "disk".  "False"/"none"/""/0 -> False."""
    if isinstance(v, str):
        v = v.strip().lower()
        if v in ("", "false", "none", "null", "0", "no", "off"):
            return False
        if v in ("true", "1", "yes", "on"):
            return "ram"
        if v not in ("ram", "disk"):
            raise ValueError(f"yolo.cache must be false | ram | disk, got {v!r}")
        return v
    return "ram" if v else False


def resource_args(cfg: dict) -> dict:
    """Memory-relevant Ultralytics args.  Defaults (no key) = cache off, 1 worker (Colab 12.7 GB RAM)."""
    return {"cache": _cache_value(cfg["yolo"].get("cache", False)), "workers": int(cfg["data"].get("workers", 1))}


def yolo_train_args(cfg: dict, out: Path) -> dict:
    """Ultralytics train() kwargs for a fresh run (without trainer/device)."""
    y, t, A = cfg["yolo"], cfg["train"], cfg["aug"]
    W, H = cfg["input"]["w"], cfg["input"]["h"]
    hsv = A["hsv"]
    return dict(data=str(out / "data.yaml"), epochs=t["epochs"], imgsz=max(W, H), batch=t["batch"],
                project=str(out.parent), name=out.name, exist_ok=True,
                pretrained=f"{y['arch']}.pt" if y["pretrained"] else False, amp=bool(t["amp"]), cos_lr=True,
                warmup_epochs=t["warmup_epochs"], close_mosaic=A["close_mosaic"], mosaic=A["mosaic"],
                scale=0.5, translate=A["translate"], fliplr=A["flip"], hsv_h=hsv[0], hsv_s=hsv[1], hsv_v=hsv[2],
                seed=t["seed"], deterministic=False, plots=False, val=True, patience=0, verbose=True,
                **resource_args(cfg))


def _release(model: object) -> None:
    """Drop the Ultralytics trainer (dataloaders, dataset buffers, EMA) before export/eval or the next run."""
    tr = getattr(model, "trainer", None)
    if tr is not None:
        for name in ("train_loader", "test_loader"):
            dl = getattr(tr, name, None)
            if dl is not None and hasattr(dl, "close"):
                try:
                    dl.close()
                except Exception:  # noqa: BLE001 - best-effort worker shutdown
                    pass
            setattr(tr, name, None)
        for name in ("model", "ema", "optimizer", "validator"):
            setattr(tr, name, None)
        model.trainer = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _unfinished(out: Path, epochs: int) -> bool:
    """Ultralytics results.csv has one row per finished epoch."""
    rc = out / "results.csv"
    if not rc.exists():
        return True
    return len([ln for ln in rc.read_text().splitlines()[1:] if ln.strip()]) < epochs
