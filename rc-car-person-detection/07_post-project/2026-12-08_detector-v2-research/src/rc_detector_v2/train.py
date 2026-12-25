"""Unified trainer: one JSON config controls model (rc preset or YOLO baseline), input size, data mix, augmentation,
optimizer/EMA/warmup-cosine, loss (QFL + CIoU, TAL), KD and export.  See configs/README.md for every key.

  python -m rc_detector_v2.train --config configs/p1_A.json --data /content/data/rc_v2_data --out /content/drive/MyDrive/rc_v2/runs/p1_A

Auto-resume: if <out>/last.pt exists the run continues from the next epoch (optimizer, EMA, scaler, best, RNG).
Every epoch: last.pt (atomic), log.jsonl, best.pt on best validation mAP50:95 (EMA weights).
Fine-tuning (train.init = a best.pt, configs/oh_ft_*.json): see finetune.py; runs without train.init are unchanged.
At the end: best EMA -> RepConv reparam -> ONNX (boxes/scores contract) + ORT parity check -> done.json.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .blocks import reparameterize
from . import finetune as ft
from .config import PRESETS, ModelConfig
from .data import (Entry, TrainDataset, ValCache, ValDataset, build_jpeg_cache, collate_train, collate_val, epoch_items,
                   load_index, mix_items, preload_labels, seed_worker)
from .evaluation import GroupEval, ImageRecord, slices_for, to_ref
from .loss import DetLoss
from .model import Detector, ExportWrapper, count_params


# ---- config -------------------------------------------------------------------------------------------------
def deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def load_config(path: Path) -> dict:
    """JSON with optional "base": "other.json" (relative to this file), merged recursively."""
    c = json.loads(Path(path).read_text(encoding="utf-8"))
    if "base" in c:
        base = load_config(Path(path).parent / c.pop("base"))
        c = deep_merge(base, c)
    return c


def model_config(cfg: dict) -> ModelConfig:
    m = cfg["model"]
    base = PRESETS[m["preset"]].to_dict()
    return ModelConfig.from_dict(deep_merge(base, m.get("overrides", {})))


# ---- EMA / optimizer / schedule ------------------------------------------------------------------------------
class ModelEMA:
    """exponential moving average of weights with warm-up ramp d = decay * (1 - exp(-updates / tau))."""

    def __init__(self, model: nn.Module, decay: float, tau: float, updates: int = 0) -> None:
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay, self.tau, self.updates = decay, tau, updates

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = self.decay * (1 - math.exp(-self.updates / self.tau))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])


def make_optimizer(model: nn.Module, t: dict) -> torch.optim.Optimizer:
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (decay if p.ndim > 1 and "scales" not in n else no_decay).append(p)
    groups = [{"params": decay, "weight_decay": t["weight_decay"]}, {"params": no_decay, "weight_decay": 0.0}]
    if t["optimizer"] == "sgd":
        return torch.optim.SGD(groups, lr=t["lr"], momentum=t["momentum"], nesterov=True)
    if t["optimizer"] == "adamw":
        return torch.optim.AdamW(groups, lr=t["lr"], betas=(t["momentum"], 0.999))
    raise ValueError(f"unknown optimizer {t['optimizer']!r}")


def lr_factor(it: int, warm_it: int, total_it: int, final: float) -> float:
    """linear warm-up to 1, then cosine to `final`."""
    if it < warm_it:
        return (it + 1) / warm_it
    p = (it - warm_it) / max(total_it - warm_it, 1)
    return final + (1 - final) * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))


def set_lr(opt: torch.optim.Optimizer, t: dict, it: int, warm_it: int, total_it: int) -> float:
    f = lr_factor(it, warm_it, total_it, t["lr_final"])
    lr = t["lr"] * f
    for gi, g in enumerate(opt.param_groups):
        if it < warm_it and gi == 1:            # biases / BN: start high and come down (YOLO-style)
            w = it / warm_it
            g["lr"] = t["warmup_bias_lr"] * (1 - w) + lr * w
        else:
            g["lr"] = lr
        if "momentum" in g and it < warm_it:
            g["momentum"] = 0.8 + (t["momentum"] - 0.8) * it / warm_it
    return lr


# ---- validation -----------------------------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model: nn.Module, vc: ValCache, device: torch.device, batch: int = 32, op_thr: float | None = None) -> dict[str, float]:
    """rc_car_v2 letterbox (cached) -> boxes/scores -> conf 0.05, NMS 0.5, top 100 -> source px (clamped) -> 448x336 ref.
    op_thr: fixed operating threshold for precision/recall/f1 (None = best-F1 threshold)."""
    import torchvision
    model.eval()
    wrap = ExportWrapper(model)
    recs = []
    for i0 in range(0, len(vc.gts), batch):
        x = vc.images[i0:i0 + batch].to(device, non_blocking=True).float() / 255.0   # [B,3,H,W]
        boxes, scores = wrap(x)                                                     # [B,N,4], [B,N]
        sl = slice(i0, i0 + batch)
        for b, s, gt, lb, (w0, h0) in zip(boxes.float(), scores.float(), vc.gts[sl], vc.lbs[sl], vc.sizes[sl]):
            k = s >= 0.05
            b, s = b[k], s[k]
            keep = torchvision.ops.nms(b, s, 0.5)[:100]
            det = to_ref(lb.to_source(b[keep].cpu().numpy()), w0, h0)
            recs.append(ImageRecord(group=str(len(recs)), gt=to_ref(gt, w0, h0), det=det, scores=s[keep].cpu().numpy(),
                                    gt_slices=slices_for(gt, w0, h0)))
    return GroupEval(recs).metrics(op_thr=op_thr)


def evaluate_onnx(path: Path, root: Path, entries: list[Entry], workers: int = 2, threads: int = 0) -> dict[str, float]:
    """Same protocol as evaluate(), but through ONNX Runtime CPU (what the Pi runs) -> deployment-faithful numbers."""
    import onnxruntime as ort
    import torch
    import torchvision
    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
    se = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    _, _, h, w = se.get_inputs()[0].shape
    dl = DataLoader(ValDataset(root, entries, w, h), batch_size=1, num_workers=workers, collate_fn=collate_val,
                    worker_init_fn=seed_worker)
    recs = []
    for imgs, gts, lbs, sizes in dl:
        b, s = se.run(None, {"images": imgs.float().numpy() / 255.0})
        b, s = torch.from_numpy(b[0]).float(), torch.from_numpy(s[0]).float()       # [N,4], [N]
        k = s >= 0.05
        b, s = b[k], s[k]
        keep = torchvision.ops.nms(b, s, 0.5)[:100]
        (w0, h0), gt, lb = sizes[0], gts[0], lbs[0]
        recs.append(ImageRecord(group=str(len(recs)), gt=to_ref(gt, w0, h0), det=to_ref(lb.to_source(b[keep].numpy()), w0, h0),
                                scores=s[keep].numpy(), gt_slices=slices_for(gt, w0, h0)))
    return GroupEval(recs).metrics()


# ---- export ---------------------------------------------------------------------------------------------------
def export_onnx(mcfg: ModelConfig, state: dict, w: int, h: int, path: Path, opset: int = 17) -> dict[str, Any]:
    m = Detector(mcfg)
    m.load_state_dict(state)
    m = reparameterize(m.eval())
    wrap = ExportWrapper(m).eval()
    x = torch.rand(1, 3, h, w)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(wrap, x, str(path), opset_version=opset, do_constant_folding=True, input_names=["images"],
                      output_names=["boxes", "scores"], dynamo=False)
    import onnxruntime as ort
    se = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    ob, os_ = se.run(None, {"images": x.numpy()})
    with torch.no_grad():
        tb, ts = wrap(x)
    return {"onnx": path.name, "params": count_params(m), "max_abs_diff_boxes": float(np.abs(ob - tb.numpy()).max()),
            "max_abs_diff_scores": float(np.abs(os_ - ts.numpy()).max())}


# ---- main loop ------------------------------------------------------------------------------------------------
def save_atomic(obj: Any, path: Path) -> None:
    tmp = Path(os.environ.get("TMPDIR", "/tmp" if os.name != "nt" else os.environ.get("TEMP", "."))) / f"_{path.name}.{os.getpid()}"
    torch.save(obj, tmp)
    shutil.move(str(tmp), str(path))


def train_rc(cfg: dict, root: Path, out: Path, device: torch.device, max_hours: float = 0.0) -> dict:
    t_cfg, d_cfg, A = cfg["train"], cfg["data"], cfg["aug"]
    W, H = cfg["input"]["w"], cfg["input"]["h"]
    seed = t_cfg["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    entries = load_index(root)
    lim = d_cfg.get("limit", 0)
    init = t_cfg.get("init") or ""               # fine-tuning start weights ("" = train from scratch, as before)
    mix = d_cfg.get("mix") or None               # {source: share of the epoch}; None = v1 + coco_ratio / neg_ratio
    tr_src = set(mix) if mix else {"v1_train", "coco", "coco_neg"}
    tr = [e for e in entries if e.src in tr_src]
    va = [e for e in entries if e.src == d_cfg["val_split"]]
    guard = [e for e in entries if e.src == d_cfg["guard_split"]] if d_cfg.get("guard_split") else []
    if lim:                                     # smoke tests: first `lim` images of each source
        cnt: dict[str, int] = {}
        sub = []
        for e in tr:
            if cnt.get(e.src, 0) < lim:
                sub.append(e)
                cnt[e.src] = cnt.get(e.src, 0) + 1
        tr, va, guard = sub, va[:lim], guard[:lim]
    if not tr or not va:
        raise SystemExit(f"no training ({len(tr)}) or validation ({len(va)}) images under {root}")
    kd = None
    if cfg["kd"]["enabled"]:
        kp = Path(cfg["kd"]["labels"])
        kd = json.loads((kp if kp.is_absolute() else root / kp).read_text(encoding="utf-8"))
    mcfg = model_config(cfg)
    model = Detector(mcfg).to(device)
    if init:                                     # before the slow data prep: a wrong file must fail in seconds, not CU
        init_sha = ft.load_init(model, mcfg, Path(init), t_cfg.get("init_sha256") or "")
    t_prep = time.time()
    labels = preload_labels(root, tr)
    cache = None
    if d_cfg.get("cache", "jpeg") == "jpeg":
        cdir = Path(d_cfg["cache_dir"]) if d_cfg.get("cache_dir") else root.parent / "_cache"
        cache = build_jpeg_cache(root, tr, W, H, cdir, workers=max(2, (os.cpu_count() or 2)))
    vc = ValCache(root, va, W, H, workers=max(2, (os.cpu_count() or 2)))
    vg = ValCache(root, guard, W, H, workers=max(2, (os.cpu_count() or 2))) if guard else None
    print(f"data prep {time.time() - t_prep:.0f} s (labels, {'jpeg cache' if cache else 'no cache'}, val cache {len(va)})", flush=True)
    ds = TrainDataset(root, tr, W, H, A, d_cfg["min_box_px"], kd, labels=labels, cache=cache)
    loss_fn = DetLoss({**cfg["loss"], "_kd": cfg["kd"] if cfg["kd"]["enabled"] else None}, model.head.strides)
    opt = make_optimizer(model, t_cfg)
    ema = ModelEMA(model, t_cfg["ema"], t_cfg["ema_tau"])
    amp = bool(t_cfg["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    E = t_cfg["epochs"]
    start, best, best_ep = 0, -1.0, -1
    out.mkdir(parents=True, exist_ok=True)
    last = out / "last.pt"
    guard_base: float | None = None              # old-domain mAP of the start weights (forgetting guard)
    best_any = -1.0                              # best score with the guard ignored -> best_any.pt (nothing paid for is lost)
    if init and last.exists():                   # fine-tuning: keep the first config.json, log the resume separately
        ft.check_resume(torch.load(last, map_location="cpu", weights_only=False), cfg, init_sha, out)
    else:
        (out / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); ema.ema.load_state_dict(ck["ema"]); ema.updates = ck["ema_updates"]
        opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        start, best, best_ep = ck["epoch"] + 1, ck["best"], ck["best_epoch"]
        guard_base, best_any = ck.get("guard_base"), ck.get("best_any", -1.0)
        print(f"resumed from {last}: continuing with epoch {start + 1}/{E} (best {'score' if init else 'mAP'} {best:.4f} @ {best_ep})", flush=True)

    def sample(rng: random.Random) -> list[int]:
        if mix:
            return mix_items(tr, mix, d_cfg["samples_per_epoch"], rng)
        return epoch_items(tr, d_cfg["coco_ratio"], d_cfg["neg_ratio"], d_cfg["samples_per_epoch"], rng)

    def validate(ep_no: int) -> dict:
        """EMA weights on val_split (+ guard_split) -> log fields; writes best.pt when this epoch is the best so far"""
        nonlocal best, best_ep, guard_base, best_any
        m = evaluate(ema.ema, vc, device, op_thr=t_cfg.get("select_thr"))
        rec = {f"val_{k}": v for k, v in m.items() if k in ("map50_95", "ap50", "ap75", "best_f1", "recall@p0.75",
                                                            "recall_small_16_32", "foot_err_median", "op_thr")}
        score, ok = m["map50_95"], True
        if t_cfg.get("select_thr") is not None:                  # fixed-threshold selection (what the exhibition runs)
            rec.update({f"val_{k}": m[k] for k in ("precision", "recall", "f1")})
            score = m["f1"] + 0.01 * m["map50_95"]               # mAP only breaks ties
        if vg is not None:
            g_map = evaluate(ema.ema, vg, device)["map50_95"]
            guard_base = g_map if guard_base is None else guard_base
            ok = g_map >= guard_base - t_cfg["guard_max_drop"]
            rec.update(guard_map50_95=g_map, guard_drop=guard_base - g_map, guard_ok=ok)
        state = {"model_cfg": mcfg.to_dict(), "ema": ema.ema.state_dict(), "epoch": ep_no, "metrics": m, "input": [W, H]}
        if ok and score > best:
            best, best_ep = score, ep_no
            save_atomic(state, out / "best.pt")
        if vg is not None and score > best_any:
            best_any = score
            save_atomic(state, out / "best_any.pt")
        return rec

    if init and start == 0:                      # epoch 0 = the start weights: best.pt can never end up worse than them
        rec = validate(0)
        with open(out / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"epoch": 0, "init": Path(init).name, "init_sha256": init_sha, **rec}) + "\n")
        print("epoch 0 (start weights): " + " ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items()), flush=True)
    n_items = len(sample(random.Random(0)))
    steps = max(1, n_items // t_cfg["batch"])
    total_it, warm_it = E * steps, max(1, int(t_cfg["warmup_epochs"] * steps))
    print(f"model {mcfg_name(cfg)} params {count_params(model):,} | input {W}x{H} | train imgs {len(tr)} "
          f"(epoch {n_items} samples, {steps} steps x {t_cfg['batch']}) | val {len(va)} | device {device} amp {amp}", flush=True)
    t_run = time.time()
    for ep in range(start, E):
        t0 = time.time()
        rng = random.Random(seed * 1000 + ep)
        items = sample(rng)
        ds.set_epoch(items, mosaic_on=ep < E - A["close_mosaic"], epoch=ep)
        g = torch.Generator(); g.manual_seed(seed * 1000 + ep)
        dl = DataLoader(ds, batch_size=t_cfg["batch"], shuffle=False, drop_last=True, num_workers=d_cfg["workers"],
                        collate_fn=collate_train, worker_init_fn=seed_worker, generator=g, pin_memory=device.type == "cuda",
                        persistent_workers=False, prefetch_factor=4 if d_cfg["workers"] else None)
        model.train()
        agg: dict[str, float] = {}
        nb = 0
        for bi, batch in enumerate(dl):
            it = ep * steps + bi
            lr = set_lr(opt, t_cfg, it, warm_it, total_it)
            imgs = batch["images"].to(device, non_blocking=True).float() / 255.0        # [B,3,H,W]
            b = {k: v.to(device, non_blocking=True) for k, v in batch.items() if k != "images"}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                pred = model(imgs)
            loss, logs = loss_fn(pred, b)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), t_cfg["grad_clip"])
            scaler.step(opt); scaler.update()
            ema.update(model)
            for k, v in logs.items():
                agg[k] = agg.get(k, 0.0) + v
            nb += 1
            if not math.isfinite(float(loss)):
                raise FloatingPointError(f"non-finite loss at epoch {ep} step {bi}: {logs}")
            if bi % max(1, steps // 5) == 0:
                print(f"  ep {ep + 1}/{E} step {bi}/{steps} loss {float(loss):.4f} lr {lr:.5f} "
                      + " ".join(f"{k} {v:.3f}" for k, v in logs.items()), flush=True)
        rec = {"epoch": ep + 1, "lr": lr, "train_sec": round(time.time() - t0, 1), **{k: v / max(nb, 1) for k, v in agg.items()}}
        if (ep + 1) % t_cfg["eval_every"] == 0 or ep >= E - t_cfg["eval_last"]:
            t1 = time.time()
            rec.update(validate(ep + 1))
            rec["val_sec"] = round(time.time() - t1, 1)
        with open(out / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        save_atomic({"model": model.state_dict(), "ema": ema.ema.state_dict(), "ema_updates": ema.updates,
                     "opt": opt.state_dict(), "scaler": scaler.state_dict(), "epoch": ep, "best": best, "best_epoch": best_ep,
                     "cfg": cfg, **({"guard_base": guard_base, "best_any": best_any, "init_sha256": init_sha} if init else {})}, last)
        print(f"epoch {ep + 1}/{E} done: " + " ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items())
              + f" | best {best:.4f} @ {best_ep}", flush=True)
        ep_h = (time.time() - t0) / 3600
        print(f"  projected: {ep_h * (E - ep - 1):.2f} h left for this run (~{ep_h * (E - ep - 1) * 1.2:.2f} CU on T4)", flush=True)
        if max_hours and (time.time() - t_run) / 3600 > max_hours and ep + 1 < E:
            print(f"time budget {max_hours} h reached after epoch {ep + 1}: stopping (resume later)", flush=True)
            return {"status": "paused", "epoch": ep + 1}
    ck = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    info = export_onnx(mcfg, ck["ema"], W, H, out / "model.onnx", cfg["export"]["opset"])
    om = evaluate_onnx(out / "model.onnx", root, va, workers=d_cfg["workers"])
    info.update({f"onnx_val_{k}": om[k] for k in ("map50_95", "ap50", "best_f1", "recall@p0.75")})
    done = {"name": cfg["name"], "backend": "rc", "preset": cfg["model"]["preset"], "input": f"{W}x{H}", "best_epoch": ck["epoch"],
            "epochs": E, **{f"val_{k}": v for k, v in ck["metrics"].items()}, **info,
            "hours": round((time.time() - t_run) / 3600, 3)}
    (out / "done.json").write_text(json.dumps(done, indent=1), encoding="utf-8")
    print("DONE " + json.dumps({k: done[k] for k in ("name", "best_epoch", "val_map50_95", "val_best_f1", "onnx", "max_abs_diff_scores")}), flush=True)
    return done


def mcfg_name(cfg: dict) -> str:
    return cfg["model"]["preset"] if cfg["backend"] == "rc" else f"{cfg['yolo']['arch']}_{cfg['yolo']['act']}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=None, help="data root (overrides config data.root)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-hours", type=float, default=0.0, help="pause (resumable) after this many hours")
    ap.add_argument("--set", action="append", default=[], help="override, e.g. --set train.epochs=1 --set data.limit=10")
    ap.add_argument("--dry-run", action="store_true", help="print the resolved config / Ultralytics args and exit")
    ap.add_argument("--fresh", action="store_true", help="unfinished run: delete its checkpoints/logs and start over "
                    "(once: a marker makes later --fresh calls resume; delete <out>/.fresh_applied to reset again)")
    a = ap.parse_args()
    cfg = apply_overrides(load_config(a.config), a.set)
    root = a.data or Path(cfg["data"]["root"])
    if a.dry_run:
        print_resolved(cfg, a.out)
        return
    if (a.out / "done.json").exists():
        print(f"{a.out}/done.json exists: nothing to do", flush=True)
        return
    if a.fresh:
        reset_run(a.out)
    print_resolved(cfg, a.out)
    try:
        if cfg["backend"] == "yolo":
            from .yolo_backend import train_yolo
            train_yolo(cfg, root, a.out, a.device)
        else:
            train_rc(cfg, root, a.out, torch.device(a.device), a.max_hours)
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---- CLI overrides / run management ---------------------------------------------------------------------------
# Common mistakes mapped to the real key (the trainer reads yolo.cache and data.workers only).
ALIASES = {"train.cache": "yolo.cache", "data.cache_ultralytics": "yolo.cache", "train.workers": "data.workers",
           "yolo.workers": "data.workers"}
# read with .get() by train_rc, absent from base.json (the second line only matters for fine-tuning runs)
OPTIONAL_KEYS = {"data.cache", "data.cache_dir",
                 "train.init", "train.init_sha256", "train.select_thr", "train.guard_max_drop", "data.mix", "data.guard_split"}
MODEL_SECTIONS = ("act", "backbone", "neck", "head")  # model.overrides.* (fields inside are checked by model_config)
FRESH_MARK = ".fresh_applied"


def _parse_value(v: str) -> Any:
    try:
        return json.loads(v)
    except json.JSONDecodeError:
        low = v.strip().lower()
        return {"true": True, "false": False, "none": None, "null": None}.get(low, v)


def apply_overrides(cfg: dict, sets: list[str]) -> dict:
    """--set a.b=v.  Unknown keys are an error (a typo used to be silently added and ignored)."""
    for kv in sets:
        if "=" not in kv:
            raise SystemExit(f"--set {kv!r}: expected key=value")
        k, v = kv.split("=", 1)
        k = k.strip()
        if k in ALIASES:
            print(f"--set {k} -> {ALIASES[k]}", flush=True)
            k = ALIASES[k]
        *path, leaf = k.split(".")
        free = path[:2] == ["model", "overrides"]   # partial ModelConfig: keys may be absent from base.json
        if free and (path[2:3] or [leaf])[0] not in MODEL_SECTIONS:
            raise SystemExit(f"--set {kv!r}: model.overrides takes {MODEL_SECTIONS}, e.g. model.overrides.neck.channels=56")
        d = cfg
        for i, p in enumerate(path):
            if free and i >= 2:
                d.setdefault(p, {})
            if not isinstance(d.get(p), dict):
                raise SystemExit(f"--set {kv!r}: unknown config section {p!r}")
            d = d[p]
        if not free and leaf not in d and k not in OPTIONAL_KEYS:
            raise SystemExit(f"--set {kv!r}: unknown key {k!r} (sections: {sorted(cfg)}; "
                             f"cache -> yolo.cache, workers -> data.workers)")
        d[leaf] = _parse_value(v)
    return cfg


def print_resolved(cfg: dict, out: Path) -> None:
    """One greppable line with the memory-relevant settings, plus the full Ultralytics kwargs for YOLO runs."""
    if cfg["backend"] == "yolo":
        from .yolo_backend import resource_args, yolo_train_args
        mem = resource_args(cfg)
        print(f"RESOLVED {cfg['name']}: backend yolo cache={mem['cache']} workers={mem['workers']} "
              f"batch={cfg['train']['batch']} epochs={cfg['train']['epochs']}", flush=True)
        print("  ultralytics fresh: " + json.dumps(yolo_train_args(cfg, out.resolve()), default=str), flush=True)
        print("  ultralytics resume overrides: " + json.dumps(mem), flush=True)
    else:
        d = cfg["data"]
        print(f"RESOLVED {cfg['name']}: backend rc data.cache={d.get('cache', 'jpeg')} workers={d['workers']} "
              f"batch={cfg['train']['batch']} epochs={cfg['train']['epochs']}", flush=True)


def reset_run(out: Path) -> None:
    """Delete an unfinished run's checkpoints/logs, once.  Never touches a finished run or a folder holding runs.

    The marker makes --fresh one-shot: re-running the same command after a disconnect resumes instead of wiping the
    progress made since the reset."""
    if (out / "done.json").exists():
        raise SystemExit(f"{out}: done.json exists, refusing to reset a finished run")
    if (out / FRESH_MARK).exists():
        print(f"--fresh: already applied to {out} ({FRESH_MARK} exists) -> resuming", flush=True)
        return
    if out.exists():
        nested = next(out.rglob("done.json"), None)
        if nested is not None:
            raise SystemExit(f"{out} holds a finished run ({nested.parent}): --out must be one run folder")
        for p in out.iterdir():
            if p.name == "train.log":           # notebook appends to it; keep history
                continue
            shutil.rmtree(p) if p.is_dir() else p.unlink()
    out.mkdir(parents=True, exist_ok=True)
    (out / FRESH_MARK).write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")
    print(f"--fresh: cleared {out} (kept train.log)", flush=True)


if __name__ == "__main__":
    sys.exit(main())
