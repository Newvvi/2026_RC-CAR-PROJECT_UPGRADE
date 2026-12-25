"""Fine-tuning helpers for train.py (used only when train.init is set).

  load_init     start weights = the EMA of a finished run's best.pt, after sha256 and architecture checks.  The network is
                fully convolutional, so the same weights also start a run at a larger input (384x288, 448x336).
  check_resume  last.pt keeps the config of the session that wrote it.  Resuming always uses the CURRENT config:
                - memory/IO keys (RESOURCE_KEYS) may differ; an old cache/workers value never comes back,
                - every other key must be unchanged, otherwise the run stops and prints the difference.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .config import ModelConfig

RESOURCE_KEYS = {"data.workers", "data.cache", "data.cache_dir", "yolo.cache"}
PATH_KEYS = {"data.root", "train.init"}          # differ between PC and Colab; the weights are compared by sha256


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_init(model: nn.Module, mcfg: ModelConfig, path: Path, sha256: str = "") -> str:
    """best.pt -> model weights (in place).  Returns the file's sha256."""
    if not path.is_file():
        raise SystemExit(f"train.init: {path} not found")
    got = sha256_file(path)
    if sha256 and got.lower() != sha256.lower():
        raise SystemExit(f"train.init: {path.name} is not the expected file (sha256 {got[:12]}..., want {sha256[:12]}...)")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    want, have = json.loads(json.dumps(mcfg.to_dict())), json.loads(json.dumps(ck["model_cfg"]))
    if want != have:
        diff = [k for k in sorted(set(want) | set(have)) if want.get(k) != have.get(k)]
        raise SystemExit(f"train.init: {path.name} has another architecture (differs in {diff}); set model.preset to match")
    model.load_state_dict(ck["ema"])
    print(f"start weights: {path.name} (epoch {ck.get('epoch')}, trained at {ck.get('input')}, sha256 {got[:12]}...)", flush=True)
    return got


def flatten_cfg(c: dict, pre: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in c.items():
        if isinstance(v, dict) and v:
            out.update(flatten_cfg(v, f"{pre}{k}."))
        else:
            out[pre + k] = v
    return out


def check_resume(ck: dict, cfg: dict, init_sha: str, out: Path) -> None:
    old, new = flatten_cfg(ck["cfg"]), flatten_cfg(cfg)
    diff = {k: (old.get(k), new.get(k)) for k in sorted(set(old) | set(new)) if old.get(k) != new.get(k)}
    if ck.get("init_sha256") not in (None, init_sha):
        diff["train.init"] = (str(ck["init_sha256"])[:12], init_sha[:12])
    bad = {k: v for k, v in diff.items() if k not in RESOURCE_KEYS and (k not in PATH_KEYS or k == "train.init" and
                                                                         ck.get("init_sha256") != init_sha)}
    if bad:
        raise SystemExit(f"{out / 'last.pt'} was written with other training settings:\n"
                         + "\n".join(f"  {k}: {a!r} (last.pt) -> {b!r} (now)" for k, (a, b) in bad.items())
                         + "\nrestore them, use another --out, or start over with --fresh")
    for k in sorted(RESOURCE_KEYS & diff.keys()):
        print(f"resume: {k} = {diff[k][1]!r} (current config; last.pt had {diff[k][0]!r}, ignored)", flush=True)
    n = 1 + len(list(out.glob("config_resume_*.json")))
    (out / f"config_resume_{n}.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
