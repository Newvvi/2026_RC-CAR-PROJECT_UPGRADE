"""Shape / gradient / reparameterisation smoke test for every rc_detector v2 preset.
usage: python smoke_model.py"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rc_detector_v2 import PRESETS, Detector, ExportWrapper, count_conv_macs, count_params, reparameterize  # noqa: E402

torch.manual_seed(0)
H, W = 240, 320
x = torch.randn(2, 3, H, W)                                       # [B, 3, H, W]
ok = True
for name, cfg in PRESETS.items():
    m = Detector(cfg).train()
    out = m(x)
    loss = sum(o["cls"].mean() + o["dist"].mean() + (o["quality"].mean() if o["quality"] is not None else 0)
               for o in out.values())
    loss.backward()
    no_grad = [n for n, p in m.named_parameters() if p.grad is None]
    shapes = {lv: tuple(o["cls"].shape[-2:]) for lv, o in out.items()}
    for lv, o in out.items():                                     # dist [B,4,h,w] matches cls [B,1,h,w]
        assert o["dist"].shape[1] == 4 and o["dist"].shape[-2:] == o["cls"].shape[-2:], (name, lv)
    # deploy-mode equivalence: reparameterised (RepConv fused) export == multi-branch eval model
    m.eval()
    with torch.no_grad():
        for mod in m.modules():                                   # non-trivial BN stats so fusion is exercised
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.running_mean.uniform_(-0.1, 0.1); mod.running_var.uniform_(0.5, 1.5)
        b0, s0 = ExportWrapper(m)(x[:1])
        d = reparameterize(copy.deepcopy(m))
        b1, s1 = ExportWrapper(d)(x[:1])
    err = max((b0 - b1).abs().max().item(), (s0 - s1).abs().max().item())
    n = sum(h * w for h, w in shapes.values())
    good = not no_grad and err < 1e-3 and b0.shape == (1, n, 4) and s0.shape == (1, n)
    ok &= good
    print(f"{name:16s} params {count_params(d):>9,}  MAC@320x240 {count_conv_macs(d, x) / 1e6:7.1f}M  levels {shapes}  "
          f"N {n}  reparam_err {err:.1e}  grads {'ok' if not no_grad else no_grad[:3]}  {'PASS' if good else 'FAIL'}")
v1 = count_params(Detector(PRESETS["v1_silu"]))
print("v1 params", v1, "(expected 323,546 from the zoo model card)", "PASS" if v1 == 323546 else "FAIL")
ok &= v1 == 323546
print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
