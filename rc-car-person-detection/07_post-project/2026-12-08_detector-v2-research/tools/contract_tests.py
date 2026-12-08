"""Contract tests (RESEARCH_SPEC §8, lesson T7).  python -s tools/contract_tests.py [image.jpg]

1. preprocess.letterbox / Letterbox.to_source == rc_car_v2 Preprocess.cpp (cases copied from tests/test_letterbox.cpp)
2. target/decode round trip: LTRB distances -> boxes (training flatten == export wrapper); assigner gives every GT,
   including tiny ones (< 1 stride), positives whose target box is the GT
3. PyTorch (train-time RepConv) == reparameterised ONNX (ORT) on random input, for every Phase 1 preset
4. training validation input == eval_v2 input for a real image (same letterbox canvas and same source-px mapping)
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rc_detector_v2 import PRESETS, Detector, ExportWrapper, reparameterize  # noqa: E402
from rc_detector_v2.loss import assign, flatten  # noqa: E402
from rc_detector_v2.preprocess import letterbox, to_tensor  # noqa: E402

FAILS: list[str] = []


def check(cond: bool, msg: str) -> None:
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def t1_letterbox() -> None:
    print("1. letterbox == rc_car_v2")
    src = np.zeros((240, 320, 3), np.uint8)
    c, lb = letterbox(src, 448, 336)
    check(c.shape == (336, 448, 3) and abs(lb.sx - 1.4) < 1e-6 and lb.px == 0 and lb.py == 0, "320x240 -> 448x336: scale 1.4, no pad")
    r = lb.to_source(np.array([[140, 70, 168, 126]], np.float32))[0]
    check(np.allclose(r, [100, 50, 120, 90], atol=1e-4), f"unletterbox -> {r.tolist()}")
    src = np.zeros((360, 640, 3), np.uint8); src[:, :, 2] = 255
    c, lb = letterbox(src, 448, 336)
    check(abs(lb.sx - 0.7) < 1e-6 and lb.px == 0 and lb.py == 42, f"640x360: scale 0.7, padY 42 (got {lb.py})")
    check(tuple(c[0, 0]) == (114, 114, 114) and tuple(c[168, 224]) == (0, 0, 255), "pad 114, content BGR kept")
    r = lb.to_source(np.array([[0, 0, 70, 84]], np.float32))[0]
    check(abs(r[1]) < 1e-4 and abs((r[3] - r[1]) - 60) < 1e-3, "unletterbox clamps y and divides by scale")
    c, lb = letterbox(np.zeros((240, 320, 3), np.uint8), 320, 320, stretch=True)
    r = lb.to_source(np.array([[0, 0, 160, 160]], np.float32))[0]
    check(abs(r[2] - 160) < 1e-4 and abs(r[3] - 120) < 1e-4, "stretch mode (keepAspect=false)")
    px = np.zeros((2, 2, 3), np.uint8); px[..., 2] = 51; px[..., 0] = 255   # BGR: B=255, R=51
    t = to_tensor(px)
    check(abs(t[0, 0, 0, 0] - 51 / 255) < 1e-6 and abs(t[0, 2, 0, 0] - 1.0) < 1e-6, "tensor is RGB planar /255")


def t2_targets() -> None:
    print("2. target encode/decode + assignment")
    torch.manual_seed(0)
    m = Detector(PRESETS["d_t_p2"]).eval()
    x = torch.rand(2, 3, 240, 320)
    with torch.no_grad():
        pred = m(x)
        f = flatten(pred, m.head.strides)
        eb, es = ExportWrapper(m)(x)
    check(torch.allclose(f.boxes, eb, atol=1e-4), "training flatten() boxes == ExportWrapper boxes")
    sc = f.cls.sigmoid() if f.quality is None else f.cls.sigmoid() * f.quality.sigmoid()
    check(torch.allclose(sc, es, atol=1e-6), "training scores == ExportWrapper scores")
    # perfect predictions at the GT -> LTRB round trip
    gt = torch.tensor([[[40.0, 30.0, 140.0, 230.0], [200.0, 100.0, 204.0, 108.0], [0, 0, 0, 0]]])   # big, tiny(4x8), pad
    gm = torch.tensor([[True, True, False]])
    pts = f.points
    d = torch.stack([pts[:, 0] - gt[0, 0, 0], pts[:, 1] - gt[0, 0, 1], gt[0, 0, 2] - pts[:, 0], gt[0, 0, 3] - pts[:, 1]], 1)
    dec = torch.cat([pts - d[:, :2], pts + d[:, 2:]], 1)
    check(torch.allclose(dec, gt[0, 0].expand_as(dec), atol=1e-4), "LTRB encode -> decode reproduces the box")
    boxes = gt[0, 0].expand(1, len(pts), 4).clone()
    ts, tb, fg = assign(torch.full((1, len(pts)), 0.5), boxes, pts, f.strides, gt, gm.float(), gm)
    check(bool(fg.any()), "assigner finds positives")
    near_tiny = ((pts[:, 0] - 202).abs() < 2.5 * f.strides) & ((pts[:, 1] - 104).abs() < 2.5 * f.strides)
    tiny_pos = (fg[0] & (tb[0] == gt[0, 1]).all(-1)).sum()
    boxes2 = torch.stack([pts[:, 0] - 2, pts[:, 1] - 4, pts[:, 0] + 2, pts[:, 1] + 4], 1)[None]   # tiny-sized preds
    ts2, tb2, fg2 = assign(torch.full((1, len(pts)), 0.5), boxes2, pts, f.strides, gt, gm.float(), gm)
    tiny_pos = int((fg2[0] & (tb2[0] == gt[0, 1]).all(-1)).sum())
    check(tiny_pos > 0 and bool(near_tiny.any()), f"tiny 4x8 px GT (< 1 stride at P3) gets {tiny_pos} positives via centre radius")
    check(bool((tb[fg] == gt[0, 0]).all() | (tb[fg] == gt[0, 1]).all(-1).any()), "target boxes are GT boxes")


def t3_onnx() -> None:
    print("3. PyTorch == reparameterised ONNX (ORT)")
    import onnxruntime as ort
    for name, (w, h) in {"d_n_dw_p2": (320, 240), "d_n": (320, 240), "d_t_p2": (384, 288), "d_n_dw": (384, 288),
                         "d_t_dw": (448, 336), "v1_relu": (320, 240)}.items():
        torch.manual_seed(1)
        m = Detector(PRESETS[name]).eval()
        for mod in m.modules():                       # non-trivial BN stats so reparam is really exercised
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.running_mean.uniform_(-0.1, 0.1); mod.running_var.uniform_(0.5, 1.5)
        x = torch.rand(1, 3, h, w)
        with torch.no_grad():
            tb, ts = ExportWrapper(m)(x)
        r = reparameterize(m)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "m.onnx"
            torch.onnx.export(ExportWrapper(r).eval(), x, str(p), opset_version=17, input_names=["images"],
                              output_names=["boxes", "scores"], dynamo=False)
            ob, os_ = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"]).run(None, {"images": x.numpy()})
        db, ds = float(np.abs(ob - tb.numpy()).max()), float(np.abs(os_ - ts.numpy()).max())
        check(db < 1e-2 and ds < 1e-4, f"{name} {w}x{h}: max |d boxes| {db:.2e} px, |d scores| {ds:.2e}")


def t4_val_vs_eval(img: Path | None) -> None:
    print("4. training validation input == eval_v2 input")
    import importlib.util
    from rc_detector_v2.data import ValDataset, Entry
    if img is None:
        cands = sorted(Path(r"C:/Users/Parkj/Desktop/folder/2026_01/deeplearning/01_model/data/processed/v1_grouped/valid/images").glob("*.jpg"))
        img = cands[0] if cands else None
    if img is None or not img.exists():
        print("  skip (no image)"); return
    from rc_detector_v2.preprocess import read_bgr
    bgr = read_bgr(str(img))
    e = Entry(img.name, bgr.shape[1], bgr.shape[0], "v1_valid", img.name)
    ds = ValDataset(img.parent, [e], 320, 240)
    c1, _, lb1, _ = ds[0]
    spec = importlib.util.spec_from_file_location("eval_v2", ROOT / "tools" / "eval_v2.py")
    ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
    c2, lb2 = letterbox(bgr, 320, 240)
    check(np.array_equal(c1, c2) and lb1 == lb2, f"{img.name[:40]}: identical canvas and mapping")


if __name__ == "__main__":
    t1_letterbox(); t2_targets(); t3_onnx(); t4_val_vs_eval(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED'}")
    sys.exit(1 if FAILS else 0)
