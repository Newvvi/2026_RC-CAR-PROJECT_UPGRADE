"""Evaluate boxes/scores ONNX detectors on the v1_grouped valid split in a common reference frame: every image letterboxed to 448x336
(the camera/model-card frame), so size buckets (tiny<16, small 16-32 px) mean the same for every model.
usage: python -I eval_onnx.py STEP model1.onnx ...  (STEP: use every STEP-th image)
       EVAL_THR=0.2,0.3 python -I eval_onnx.py ...  -> also print precision/recall/F1 per score threshold
       EVAL_LIST=results/clean_unseen_509.txt ...  -> evaluate only the listed images (names under valid/ or test/ images)
       EVAL_NMS=0.3 ...                             -> NMS IoU (default 0.5)
       EVAL_RESIZE=cv2 ...                          -> cv2.resize INTER_LINEAR (no antialias; what the notebook and rc_car_v2 use) instead of PIL bilinear
       EVAL_STRETCH=1 python -I eval_onnx.py ...   -> plain resize instead of letterbox (models trained that way, e.g. teacher_*)
Letterbox (pad 114, PIL bilinear) to the model input, conf>=0.05, NMS 0.5, top100; metrics from rc_detector.metrics."""
import os, sys, glob, json, time, numpy as np, torch, torchvision, onnxruntime as ort
from pathlib import Path
from PIL import Image
sys.path.insert(0, r"C:/Users/Parkj/Desktop/folder/2026_01/deeplearning/01_model/src")
from rc_detector.metrics import DetectionEvaluator
V = Path(r"C:/Users/Parkj/Desktop/folder/2026_01/deeplearning/01_model/data/processed/v1_grouped/valid")
REF_W, REF_H = 448, 336
STRETCH = os.environ.get("EVAL_STRETCH") == "1"
CV2 = os.environ.get("EVAL_RESIZE") == "cv2"
def rsz(im, size):
    if not CV2: return im.resize(size, Image.BILINEAR)
    import cv2
    return Image.fromarray(cv2.resize(np.asarray(im), size, interpolation=cv2.INTER_LINEAR))
step = int(sys.argv[1]); models = sys.argv[2:]
if os.environ.get("EVAL_LIST"):
    names = [l.strip().split("/")[-1] for l in open(os.environ["EVAL_LIST"], encoding="utf-8") if l.strip()]
    imgs = [V.parent/sp/"images"/n for n in names for sp in ("valid", "test") if (V.parent/sp/"images"/n).exists()][::step]
else:
    imgs = sorted((V/"images").glob("*.jpg"))[::step]
NMS = float(os.environ.get("EVAL_NMS", "0.5"))
def load(p, W, H):
    im = Image.open(p).convert("RGB"); w, h = im.size
    if STRETCH: sx, sy, px, py, c = W/w, H/h, 0, 0, rsz(im, (W, H))
    else:
        s = min(W/w, H/h); rw, rh = max(1, round(w*s)), max(1, round(h*s)); px, py = (W-rw)//2, (H-rh)//2
        c = Image.new("RGB", (W, H), (114,114,114)); c.paste(rsz(im, (rw, rh)), (px, py)); sx = sy = s
    lab = p.parent.parent/"labels"/(p.stem+".txt"); gt = []
    if lab.exists():
        for l in lab.read_text().split("\n"):
            t = l.split()
            if len(t) >= 5:
                cx, cy, bw, bh = [float(x) for x in t[1:5]]
                gt.append([(cx-bw/2)*w, (cy-bh/2)*h, (cx+bw/2)*w, (cy+bh/2)*h])  # original image px
    rs = min(REF_W/w, REF_H/h); rpx, rpy = (REF_W-max(1,round(w*rs)))//2, (REF_H-max(1,round(h*rs)))//2
    gt = [[g[0]*rs+rpx, g[1]*rs+rpy, g[2]*rs+rpx, g[3]*rs+rpy] for g in gt]  # original px -> ref frame
    return (rs, rpx, rpy), np.ascontiguousarray(np.transpose(np.asarray(c, np.float32)/255, (2,0,1))[None]), torch.tensor(gt, dtype=torch.float32).reshape(-1,4), (sx, sy, px, py)
for m in models:
    so = ort.SessionOptions(); so.intra_op_num_threads = 4
    se = ort.InferenceSession(m, so, providers=["CPUExecutionProvider"])
    _, _, H, W = se.get_inputs()[0].shape
    ev = DetectionEvaluator(0.25); t0 = time.time()
    for p in imgs:
        (rs, rpx, rpy), x, gt, (sx, sy, px, py) = load(p, W, H)
        b, s = se.run(None, {se.get_inputs()[0].name: x})
        b = torch.from_numpy(b[0]); s = torch.from_numpy(s[0]); k = s >= 0.05; b, s = b[k], s[k]
        keep = torchvision.ops.nms(b, s, NMS)[:100]
        b = (b - torch.tensor([px, py, px, py], dtype=b.dtype)) / torch.tensor([sx, sy, sx, sy], dtype=b.dtype) * rs + torch.tensor([rpx, rpy, rpx, rpy], dtype=b.dtype)  # input -> original -> ref frame
        ev.update([{"boxes": b[keep], "scores": s[keep]}], [{"boxes": gt}])
    r = ev.compute()
    for t in [float(v) for v in os.environ.get("EVAL_THR", "").split(",") if v]:
        ev.operating_score_threshold = t; rt = ev.compute()
        print(json.dumps({"model": Path(m).name, "set": Path(os.environ.get("EVAL_LIST", "valid")).stem, "nms": NMS, "resize": "cv2" if CV2 else "pil", "thr": t, **{k: round(rt[k], 4) for k in ("precision", "recall", "f1")},
                          "small_recall": round(rt["size_recall"]["small_16_32"]["recall"], 4)}), flush=True)
    ev.operating_score_threshold = 0.25
    def flat(d, pre=""):
        o = {}
        for k, v in d.items():
            if isinstance(v, dict): o.update(flat(v, pre + k + "."))
            else: o[pre + k] = round(v, 4) if isinstance(v, float) else v
        return o
    print(json.dumps({"model": Path(m).name, "size": f"{W}x{H}", "set": Path(os.environ.get("EVAL_LIST", "valid")).stem, "nms": NMS, "stretch": STRETCH, "resize": "cv2" if CV2 else "pil", "n": len(imgs), **flat(r), "sec": round(time.time()-t0)}), flush=True)