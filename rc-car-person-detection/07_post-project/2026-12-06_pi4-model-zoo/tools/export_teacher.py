"""Export the class reference model (teacher notebook `모델 학습코드.ipynb`, person_detector.pth) to the zoo ONNX contract
(images [1,3,240,320] -> boxes [1,300,4] xyxy input px, scores [1,300]) so rc_bench, eval_onnx.py and rc_car_v2 load it unchanged.

usage: python -I export_teacher.py OUT_DIR person_detector.pth [person_detector_script.pt]
Writes two decodes of the same weights:
  teacher_320x240_fp32.onnx       - notebook decode as written: w,h = exp(t) * input size (what evaluate()/camera cells use)
  teacher_fixed_320x240_fp32.onnx - decode matched to the loss:  w,h = sigmoid(t) * input size (loss trains sigmoid(t) ~ w/W)
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

W, H = 320, 240  # notebook IMAGE_WIDTH / IMAGE_HEIGHT; grid stride 16 -> 20x15


# ---- architecture copied verbatim from the notebook (cells 7-9) ----
class DSConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, stride, 1, groups=in_ch, bias=False), nn.BatchNorm2d(in_ch), nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.block(x)


class ResidualBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, 1, 1, bias=False); self.bn1 = nn.BatchNorm2d(ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, 1, 1, bias=False); self.bn2 = nn.BatchNorm2d(ch)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        return F.relu(self.bn2(self.conv2(out)) + x)


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        self.layer1 = nn.Sequential(DSConv(32, 64, 2), ResidualBlock(64))
        self.layer2 = nn.Sequential(DSConv(64, 128, 2), ResidualBlock(128))
        self.layer3 = nn.Sequential(DSConv(128, 256, 2), ResidualBlock(256))
        self.layer4 = nn.Sequential(DSConv(256, 256, 1), ResidualBlock(256))

    def forward(self, x):
        return self.layer4(self.layer3(self.layer2(self.layer1(self.stem(x)))))


class PersonDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = Backbone()
        self.head = nn.Sequential(nn.Conv2d(256, 64, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
                                  nn.Dropout(p=0.2), DSConv(64, 64, stride=1), nn.Conv2d(64, 5, 1))

    def forward(self, x):
        return self.head(self.backbone(x))


# ---- decode wrapper: raw [1,5,15,20] -> zoo contract ----
class Decoded(nn.Module):
    def __init__(self, net: nn.Module, wh_mode: str):
        super().__init__()
        self.net, self.wh_mode = net, wh_mode

    def forward(self, images):                                       # [1,3,H,W]
        p = self.net(images)                                         # [1,5,gh,gw]
        gh, gw = p.shape[2], p.shape[3]
        cw, ch = W / gw, H / gh
        ys, xs = torch.meshgrid(torch.arange(gh, dtype=p.dtype), torch.arange(gw, dtype=p.dtype), indexing="ij")
        score = torch.sigmoid(p[:, 0])                               # [1,gh,gw]
        cx = (xs + torch.sigmoid(p[:, 1])) * cw
        cy = (ys + torch.sigmoid(p[:, 2])) * ch
        f = torch.exp if self.wh_mode == "exp" else torch.sigmoid
        bw, bh = f(p[:, 3]) * W, f(p[:, 4]) * H
        boxes = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], -1)  # [1,gh,gw,4]
        lo = torch.zeros(4, dtype=p.dtype); hi = torch.tensor([W, H, W, H], dtype=p.dtype)
        boxes = torch.maximum(torch.minimum(boxes, hi), lo)          # notebook clamps to the image
        return boxes.reshape(1, -1, 4), score.reshape(1, -1)         # [1,N,4], [1,N]


def main() -> None:
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(sys.argv[2], map_location="cpu", weights_only=False)
    net = PersonDetector(); net.load_state_dict(ck["model_state_dict"]); net.eval()
    x = torch.rand(1, 3, H, W)
    if len(sys.argv) > 3:  # sanity: the TorchScript file is the same weights
        ts = torch.jit.load(sys.argv[3], map_location="cpu").eval()
        with torch.no_grad():
            print("pth vs script max|diff|:", (net(x) - ts(x)).abs().max().item())
    print("params:", sum(p.numel() for p in net.parameters()), "epoch:", ck.get("epoch"))
    for name, mode in (("teacher_320x240_fp32.onnx", "exp"), ("teacher_fixed_320x240_fp32.onnx", "sigmoid")):
        torch.onnx.export(Decoded(net, mode).eval(), x, str(out / name), input_names=["images"],
                          output_names=["boxes", "scores"], opset_version=17, dynamo=False)
        print("wrote", out / name)


if __name__ == "__main__":
    main()
