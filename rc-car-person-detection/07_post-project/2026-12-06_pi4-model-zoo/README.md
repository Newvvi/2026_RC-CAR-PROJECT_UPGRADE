# Raspberry Pi 4 사람 탐지 모델 Zoo (2026-12-06)

> **이후 갱신 (2026-12-13):** 직접 설계한 v2 모델 B를 `models/rc_v2_B_320x240_fp32.onnx`(설정 이름 `rc_v2_B_320`)로 추가했습니다. Pi 4 p50 58.6 ms로 이 표의 모든 모델보다 빠르고, 새 평가 조건(E1)에서 S1_HN2의 mAP 0.254보다 높은 0.325입니다. 아래 표는 12-06 평가 조건이라 B를 섞지 않았습니다. 근거: [`FINAL_REPORT.md`](../2026-12-08_detector-v2-research/FINAL_REPORT.md). 차의 기본 모델은 S1_HN2 그대로입니다.

Raspberry Pi 4B(CPU 전용)에서 바로 쓸 수 있는 사람 탐지 ONNX 모델과 선정 근거입니다.
RC카(`rc_car_v2`)뿐 아니라 **Pi 4 + 카메라 + ONNX Runtime 구성인 다른 프로젝트에서도 그대로 재사용**할 수 있도록 정리했습니다.

- **선생님 모델(수업 자료)과의 같은 조건 비교 (2026-12-08): [`TEACHER_BASELINE.md`](TEACHER_BASELINE.md)**
- 재학습·재설계할 때 필요한 정보: [`RETRAINING_GUIDE.md`](RETRAINING_GUIDE.md)
- 모델 메타데이터(기계용): [`manifest.json`](manifest.json)
- 원자료: [`results/`](results/) (정확도 JSONL, Pi 지연 CSV, 임계값 스윕)
- 재현 도구: [`tools/`](tools/) (`export_ckpt.py`, `eval_onnx.py`) + `rc_car_v2/tools/bench.cpp`(`rc_bench`)

## 1. 결론

| 용도 | 선정 모델 | 파일 | Pi 4 지연 (p50) | FPS | mAP50:95 | Recall | Precision |
|---|---|---|---:|---:|---:|---:|---:|
| **RC카 탑재 (기본값)** | S1_HN2 320×240 FP32 | `models/s1_hn2_320x240_fp32.onnx` | **75 ms** | **13.4** | **0.267** | **0.563** | 0.649 |
| 실시간·정밀도 우선 | S1 320×240 FP32 | `models/s1_320x240_fp32.onnx` | 74 ms | 13.6 | 0.267 | 0.527 | 0.705 |
| 정확도 우선 (저속) | R33 576×432 FP32 | `models/r33_576x432_fp32.onnx` | 248 ms | 4.0 | **0.308** | 0.396 | **0.895** |
| 기존 기준 (비교용) | R46 448×336 FP32 | `models/r46_448x336_fp32.onnx` | 145 ms | 6.9 | 0.260 | 0.412 | 0.824 |
| 오탐 감소 실험본 | S2_HN2 320×240 FP32 | `models/s2_hn2_320x240_fp32.onnx` | 75 ms | 13.4 | 0.261 | 0.572 | 0.592 |

Precision·Recall은 conf 0.25 기준입니다. 임계값을 바꿨을 때의 값은 §4에 있습니다.

**RC카 선정 이유 (S1_HN2 320):**
1. R46보다 2배 빠르면서(145→75 ms) mAP는 오히려 높습니다(0.260→0.267).
2. 주행 안전에서 가장 중요한 **사람을 놓치지 않는 능력**이 가장 좋습니다. Recall은 0.41→0.56, 작은 사람(16~32px) Recall은 0.14→0.32입니다.
3. 운동장 무인 사진으로 hard-negative 미세조정을 해서 현장 오탐을 줄인 버전이고, 2026-11-25에 실차 배포해 동작을 확인한 계열입니다.
4. Pi 4에서 13 FPS가 나오므로 3코어만 쓰고도 카메라, UI, GPS, IMU를 위한 여유가 남습니다.

**다음으로 큰 개선 여지:** 활성화를 SiLU에서 ReLU로 바꿔 다시 학습하면 같은 구조가 Pi 4에서 **39% 빨라집니다**(320: 75→46 ms, 448: 145→89 ms, 지연 실측). 자세한 내용은 [`RETRAINING_GUIDE.md`](RETRAINING_GUIDE.md) §0·§2.3에 있습니다.

### 1-1. 선생님 모델(수업 자료) 대비 (2026-12-08 추가)

두 모델 모두 학습에 쓰지 않은 clean 509장, 같은 입력 320×240, Pi 4 같은 세션. 자세한 조건과 전체 표는 [`TEACHER_BASELINE.md`](TEACHER_BASELINE.md).

| 모델 | 파라미터 | 연산 | Pi 4 p50 (3T) | mAP50:95 | AP75 | best F1 | 오탐 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 선생님 모델 (받은 그대로) | 2.87 M | 1.49 GMAC | 139 ms | 0.070 | 0.014 | 0.420 | 3,153 |
| 선생님 + 디코드 버그 수정 (내가 수정) | 2.87 M | 1.49 GMAC | 136 ms | 0.190 | 0.128 | **0.559** | 2,466 |
| **내 S1_HN2 320** | **0.32 M** | **0.22 GMAC** | **75 ms** | **0.198** | **0.137** | 0.521 | **1,511** |

받은 선생님 모델보다 mAP 2.8배, AP75 9.5배, 1.8배 빠르고 9분의 1 크기입니다. 선생님 노트북의 학습·추론 박스 공식 불일치(`sigmoid` vs `exp`)를 고친 버전과는 정확도가 비슷하고(mAP는 PIL 리사이즈 +0.008, RC카 앱과 같은 cv2 리사이즈에서 동률, F1·Recall은 열세) 연산은 6.9분의 1입니다. 기존 valid는 83%가 선생님 train과 같은 사진이어서 clean셋으로 비교했습니다. RC카 UI에서는 `M` 키로 `teacher_class` / `teacher_class_fixed`를 골라 직접 비교할 수 있습니다.

**정확도가 더 중요하고 속도는 4 FPS면 충분할 때** (정지 감시, 기록용)에는 R33 576을 쓰세요. 이 경우 카메라를 640×480 이상으로 받아야 합니다.

## 2. 측정 방법

| 항목 | 조건 |
|---|---|
| 정확도 데이터 | `v1_grouped` valid 1,531장 중 765장(짝수 번째). group-aware split이라 train과의 누수 0 |
| 정확도 좌표계 | 모든 이미지를 **448×336 letterbox 기준 프레임**으로 옮겨 평가. 모델 입력 해상도가 달라도 tiny(<16px)·small(16~32px) 구간의 뜻이 같음 |
| 전처리 | letterbox (pad 114), PIL bilinear, RGB, /255 |
| 후처리 | conf ≥ 0.05 → NMS IoU 0.5 → top 100. 지표는 `rc_detector.metrics.DetectionEvaluator` |
| 검증 | R46 FP32: 측정 0.2598, 모델 카드 0.2618 (표본 차이 범위) |
| 지연 | Pi 4B 1.8 GHz, ORT 1.29.0, CPU EP, intra 3 threads, 40회 반복 p50, governor performance, 49~71°C, 스로틀링 0x0 |

## 3. 전체 비교표

`†`는 학습 해상도와 다른 크기로 다시 export한 모델입니다(재학습 없음).

| 모델 | 입력 | 형식 | Pi p50 ms | FPS | mAP50:95 | AP50 | P@0.25 | R@0.25 | best F1 (thr) | small R | tiny R |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| R33 576 | 576×432 | FP32 | 247 | 4.0 | **0.308** | **0.620** | 0.895 | 0.396 | **0.634** (0.19) | 0.155 | 0.020 |
| R33 576 | 576×432 | INT8 Q3Q4 | 262 | 3.8 | 0.307 | 0.616 | 0.893 | 0.397 | 0.634 (0.19) | 0.154 | 0.019 |
| R36 704 | 704×528 | FP32 | 377 | 2.7 | 0.300 | 0.608 | 0.839 | 0.435 | 0.619 (0.18) | 0.182 | 0.007 |
| results27 (S5 640) | 640×480 | FP32 | 309 | 3.2 | 0.286 | 0.579 | 0.825 | 0.377 | 0.603 (0.16) | 0.156 | 0.012 |
| **S1_HN2 320** | 320×240 | FP32 | **75** | **13.4** | 0.267 | 0.578 | 0.649 | **0.563** | 0.607 (0.27) | **0.317** | 0.048 |
| S1 320 | 320×240 | FP32 | 74 | 13.6 | 0.267 | 0.572 | 0.705 | 0.527 | 0.605 (0.25) | 0.279 | 0.041 |
| S1_HN2 320 | 320×240 | INT8 Q3Q4 | 79 | 12.7 | 0.265 | 0.575 | 0.646 | 0.561 | 0.605 (0.28) | 0.310 | 0.049 |
| S2_HN2 320 | 320×240 | FP32 | 75 | 13.4 | 0.261 | 0.567 | 0.592 | 0.572 | 0.596 (0.30) | 0.310 | 0.054 |
| R46 448 | 448×336 | FP32 | 145 | 6.9 | 0.260 | 0.566 | 0.824 | 0.412 | 0.606 (0.19) | 0.140 | 0.002 |
| TAIL004 (R46) | 448×336 | INT8 QDQ | 155 | 6.5 | 0.259 | 0.564 | 0.813 | 0.412 | 0.603 (0.19) | 0.139 | 0.002 |
| S4 480 | 480×360 | FP32 | 169 | 5.9 | 0.243 | 0.543 | 0.812 | 0.337 | 0.584 (0.16) | 0.095 | 0.012 |
| R33 576 † | 512×384 | FP32 | 196 | 5.1 | 0.252 | 0.565 | 0.879 | 0.332 | 0.591 | 0.075 | 0.005 |
| S1_HN2 320 † | 384×288 | FP32 | 106 | 9.5 | 0.242 | 0.550 | 0.608 | 0.547 | 0.583 | 0.290 | 0.051 |
| R46 448 † | 512×384 | FP32 | 195 | 5.1 | 0.239 | 0.549 | 0.807 | 0.382 | 0.584 | 0.110 | 0.009 |
| R36 704 † | 576×432 | FP32 | 250 | 4.0 | 0.229 | 0.532 | 0.839 | 0.341 | 0.568 | 0.088 | 0.000 |
| FPN40 320 (r2_school4) | 320×240 | FP32 | 67 | 14.9 | 0.223 | 0.506 | 0.722 | 0.411 | 0.551 | 0.075 | 0.009 |
| R33 576 † | 448×336 | FP32 | 147 | 6.8 | 0.212 | 0.505 | 0.861 | 0.262 | 0.543 | 0.027 | 0.003 |
| R46 448 † | 384×288 | FP32 | 106 | 9.4 | 0.208 | 0.502 | 0.814 | 0.323 | 0.549 | 0.053 | 0.000 |
| S1_HN2 320 † | 448×336 | FP32 | 145 | 6.9 | 0.196 | 0.506 | 0.567 | 0.521 | 0.549 | 0.287 | 0.054 |
| S5 640 † | 448×336 | FP32 | 147 | 6.8 | 0.185 | 0.445 | 0.807 | 0.243 | 0.508 | 0.037 | 0.000 |
| R36 704 † | 448×336 | FP32 | 146 | 6.9 | 0.160 | 0.395 | 0.815 | 0.209 | 0.457 | 0.008 | 0.000 |

### 표에서 읽을 수 있는 사실
1. **Pi 4의 지연은 입력 픽셀 수에만 비례합니다.** 모든 모델이 같은 FPN48 구조라서 약 0.95 µs/pixel(FP32, 3 threads)입니다. 320×240은 75 ms, 448×336은 145 ms, 576×432는 248 ms, 704×528은 377 ms입니다.
2. **INT8은 Pi 4에서 이득이 없습니다.** 같은 모델 기준 INT8이 3~7% 더 느립니다. Cortex-A72에는 int8 dot-product 명령(`asimddp`)이 없습니다. INT8의 장점은 파일 크기(약 1.4 MB→0.7 MB)뿐입니다.
3. **학습한 해상도로만 추론해야 합니다.** 다른 크기로 다시 export하면 줄이든 늘리든 mAP가 0.02~0.14 떨어집니다. 해상도를 바꾸려면 그 해상도로 학습(또는 미세조정)해야 합니다.
4. **320 계열이 448보다 작은 사람을 더 잘 잡습니다.** 기준 프레임 small Recall이 0.28~0.32로 R46의 0.14보다 높습니다. 다만 Precision이 낮으므로(0.59~0.71) 임계값으로 조정합니다.
5. **XNNPACK EP와 governor는 효과가 없습니다.** XNNPACK은 CPU EP와 ±2% 차이였습니다. `ondemand`와 `performance`도 지속 부하에서 같은 값이었습니다. 3→4 threads는 1~3%만 빨라집니다.
6. **FPN 채널을 48→40으로 줄이면** 10% 빨라지지만(75→67 ms) mAP가 0.267→0.223으로 떨어져 손해입니다.

## 4. 운영 임계값 (conf)

모델마다 점수 분포가 달라서 **conf 0.25를 공통값으로 쓰면 안 됩니다.** (`results/threshold_sweep.jsonl`, valid 765장, 448×336 기준 프레임)

| conf | S1_HN2 320 P / R / F1 / small R | R33 576 P / R / F1 / small R | R46 448 P / R / F1 / small R |
|---:|---|---|---|
| 0.20 | 0.478 / **0.624** / 0.542 / 0.386 | 0.789 / 0.523 / **0.629** / 0.273 | 0.716 / 0.518 / **0.601** / 0.225 |
| 0.25 | 0.649 / 0.563 / **0.603** / 0.317 | 0.895 / 0.396 / 0.549 / 0.155 | 0.824 / 0.412 / 0.549 / 0.140 |
| **0.30** | **0.777 / 0.485 / 0.597** / 0.216 | 0.940 / 0.268 / 0.417 / 0.082 | 0.877 / 0.294 / 0.441 / 0.088 |
| 0.35 | 0.862 / 0.400 / 0.546 / 0.158 | 0.960 / 0.154 / 0.265 / 0.038 | 0.917 / 0.183 / 0.305 / 0.057 |
| 0.40 | 0.910 / 0.314 / 0.466 / 0.112 | 0.978 / 0.074 / 0.138 / 0.016 | 0.939 / 0.094 / 0.171 / 0.035 |

**적용값 (`rc_car_v2/config/config.json`):**

| 모델 | conf | 이유 |
|---|---:|---|
| `s1_hn2_320` (기본) | **0.30** | F1은 0.25와 거의 같고(0.597 vs 0.603), Precision이 0.65→0.78로 올라 오탐이 약 30% 줄어듭니다. 주행 중 거짓 경보를 줄이는 쪽입니다. 사람을 하나도 놓치면 안 되는 상황(저속 근접 주행)이면 0.25로 낮추세요. |
| `s1_320` | 0.25 | best F1 임계값 0.248 |
| `r33_576` | **0.20** | 0.25에서는 Recall이 0.40까지 떨어짐. 0.20에서 F1 0.629 (best 0.634 @ 0.19) |
| `r46_fp32_reference`, `tail004` | **0.20** | best F1 임계값 0.186. 기존 0.25는 Recall을 0.10 손해 봤음 (R46 오류 분석 §2와 같은 결론) |

**같은 Precision에서 비교하면:** S1_HN2(conf 0.30)는 P 0.78 / R 0.49이고, R46(conf 0.20)는 P 0.72 / R 0.52입니다. 정밀도·재현율 균형은 비슷한데 **S1_HN2가 2배 빠릅니다.** 같은 속도 예산 안에서는 S1_HN2가 낫습니다.

valid에는 운동장 무인 장면이 거의 없어서 hard-negative 효과(현장 오탐 감소)는 이 표에 드러나지 않습니다. 최종 conf는 RC카 카메라로 찍은 운동장 영상으로 한 번 더 확인하세요([개선 로드맵 2번](../2026-11-25_improvement-roadmap/README.md)).

## 5. 사용법

### 입출력 계약 (모든 모델 동일)

| 항목 | 값 |
|---|---|
| 입력 | `images` float32 `[1,3,H,W]`, RGB, 0~1, letterbox(pad 114). H·W는 고정 (파일마다 다름) |
| 출력 | `boxes` float32 `[1,N,4]` 입력 픽셀 xyxy, `scores` float32 `[1,N]` (class × quality, 이미 sigmoid) |
| 후처리 | conf 필터 → NMS(IoU 0.5) → letterbox 역변환 |
| N | 320×240: 6,380 / 448×336: 12,502 / 576×432: 20,664 (stride 4·8·16·32 격자 점 수) |
| 런타임 | ONNX Runtime ≥ 1.16, CPU EP, intra_op_num_threads 3, opset 17 |

카메라를 4:3(예: 448×336, 640×480)으로 받으면 320×240 모델에서도 letterbox와 stretch가 같아 패딩이 생기지 않습니다.

### rc_car_v2 (`config/config.json`)

```jsonc
"active_model": "s1_hn2_320",
"s1_hn2_320": {
  "path": "../../rc-car-person-detection/07_post-project/2026-12-06_pi4-model-zoo/models/s1_hn2_320x240_fp32.onnx",
  "input": { "width": 320, "height": 240, "from_model": true },
  "preprocess": { "letterbox": true, "pad": 114, "color": "rgb", "interpolation": "linear" },
  "postprocess": { "format": "boxes_scores_xyxy", "conf": 0.30, "nms": 0.5, "max_det": 100 },
  "runtime": { "provider": "cpu", "intra_threads": 3, "inter_threads": 1, "spin": false }
}
```

UI에서 `M` 키를 누르면 `s1_hn2_320` / `rc_v2_B_320` / `s1_320` / `r33_576` / `r46_fp32_reference` / `tail004` / `teacher_class` / `teacher_class_fixed`를 오가며 비교할 수 있습니다(선생님 모델 2종은 비교 전용, [`TEACHER_BASELINE.md`](TEACHER_BASELINE.md) §5).

### 다른 프로젝트 (Python)

```python
import cv2, numpy as np, onnxruntime as ort

so = ort.SessionOptions(); so.intra_op_num_threads = 3
sess = ort.InferenceSession("s1_hn2_320x240_fp32.onnx", so, providers=["CPUExecutionProvider"])
_, _, H, W = sess.get_inputs()[0].shape

def detect(bgr, conf=0.30, iou=0.5):
    h, w = bgr.shape[:2]; s = min(W / w, H / h)
    rw, rh = round(w * s), round(h * s); px, py = (W - rw) // 2, (H - rh) // 2
    canvas = np.full((H, W, 3), 114, np.uint8)
    canvas[py:py + rh, px:px + rw] = cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_LINEAR)
    x = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0  # [1,3,H,W]
    boxes, scores = sess.run(None, {"images": x})                                # [1,N,4], [1,N]
    b, sc = boxes[0], scores[0]; k = sc >= conf; b, sc = b[k], sc[k]
    if not len(sc): return np.zeros((0, 4), np.float32), sc                      # no person
    xywh = np.c_[b[:, :2], b[:, 2:] - b[:, :2]]                                  # NMSBoxes wants x,y,w,h
    keep = cv2.dnn.NMSBoxes(xywh.tolist(), sc.tolist(), conf, iou)
    keep = np.array(keep, dtype=np.int64).reshape(-1)
    b = (b[keep] - [px, py, px, py]) / s                                         # -> original px
    return b, sc[keep]
```

### 다시 측정하기

```bash
# 정확도 (PC, 데이터셋 필요: 01_model/data/processed/v1_grouped)
python -I tools/eval_onnx.py 2 models/*.onnx
EVAL_THR=0.25,0.3,0.35 python -I tools/eval_onnx.py 2 models/s1_hn2_320x240_fp32.onnx

# Pi 4 지연 (rc_car_v2 빌드 후)
./build/rc_bench --onnx models/s1_hn2_320x240_fp32.onnx --threads 3 --iters 40 --warmup 5 --csv
./build/rc_bench --onnx a.onnx,b.onnx --provider xnnpack --threads 4

# 체크포인트 → ONNX (학습 해상도 그대로 권장; --size로 바꾸면 정확도 하락, §3 참고)
python -I tools/export_ckpt.py out_dir path/to/best.pt
```

`export_ckpt.py`는 `torch`와 `onnx`가 필요합니다. 작업 PC에서는 `~/.venvs/rc-onnx-export`(`--system-site-packages` + `onnx`)를 썼습니다.

## 6. 출처와 해시

| 파일 | 원본 체크포인트 / 학습 run | sha256 |
|---|---|---|
| `s1_hn2_320x240_fp32.onnx` | `hn2_s1_u8_lr2p5e5_8e` epoch 7 (S1 + 운동장 무인 hard-negative 미세조정) | `25e11b869c17dbeedc45feaffe15d7c87315acdc90ced30b765840b05acd4149` |
| `s1_320x240_fp32.onnx` | `home_final_s1_continue_results14_to100` epoch 35 | `572f80fec953c378b439f1a51d33b3defcb73f718481c13380e0ebed030adf25` |
| `s2_hn2_320x240_fp32.onnx` | `hn2_s2_mined80x10_lr2p5e5_8e` epoch 3 | `a44e3050edf83f32b793b799c26c24dce3371a161693cd677f470b2382e853b1` |
| `r46_448x336_fp32.onnx` | `r46_final448_seed15_100e` epoch 25 (= `05_final-release` FP32 reference) | `ecdc4875c11fcb68f977eb1785d00d45ceb303b1e2fbc5a490a519b1b4124563` |
| `r33_576x432_fp32.onnx` | `r33_res576_seed11_60e` epoch 30, 2026-12-06 `export_ckpt.py`로 새로 export | `2b7ad45506fda7820f31d4c00f854ef96e74108d005b3323e122d1ac2125cafa` |

| `rc_v2_B_320x240_fp32.onnx` | `p3_kd_B_s1` epoch 100 (detector v2, 2026-12-13 추가) | `035453c6e1a08c9d7972ce96935986f78929844ffbdd00868418100d0b0c290d` |

데이터셋은 저장소에 없습니다. 위 모델의 체크포인트(.pt) 중 아래 네 개는 저장소에 있고, 나머지는 로컬 보관소(`deeplearning/`, 경로는 `manifest.json`)와 Drive에 있습니다.

| 체크포인트 | 저장소 위치 |
|---|---|
| S1_HN2 / S2_HN2 | [`selected_checkpoints/`](../../02_training-experiments/2026-08-19_hard-negative-study/selected_checkpoints/) |
| R46 | [`r46_final448_seed15_100e/best.pt`](../../02_training-experiments/2026-08-20_final-resolution-search/runs/r46_final448_seed15_100e/) |
| R33 | [`results.33.zip`](../../02_training-experiments/2026-08-19_school-results/) 안의 `results/training/r33_res576_seed11_60e/checkpoints/` |

`r46_448x336_fp32.onnx`는 [`05_final-release`](../../05_final-release/2026-08-20_tail004/)의 FP32 reference와 같은 파일입니다. 이 폴더만 떼어 다른 프로젝트에 쓸 수 있도록 함께 둡니다.
