# 재학습·재설계 가이드 (Raspberry Pi 4 사람 탐지)

모델을 다시 학습하거나 구조를 바꿀 때 **먼저 읽어야 할 사실과 우선순위**입니다.
2026-12-06 Pi 4 실측과 v1_grouped valid 평가를 근거로 썼습니다. 각 항목에 근거(측정값/파일)를 붙였고, 아직 검증하지 않은 것은 **[가설]**로 표시했습니다.

관련 기록: [`README.md`](README.md)(모델 비교) · [`06_retrospective/2026-11-25_r46-error-analysis`](../../06_retrospective/2026-11-25_r46-error-analysis/)(과적합·크기 불균형) · [`07_post-project/2026-11-25_improvement-roadmap`](../2026-11-25_improvement-roadmap/)(실험 순서)

---

## 0. 요약: 다음에 할 일 (우선순위)

| 순위 | 할 일 | 기대 효과 | 근거 | 비용 |
|---|---|---|---|---|
| **1** | **활성화 SiLU → ReLU로 바꿔 재학습** (S1 320 레시피 그대로) | Pi 4 지연 **-39%** (320: 75→46 ms, 448: 145→89 ms) | §2.3 프로파일, `results/act_probe_latency.csv` | 재학습 1회 + 정확도 확인 |
| 2 | ReLU 모델로 **448×336 또는 576×432** 재학습 | 448 ReLU ≈ 11 FPS. 지금 320 SiLU보다 느리지 않은 속도로 더 큰 해상도 사용 | §2.2 픽셀 비례 법칙 | 재학습 |
| 3 | **지식 증류**: R33 576(teacher, mAP 0.308) → 320/448 student | 작은 입력에서 큰 모델의 정확도 일부를 회수 [가설] | §3.1 교사 후보 | 학습 코드 추가 |
| 4 | 운영 conf를 운동장 영상으로 확정 | 재학습 없이 F1 +0.02~0.05 | README §4, R46 분석 §2 | 현장 녹화 |
| 5 | 작은 사람 대응 (copy-paste·scale 증강, 손실 가중, 거리별 평가) | tiny Recall ≈ 0 개선 | §3.4 | 재학습 |
| 6 | head tower 경량화 (P2 tower 채널 축소·공유 conv 수 감소) | ReLU 기준 head가 28% → 추가 10~15% 단축 [가설] | §2.3 | 구조 변경 + 재학습 |
| 7 | 사전학습 경량 backbone/외부 detector 비교 | 처음부터 학습한 한계 확인 | 로드맵 6번 | 벤치 + 재학습 |

**하지 말 것** (실측으로 이득이 없다고 확인됨): Pi 4에서 INT8 PTQ로 속도를 올리려는 시도, XNNPACK EP, 학습한 모델을 다른 해상도로 다시 export해서 쓰는 것, HardSwish 교체, 4번째 스레드 추가, FPN 채널만 줄이기(48→40).

---

## 1. 대상 하드웨어와 런타임 (Pi 4B)

| 항목 | 값 | 의미 |
|---|---|---|
| CPU | Cortex-A72 ×4, 1.8 GHz, `fp asimd evtstrm crc32 cpuid` | **int8 dot-product(`asimddp`)와 fp16 연산 없음** → INT8·FP16 가속 경로 없음 |
| ORT | 1.29.0 C++ (Pi 빌드: `~/rc_work/opt/rc_car_cpp/onnxruntime`) | CPU EP 사용. XNNPACK EP는 등록되지만 이득이 없음 |
| 스레드 | intra 3 / inter 1, spin off | 2→3: -12%, 3→4: -1~3%. 1코어는 카메라·Qt·GPS·IMU 몫 |
| 온도 | 지속 벤치 40분 49~71°C, 스로틀링 0x0 | 방열판 기준. 케이스·여름 운동장이면 다시 확인 |
| governor | `ondemand` = `performance` (지속 부하) | 설정 변경 불필요 |
| 카메라 | ov5647, libcamerasrc 448×336 30 fps (기본) | 4:3. 320×240·448×336·576×432 모두 4:3이라 letterbox 패딩 없음 |

## 2. 측정으로 확인한 사실

### 2.1 INT8은 Pi 4에서 느리다

| 모델 | FP32 | INT8 | 차이 |
|---|---:|---:|---:|
| R46 448 (TAIL004) | 145 ms | 155 ms | +7% |
| S1_HN2 320 (Q3Q4) | 75 ms | 79 ms | +5% |
| results20 320 (full QDQ) | 74 ms | 106 ms | +43% |
| R33 576 (Q3Q4) | 247 ms | 262 ms | +6% |

정확도는 selective INT8(Q3Q4, TAIL004)이면 mAP -0.001~-0.002로 거의 그대로입니다. 그러니 INT8이 필요한 경우는 **Pi 5(A76, dotprod 지원)나 NPU(Hailo-8L, Coral)로 옮길 때**뿐입니다. 그때는 `03_lightweight-deployment`의 selective QDQ 파이프라인을 그대로 다시 쓰면 됩니다.

### 2.2 지연은 입력 픽셀 수에 비례한다 (현재 FPN48 SiLU 구조)

`지연 ≈ 0.95 µs × W × H` (3 threads). ReLU로 바꾸면 계수가 약 0.59 µs가 됩니다.

| 목표 FPS | 지연 예산 | SiLU 최대 입력 | ReLU 최대 입력 (추정) |
|---:|---:|---|---|
| 15 | 67 ms | 288×216 (실측 FPN40 320: 67 ms) | 384×288 |
| 10 | 100 ms | 352×264 | 448×336 (실측 89 ms) |
| 7 | 143 ms | 448×336 (실측 145 ms) | 512×384 |
| 4 | 250 ms | 576×432 (실측 247 ms) | 640×480 이상 |

카메라→결과 전체 지연에는 전처리(약 1~2 ms)와 NMS가 더해집니다. AI 스레드는 최신 프레임만 처리하므로 추론 FPS가 곧 탐지 갱신 주기입니다.

### 2.3 시간이 어디서 쓰이나 (Pi 4 ORT 프로파일, S1_HN2 320 SiLU, 75 ms)

| 블록 | 비중 (SiLU) | 비중 (ReLU, 46.8 ms) |
|---|---:|---:|
| backbone stage1 (stride 4, 가장 큰 맵) | 20.6% | 18.8% |
| head regression tower | 16.1% | 14.4% |
| head classification tower | 15.8% | 14.0% |
| backbone stage2 | 13.1% | 12.8% |
| backbone stage3 | 7.6% | 7.9% |
| fpn refine2 (P2) | 6.4% | 5.6% |
| stem | 4.7% | 4.6% |
| 연산 종류 | Conv 47%, **QuickGelu(=SiLU) 40%**, FusedConv 8% | **FusedConv 88%** |

- SiLU(x·sigmoid(x))는 ORT에서 별도 `QuickGelu` 커널로 돌고, 지수 연산 때문에 A72에서 비쌉니다. ReLU는 Conv와 하나로 합쳐집니다(FusedConv). **같은 구조에서 활성화만 바꿔도 39% 빨라집니다.** (무작위 가중치로 export해 지연만 잰 결과: `tools/export_act_probe.py`, `results/act_probe_latency.csv`)
- HardSwish는 75.8 ms로 SiLU와 같습니다. ORT CPU EP에서 Conv와 합쳐지지 않습니다.
- ReLU로 바꾼 다음에는 **head tower(P2~P5 공유, 28%)와 stride-4 계층(stage1 + P2 refine, 24%)**이 병목입니다. P2(stride 4)는 작은 사람 검출에 필요하므로 그대로 빼지 말고 채널을 줄이거나 tower 깊이를 줄이는 쪽을 먼저 시험합니다.
- 재현: Pi에서 `python3 prof.py model.onnx` (ORT `enable_profiling`, 노드 이름 접두어별 합산). 스크립트 내용은 이 문서 §6에 있습니다.

### 2.4 해상도는 학습한 그대로 써야 한다

| 체크포인트 (학습 해상도) | 추론 해상도별 mAP50:95 |
|---|---|
| R33 (576×432) | 448: 0.212 · 512: 0.252 · **576: 0.308** |
| R36 (704×528) | 448: 0.160 · 576: 0.229 · **704: 0.300** |
| R46 (448×336) | 384: 0.208 · **448: 0.260** · 512: 0.239 |
| S1_HN2 (320×240) | **320: 0.267** · 384: 0.242 · 448: 0.196 |
| S5 (640×480) | 448: 0.185 · **640: 0.286** |

anchor-free 거리 회귀와 점수 분포가 학습 해상도의 물체 크기에 맞춰져 있어서 크기를 바꾸면 무너집니다. **새 해상도가 필요하면 그 해상도로 학습**하거나, 여러 해상도를 섞어 쓸 생각이면 **multi-scale 학습**(배치마다 입력 크기를 무작위로)을 넣어야 합니다.

### 2.5 정확도에 대해 알게 된 것

| 사실 | 수치 | 시사점 |
|---|---|---|
| seed 편차가 크다 | 576×432에서 R33(seed11) 0.301 vs R34(seed14) 0.268 | 해상도·구조 비교는 seed 2개 이상으로. 차이 0.03 이하는 노이즈일 수 있음 |
| 해상도를 올리면 mAP와 Precision이 오르지만 Recall은 오르지 않는다 | 576: P 0.89 / R 0.40, 320: P 0.65~0.71 / R 0.53~0.56 | 큰 해상도 모델은 보수적. 운영 conf를 낮춰서(0.15~0.2) Recall을 맞춰야 함 |
| 320 계열이 448보다 작은 사람 Recall이 높다 | 기준 프레임 small R: S1_HN2 0.32, S1 0.28, R46 0.14 | 해상도보다 **학습 레시피 차이**(S1은 results14에서 이어서 100 epoch 학습)가 더 큼 [가설: R46 레시피로 320을 학습해 확인 필요] |
| hard-negative 미세조정은 valid Recall을 올리고 Precision을 낮춘다 | S1→S1_HN2: P 0.705→0.649, R 0.527→0.563 | valid에는 운동장 무인 장면이 없으므로 HN 효과(현장 오탐 감소)는 **현장 영상으로만** 확인 가능 |
| 과적합 시 작은 사람부터 잊는다 | R46 epoch 25 이후 small·medium 하락, large 상승 | best.pt는 mAP 최고 시점으로 저장(현재 규칙 유지), 조기 종료 기준에 small Recall도 추가 고려 |
| FPN 채널 축소는 손해 | FPN40: 67 ms / mAP 0.223 vs FPN48: 75 ms / 0.267 | 용량을 줄이는 대신 활성화·head를 먼저 손볼 것 |
| 박스 정밀도가 낮다 | AP50 0.57~0.62 vs AP75 0.20~0.27 (320·448 계열 약 0.21) | 거리 추정(지면 투영)은 박스 아래 변에 민감 → 박스 손실(DIoU/CIoU, quality focal) 실험 가치 있음 |
| 실내 근접 장면에서는 거의 못 잡는다 | Pi 카메라 실내 20프레임: R46이 2프레임만 검출 | 학습 도메인은 낮 운동장의 전신 사람. 실내·근접·상반신은 범위 밖 → 다른 프로젝트에 쓸 때 반드시 도메인 확인 |

## 3. 재설계 방향 (아직 해보지 않은 것)

### 3.1 지식 증류 [가설]
- Teacher: R33 576 FP32 (`models/r33_576x432_fp32.onnx`, 체크포인트 `r33_res576_seed11_60e/best.pt`) 또는 R36 704.
- Student: 같은 구조의 320/448 ReLU 모델.
- 방법: teacher의 class·quality score map을 student 해상도로 resize해 soft target으로 쓰고(KL 또는 BCE), 박스 거리 회귀에 feature-level distillation을 더하는 형태. 같은 아키텍처라 레벨 대응이 쉽습니다.
- 판단 기준: 같은 학습 예산의 non-distilled student보다 mAP +0.01 이상이고 small Recall이 떨어지지 않을 것.

### 3.2 연산 구조
- **활성화**: ReLU(또는 ReLU6) 기본. 정확도 손실을 보려면 S1 레시피로 SiLU/ReLU를 seed 2개씩 비교합니다.
- **head**: 지금은 P2~P5가 tower를 공유하고, P2 맵이 가장 커서 비용 대부분이 P2에서 나옵니다. 시도할 순서는 ① tower conv 수 줄이기(예: 2→1) ② P2 전용 얇은 tower ③ cls/reg tower 합치기(decoupled → 공유 trunk + 1×1 분기)입니다.
- **stem/stage1**: stride 4까지 빨리 내리기(stem stride 4) 또는 stage1 채널 축소. 작은 사람 Recall 하락과의 맞교환이므로 tiny/small Recall을 같이 봅니다.
- **동적 입력**: 해상도를 바꿔 쓰려면 `dynamic_axes`로 export하고 multi-scale 학습을 해야 합니다(§2.4).

### 3.3 시스템 수준 (재학습 없이도 가능)
- **추적 결합**: 탐지는 7~13 Hz, 그 사이는 경량 tracker(IoU/Kalman, SORT 계열)로 보간 → 박스 깜빡임 감소, 거리 추정 안정화.
- **ROI 고해상도 추론** [가설]: 전방 중앙 띠만 576 해상도로 잘라 원거리 사람을 탐지. 파이프라인에 crop 단계가 추가됩니다.
- **카메라 팬·틸트**: 투영 보정이 중앙 자세에서만 유효합니다(SPEC §12). 거리 표시를 다른 자세로 넓히려면 자세별 호모그래피가 필요합니다.

### 3.4 데이터
- 32px 미만 사람이 박스의 27%인데 tiny Recall은 0~0.05입니다. scale-aware copy-paste 증강, 작은 박스 손실 가중, P2 할당 반경 조정을 시험할 수 있습니다.
- RC카 카메라로 찍은 **운동장 영상**(사람 있음/없음)을 모으는 것이 가장 큰 공백입니다. 지금 평가는 모두 Kaggle 계열 valid 기준입니다. 영상과 사진은 초상권 때문에 저장소에 올리지 않고 숫자만 기록합니다.
- Test split은 아직 한 번도 쓰지 않았습니다. 최종 후보를 확정한 뒤 1회만 평가합니다.

### 3.5 하드웨어를 바꿀 경우
| 대상 | 바뀌는 점 |
|---|---|
| Pi 5 (A76) | dotprod·fp16 지원 → INT8 QDQ(TAIL004 방식)가 실제로 빨라질 가능성. 같은 `rc_bench`로 다시 측정 |
| Hailo-8L / Coral | INT8 전용. 지금의 selective QDQ보다 full INT8 친화 구조(ReLU, 단순 연산)가 중요 → §3.2의 ReLU 전환이 그대로 이득 |
| Jetson | FP16 TensorRT. 해상도를 크게 올릴 수 있으므로 R33/R36 계열이 후보 |

## 4. 새 모델을 이 Zoo에 넣는 체크리스트

1. 학습: `01_model/scripts/16_train.py --config configs/<exp>.json` (로컬 보관소). `best.pt`에 `config`(image_width/height, fpn_channels, backbone_expansion)가 들어 있어야 합니다.
2. Export: `python -I tools/export_ckpt.py out/ best.pt` (학습 해상도 그대로). 입출력 계약은 README §5와 같아야 합니다(`images` → `boxes`, `scores`).
3. 정확도: `python -I tools/eval_onnx.py 2 out/*.onnx` (448×336 기준 프레임). 기존 표와 같은 조건입니다.
4. 지연: Pi에서 `rc_bench --onnx out/x.onnx --threads 3 --iters 40 --warmup 5 --csv`. governor performance, 온도와 `get_throttled`도 같이 기록합니다.
5. 임계값: `EVAL_THR=0.15,0.2,0.25,0.3,0.35 python -I tools/eval_onnx.py 2 out/x.onnx` → best F1 근처 + 현장 확인.
6. 기록: `models/`에 복사, `manifest.json`과 README 표에 추가하고 sha256을 적습니다. `rc_car_v2/config/config.json`에는 `sha256`을 넣어 둡니다.

## 5. 자료 위치 (로컬 보관소, 저장소에 없음)

| 자료 | 경로 (로컬 보관소 `deeplearning/` 기준. 작업 PC에서는 바탕화면 `folder/2026_01/deeplearning`) |
|---|---|
| 학습 코드 | `01_model/src/rc_detector/` (model, backbone, fpn, head, losses, metrics) |
| 데이터셋 | `01_model/data/processed/v1_grouped/{train,valid,test}` (YOLO 라벨, group-aware) |
| 실험 체크포인트 | `02_experiments/00_raw_laptop_results/2026_08_19/extracted_33_38/results.3x/results/training/<run>/checkpoints/best.pt` |
| S1·S2·R46 원본 | `03_deployment/2026-08-20_final-candidate-builds/*/source/*.pt` |
| 이번 벤치 작업 폴더 | `03_deployment/2026-12-06_pi4-model-zoo-benchmark/` (export 21종, 결과 원본) |

## 6. Pi 프로파일 스크립트

```python
# python3 prof.py model.onnx  (Pi, onnxruntime python)
import onnxruntime as ort, numpy as np, json, sys, collections, re, os
f = sys.argv[1]
so = ort.SessionOptions(); so.intra_op_num_threads = 3; so.enable_profiling = True
s = ort.InferenceSession(f, so, providers=["CPUExecutionProvider"])
_, _, H, W = s.get_inputs()[0].shape; x = np.random.rand(1, 3, H, W).astype(np.float32)
for _ in range(30): s.run(None, {"images": x})
ev = json.load(open(s.end_profiling()))
grp, op, tot = collections.Counter(), collections.Counter(), 0
for e in ev:
    if e.get("cat") != "Node" or not e["name"].endswith("_kernel_time"): continue
    n, d = e["name"][:-12], e["dur"]; tot += d; op[e["args"].get("op_name", "?")] += d
    grp["/".join(n.strip("/").split("/")[1:3])] += d
for k, v in grp.most_common(12): print(f"{100*v/tot:5.1f}%  {k}")
print({k: f"{100*v/tot:.0f}%" for k, v in op.most_common(6)})
```
