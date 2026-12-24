# Person Detector TAIL004 — 팀 프로젝트 최종 릴리스 (2026-08-20)

## 바로 사용할 파일

[`models/person_detector_tail004_int8.onnx`](models/person_detector_tail004_int8.onnx)

SHA-256:

```text
230755c15376065bdfbcea44cbc9259d9691ec48319bc96bdbfb15c38b3e01be
```

FP32 회귀 비교가 필요하면 [`models/person_detector_r46_fp32_reference.onnx`](models/person_detector_r46_fp32_reference.onnx)을 사용한다.

## 고정 사양

| 항목 | 값 |
|---|---|
| Source | R46 `r46_final448_seed15_100e`, epoch 25 |
| Architecture | DSConv+Residual backbone, FPN48, anchor-free head |
| Model input | `images`, float32 `[1,3,336,448]`, RGB, 0~1 |
| Model output | `boxes` `[1,12502,4]`, `scores` `[1,12502]` |
| Quantization | QDQ selective INT8, Q2 tail4 + Q3 + Q4 |
| Starting threshold | confidence 0.25, NMS IoU 0.5 |
| Runtime | Raspberry Pi, ONNX Runtime C++ CPU |
| Camera input | OpenCV C++ 320×240 `CV_8UC3` BGR |

## 실행 파이프라인

```text
OpenCV C++ camera (320×240 BGR)
  → capture timestamp / frame_id
  → BGR→RGB
  → 448×336 letterbox, float32 / 255, NCHW
  → ONNX Runtime C++
  → confidence filter 0.25
  → NMS 0.5
  → original 320×240 coordinates
  → persons[] 전달
```

ONNX Runtime은 카메라를 열지 않는다. OpenCV가 프레임을 획득하고 ONNX Runtime은 모델 추론만 담당한다.

구현 세부사항은 [`INTEGRATION_CONTRACT.md`](INTEGRATION_CONTRACT.md), 정확도와 한계는 [`MODEL_CARD.md`](MODEL_CARD.md)를 확인한다.

## 최종 선택 근거

- R46은 448×336 후보 중 Recall 0.412851, small recall 0.155005로 가장 균형이 좋았다.
- TAIL004는 FP32 detection retain 97.90%, mean IoU 0.9746을 유지했다.
- FP32 대비 모델 크기를 47.25% 줄였다.
- Q3Q4 control보다 4개 Conv를 더 INT8로 전환하면서 보존율을 유지했다.
- TAIL006보다 양자화 범위를 보수적으로 제한하고 라즈베리파이 실기 안정성을 우선했다.

오프라인 수치와 전체 비교는 `03_lightweight-deployment/2026-08-20_r46-tail004-final/`에 보존되어 있다.

## 릴리스 이후 확인한 사실

- **실차 적용 (2026-11-25 확인):** 모델 적용과 코드 통합은 캘리브레이션 팀이 맡았고, 팀 통합 코드는 이 릴리스와 다른 설정(카메라 448×336, 모델 `S1_HN2` 320)을 쓰고 있었다. 자세한 내용은 [`INTEGRATION_CONTRACT.md`의 확인 노트](INTEGRATION_CONTRACT.md#릴리스-이후-확인-노트)에 있다.
- **Pi 4 실측 (2026-12-06, 3 threads):** TAIL004 155 ms(6.5 FPS), R46 FP32 145 ms(6.9 FPS). INT8은 크기만 줄이고 속도는 높이지 못했다.
- **기준 점수:** 시작값 0.25보다 **0.20**이 낫다(F1 0.549 → 0.601). `rc_car_v2` 설정에는 0.20을 넣었다.
- **차의 기본 모델은 바뀌었다.** 같은 날 비교에서 `S1_HN2` 320×240 FP32가 75 ms에 Recall도 높아 기본 모델이 됐다([모델 Zoo](../../07_post-project/2026-12-06_pi4-model-zoo/)). 새 프로젝트에 쓸 모델은 Zoo에서 고르는 것이 좋다.
