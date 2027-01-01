# Person Detector v2 INT8 ONNX (초기 모델, Legacy)

> **2026-08-07의 경량화 연습 기록입니다.** 초기에 만든 anchor 기반 v2 모델로 "PyTorch → ONNX → INT8" 절차를 처음 돌려 본 것이고, 최종 모델의 바탕이 된 `rc_detector`와는 다른 모델입니다. v2를 만든 과정은 [초기 개발 일지](../../01_model-development/2026-07-28_early-development-log/)에 있습니다. INT8이 발전한 과정은 [`int8-model-evolution`](../2026-08-13_int8-model-evolution-and-finalists/)에, 팀 최종 모델은 [`05_final-release`](../../05_final-release/)에 있습니다.

> **정정 (2027-01-01):** 이 모델을 "선생님이 제공한 결과 코드"로 설명했지만, 수업 모델을 변형한 노트북에서 출발해 구조를 다시 설계하고 직접 학습한 모델입니다.

## 변환 과정

| 순서 | 스크립트 | 하는 일 | 결과 |
|---:|---|---|---|
| 1 | `convert_to_onnx.py` | `person_detector_v2_best.pth`를 ONNX(opset 17)로 변환 | `person_detector_v2_best.onnx` (+ `.onnx.data`) |
| 2 | `verify_onnx.py` | FP32 ONNX 확인 | |
| 3 | `quantize_int8.py` | calibration 이미지 최대 100장으로 정적 INT8 양자화 (activation·weight 모두 QInt8) | `person_detector_v2_best_int8.onnx` |
| 4 | `int8.onnx.test.py` | INT8 모델을 ONNX Runtime으로 실행 | 통과 |

## 입출력

| | shape |
|---|---|
| 입력 | `[batch, 3, 240, 320]` |
| 출력 | `[1, 5, 5, 30, 40]` (anchor 5개 × 값 5개 × 30×40 grid) |

## 그 밖의 파일

- `person_detector_model.py`, `person_detector_training_v2.ipynb`: 모델 구조와 학습 노트북
- `export_current_checkpoint.py`, `person_detector_v2_script.pt`: 카메라 연동용 TorchScript 내보내기
- `camera_detection_v2.py`: OpenCV 카메라 시험 코드
- `person_detector_v2_last.pth`: 마지막 epoch 체크포인트

INT8 모델의 정확도와 Raspberry Pi 속도는 이 단계에서 측정하지 않았습니다. 변환 전 체크포인트(`person_detector_v2_best.pth`, epoch 72)에는 검증셋 F1이 0.304, threshold를 0.30으로 맞춘 뒤 0.394로 저장돼 있습니다. 격자 칸 기준 값이라 이후 모델의 F1이나 mAP와 비교할 수 없습니다.
