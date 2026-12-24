# Person Detector v2 INT8 ONNX (선생님 제공 코드 기반, Legacy)

> **2026-08-07의 경량화 연습 기록입니다.** 선생님이 제공한 결과 코드와 초기 v2 모델로 "PyTorch → ONNX → INT8" 절차를 처음 돌려 본 것이고, 직접 설계한 모델이 아닙니다. INT8이 발전한 과정은 [`int8-model-evolution`](../2026-08-13_int8-model-evolution-and-finalists/)에, 팀 최종 모델은 [`05_final-release`](../../05_final-release/)에 있습니다.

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

정답 라벨로 잰 정확도와 Raspberry Pi 속도는 이 단계에서 측정하지 않았습니다.
