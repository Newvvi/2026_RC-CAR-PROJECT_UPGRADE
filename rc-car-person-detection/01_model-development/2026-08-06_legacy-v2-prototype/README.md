# 2026-08-06 초기 Person Detector v2 — Legacy

프로젝트 초기에 만든 사람 탐지 모델 v1(`finale`)과 v2의 학습 노트북, v2의 PyTorch 체크포인트, TorchScript 변환 코드입니다. 이후 DSConv+Residual, 경량 FPN, anchor-free head로 `rc_detector`를 새로 만들었으므로 이 폴더는 개발 이력 보존용입니다.

- **v1 (`finale`):** 수업에서 받은 모델을 변형하던 노트북 6개를 분석해 하나로 합친 버전입니다.
- **v2:** v1의 연산량과 박스 오차 문제를 보고 경량 백본과 anchor 5개로 구조를 다시 설계한 버전입니다.
- **만든 과정과 수치:** [초기 개발 일지](../2026-07-28_early-development-log/)에 있습니다.

> **정정 (2027-01-01):** 이 폴더를 "선생님이 제공한 결과 코드"로 설명했지만, 수업 모델은 출발점이었고 v1과 v2는 이 프로젝트에서 만들고 학습한 모델입니다.

## 포함 내용

- `person_detector_training_finale.ipynb`: v1 학습 노트북
- `person_detector_training_v2.ipynb`: v2 학습 노트북 (epoch 42까지의 출력 포함)
- `person_detector_training_finale_v2.ipynb`: 내용이 없는 빈 노트북
- `person_detector_v2_best.pth`: 당시 최고 체크포인트 (epoch 40, 격자 칸 기준 F1 0.262)
- `person_detector_v2_last.pth`: 당시 마지막 체크포인트 (epoch 42). 학습을 더 진행한 체크포인트는 [08-07 폴더](../../03_lightweight-deployment/2026-08-07_legacy-int8-onnx/)에 있음
- `person_detector_v2_best_script.pt`: TorchScript 변환 결과
- `convert_v2_pth_to_pt.py`: 변환 스크립트

## 사용 시 주의

- 추천 모델이 아닙니다. 데이터와 평가 기준이 달라 이후 실험 결과와 직접 비교할 수 없습니다.
- 이름의 "v2"는 당시 버전 번호이며, 2026-12에 새로 만든 [detector v2](../../07_post-project/2026-12-08_detector-v2-research/)와 다른 모델입니다.
- 이 다음 단계의 코드는 [`2026-08-12_custom-anchor-free-detector`](../2026-08-12_custom-anchor-free-detector/)입니다.
