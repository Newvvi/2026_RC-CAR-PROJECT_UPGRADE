# RC카 사람 탐지 프로젝트

**Raspberry Pi 4만 달린 RC카가 카메라로 사람을 찾아, 위치와 거리를 화면에 표시하는 프로젝트입니다.**
사람을 찾는 AI 모델을 처음부터 직접 설계했고, Pi 4에서 실제로 재면서 더 빠르고 정확하게 고쳤습니다.

| | |
|---|---|
| 기간 | 2026-07 ~ 08 팀 프로젝트 → 2026-11 ~ 12 개인 개발 · 전시회(2026-11-25) · **2026-12-24 마무리** |
| 담당 | 팀 프로젝트에서 **AI 파트**, 이후 개인 개발에서 AI 모델 v2와 차량 프로그램(C++) |
| 장비 | Raspberry Pi 4B(GPU 없음), PiCar-X 차체, OV5647 카메라, BNO055 방향 센서 |
| 기술 | Python · PyTorch · ONNX Runtime · C++20 · OpenCV · Qt6 |

## 결과

![Pi 4 처리 시간과 정확도 비교](docs/images/result_speed_accuracy.png)

- **속도:** 팀 프로젝트의 최종 모델은 Pi 4에서 한 장에 155 ms가 걸렸습니다. 마지막에 만든 모델 B는 **58.6 ms(초당 17장)**입니다.
- **정확도:** 모델 B는 차에 실린 모델보다 네 가지 시험 사진에서 모두 정확합니다. 끝까지 아껴 둔 시험 사진(1회만 사용)에서도 mAP가 0.245에서 **0.317**로 올랐습니다.
- **지금 차의 기본 모델은 `S1_HN2`입니다.** 모델 B는 설정에 등록해 집에서 차에 올려 동작을 확인했고, 기본값은 바꾸지 않았습니다.

## 어떻게 동작하나

```mermaid
flowchart LR
  CAM["카메라<br/>초당 30장"] --> AI["사람 탐지 AI<br/>ONNX Runtime"]
  AI --> TRK["추적·거리 계산"]
  IMU["방향 센서"] --> TRK
  GPS["GPS (없어도 동작)"] --> TRK
  TRK --> UI["화면<br/>박스·거리·지도"]
  TRK --> SAFE["안전 장치<br/>비상 제동·신호 끊김 정지"]
  KEY["사람의 조종"] --> SAFE --> MOTOR["모터·조향"]
```

기본은 사람이 조종하고, AI 결과는 화면에 표시합니다. AI가 모터에 관여하는 기능(비상 제동, 사람 따라가기)은 따로 켜야 하며 실제 바닥에서는 시험하지 않았습니다.

## 풀었던 문제

| 문제 | 한 일 | 결과 |
|---|---|---|
| 공개 데이터의 학습용과 시험용에 같은 사진이 섞여 있었음 (1,283건) | 원본 사진 단위로 15,384장을 다시 나눔 | 같은 원본이 양쪽에 들어가는 일을 없앰 ([D9](rc-car-person-detection/06_retrospective/2026-11-25_decision-record/)) |
| 모델을 INT8로 줄이자 **사람이 없는 화면에서 오탐 273~406개** 발생 | 어느 층이 약한지 구간별로 시험해 Conv 19개만 줄임 | 크기 47% 감소, 원래 출력의 97.9% 유지 ([기록](rc-car-person-detection/03_lightweight-deployment/)) |
| 줄인 모델이 Pi 4에서 정말 빠른지 재지 못한 채 팀 프로젝트가 끝남 | 하드웨어를 가져와 모델 21종을 같은 조건으로 측정 | **INT8이 오히려 7% 느림**을 확인. 팀 최종 모델(155 ms) 대신 입력이 작은 FP32 모델(75 ms)을 차 기본으로 정함 ([모델 Zoo](rc-car-person-detection/07_post-project/2026-12-06_pi4-model-zoo/)) |
| 새로 설계한 모델의 정확도가 예전보다 낮게 나옴 (mAP 0.203) | 구조가 아니라 학습 방법을 의심해 옵티마이저만 바꿔 비교 | 같은 구조로 0.275. 이후 긴 학습과 지식 증류로 0.325 ([보고서](rc-car-person-detection/07_post-project/2026-12-08_detector-v2-research/FINAL_REPORT.md)) |
| GPS 연결이 끊기면 프로그램이 죽고, 그때 모터가 계속 돌 수 있었음 | 장치마다 따로 도는 구조로 차량 프로그램을 새로 작성 | GPS나 방향 센서가 없어도 동작하고, 오류나 연결 끊김에도 모터를 멈춤 ([`rc_car_v2`](rc_car_v2/)) |

## 둘러보기

| 알고 싶은 것 | 볼 곳 |
|---|---|
| **왜 그렇게 결정했나** | [의사결정 기록 D1~D22](rc-car-person-detection/06_retrospective/2026-11-25_decision-record/) |
| **AI 모델** | [AI 파트 안내](rc-car-person-detection/) → [v2 최종 보고서](rc-car-person-detection/07_post-project/2026-12-08_detector-v2-research/FINAL_REPORT.md) |
| **차량 프로그램 (C++)** | [`rc_car_v2` 안내](rc_car_v2/) → [구조 설계](rc_car_v2/docs/ARCHITECTURE_V3.md) |
| **바로 쓸 수 있는 모델** | [Pi 4 모델 Zoo](rc-car-person-detection/07_post-project/2026-12-06_pi4-model-zoo/) (파일, 성능표, Python 예제) |
| **이어지는 개발** | RC카 프로젝트는 끝났습니다. 모델 B는 [클린룸 프로젝트의 AI 모델 개발](https://github.com/Newvvi/2026_27_CLEANROOM-ENV-CONTROL/tree/main/ai-model)에서 전시용으로 이어서 개발합니다 |
| **전체 흐름과 용어** | [프로젝트 연표·모델 계보·용어집](docs/PROJECT_HISTORY.md) |

```text
├─ rc-car-person-detection/   AI: 데이터 → 모델 → 실험 → 경량화 → 릴리스 → 회고 → 개인 개발 (01~07 순서)
├─ rc_car_v2/                 차량 프로그램: 카메라, AI, 센서, 조종, 화면 (C++20, Qt6)
├─ legacy/                    팀 프로젝트와 11월까지의 차량 코드 (보관용)
└─ docs/                      연표·용어집, 점검 기록, 그림
```

## 한계와 하지 못한 것

- **모델 B는 집 안에서만 차에 올려 시연했습니다.** 운동장 같은 넓은 야외에서는 확인하지 않았습니다. 정확도 수치는 차가 아니라 PC에서 시험 사진으로 잰 값입니다.
- **비상 제동과 사람 따라가기는 모의 주행까지만 확인했습니다.** 화면에 표시되는 거리도 바닥에서 줄자로 다시 맞춰야 합니다. 지금 보정값은 카메라 높이 약 0.9 m에 해당해 실제 차와 맞지 않습니다.
- **멀리 있는 작은 사람은 잘 찾지 못합니다.** 모델 B도 키 16~32픽셀인 사람은 약 34%만 찾습니다.
- 새 GPS 모듈의 위치 수신, 부팅 시 자동 실행, Pi 5 비교는 하지 못했습니다.

## 팀과 출처

- 팀 프로젝트 원본 저장소는 `GGulBe/rc-car-project`입니다. 좌표 변환·GPS·지도는 [@GGulBe](https://github.com/GGulBe), 모터·조향·방향 센서 제어는 [@WooSICK](https://github.com/WooSICK), AI 파트는 [@Newvvi](https://github.com/Newvvi)가 맡았습니다.
- 학습 사진은 공개 데이터셋(Kaggle/Roboflow, COCO)을 썼습니다. 사진과 데이터셋은 저장소에 올리지 않았습니다.
- 문서의 "선생님"은 수업과 조언을 해 준 연구회 선배입니다.
