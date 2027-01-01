# 프로젝트 연표 · 모델 계보 · 용어집

저장소 전체를 처음부터 끝까지 훑어볼 때 쓰는 문서입니다. 각 항목의 근거는 링크한 기록에 있습니다.

## 1. 연표

### 팀 프로젝트 (2026-07-11 ~ 08-21)

| 날짜 | 한 일 | 결과 | 기록 |
|---|---|---|---|
| 07-11 ~ 07-25 | 토요일 수업(OpenCV·스레드, PyTorch, 좌표 변환), 평일 차체 제작 | AI 파트를 맡음 | [D1~D4](../rc-car-person-detection/06_retrospective/2026-11-25_decision-record/) |
| 07-28 ~ 08-07 | 수업 모델을 변형한 노트북들을 합쳐 v1(`finale`)을 만들고, anchor 기반 v2로 다시 설계 | 목표(Precision·Recall 각 0.6)에 못 미침. v2는 8/7 ONNX·INT8 변환 연습에 사용 | [초기 개발 일지](../rc-car-person-detection/01_model-development/2026-07-28_early-development-log/) |
| 08-06 ~ 08-12 | 데이터를 원본 단위로 다시 나누고 모델을 처음부터 설계 | 파라미터 약 32만 개의 v1 탐지기 | [`01`](../rc-car-person-detection/01_model-development/) |
| 08-08 ~ 08-18 | 초기 모델의 v4와, anchor를 없앤 v5를 따로 작성 | v4는 실행 오류가 남았고 v5는 파일 유실로 미완성. 이후 개발은 v1 탐지기(`rc_detector`)로 이어감 | [초기 개발 일지](../rc-car-person-detection/01_model-development/2026-07-28_early-development-log/) |
| 08-12 | 임시 모델로 Pi 4 첫 측정 | 카메라부터 결과까지 138 ms, 2 threads가 안정적 | [Pi 1차 측정](../rc-car-person-detection/03_lightweight-deployment/2026-08-12_raspberry-pi-first-benchmark/) |
| 08-13 ~ 08-20 | 학교 노트북 6대와 집 노트북으로 병렬 학습 | 최고 mAP는 R33 0.301, 배포용은 R46 0.262 | [`02`](../rc-car-person-detection/02_training-experiments/) |
| 08-16 ~ 08-20 | 전체 INT8의 오탐 문제를 찾아 일부 층만 INT8로 변환 | TAIL004 (0.70 MiB, 크기 47% 감소) | [`03`](../rc-car-person-detection/03_lightweight-deployment/) |
| 08-20 ~ 08-21 | 최종 모델과 통합 규격을 고정 | 팀 릴리스 | [`05`](../rc-car-person-detection/05_final-release/) |

### 전시회와 개인 개발 (2026-11 ~ 12)

| 날짜 | 한 일 | 결과 | 기록 |
|---|---|---|---|
| 11-09 | 팀 코드의 복사본에서 안전 종료·입력 끊김 정지를 정리 | `opt_v2` | [`legacy`](../legacy/) |
| 11-25 | **동아리 전시회.** 전체 과정 회고 | 의사결정 기록, R46 약점 분석 | [`06`](../rc-car-person-detection/06_retrospective/) |
| 12-06 | Pi 4에서 모델 21종 측정, 차량 프로그램 새로 작성 | 차 기본 모델을 S1_HN2로 교체 | [모델 Zoo](../rc-car-person-detection/07_post-project/2026-12-06_pi4-model-zoo/) · [`SPEC_V2`](../rc_car_v2/docs/SPEC_V2.md) |
| 12-08 | 선생님 모델과 같은 조건으로 비교 | 받은 그대로보다 mAP 2.8배. 버그를 고친 버전과는 정확도가 비슷하고 1.8배 빠름 | [`TEACHER_BASELINE`](../rc-car-person-detection/07_post-project/2026-12-06_pi4-model-zoo/TEACHER_BASELINE.md) |
| 12-08 ~ 12-13 | 탐지기 v2: 속도 지도 → 후보 5종 → 본학습 → 지식 증류 | 최종 모델 B (58.6 ms, 목표 12개 중 10개 충족) | [`FINAL_REPORT`](../rc-car-person-detection/07_post-project/2026-12-08_detector-v2-research/FINAL_REPORT.md) |
| 12-11 ~ 12-13 | 차량 프로그램 V3: 코어 배치, 추적, 비상 제동, 사람 따라가기 | 모의 주행으로 검증 | [`ARCHITECTURE_V3`](../rc_car_v2/docs/ARCHITECTURE_V3.md) |
| 12-19 ~ 12-20 | 문서와 코드의 모순 11건 점검 | 9건 수정, 2건 보류 | [점검 기록](review/consistency-findings-2026-12-19.md) |
| 12-24 | 저장소 최종 정리 | 프로젝트 마무리 | [정리 기록](review/final-cleanup-2026-12-24.md) |

## 2. 모델 계보

```mermaid
flowchart TD
  T["선생님 수업 모델"] --> TMP["8/12 임시 모델<br/>(연동 확인용)"]
  T -->|"변형한 노트북을 통합"| F["초기 v1 (finale)"]
  F -->|"구조를 다시 설계"| P2["초기 v2 (anchor 5개)<br/>8/7 INT8 연습"]
  P2 --> P4["초기 v4 · v5<br/>미완성"]
  V1["v1 탐지기 rc_detector<br/>직접 설계, 32만 파라미터"] --> R4["results.4 → results.14"]
  R4 --> S1["S1 (= results20)<br/>320×240"]
  S1 -->|"사람 없는 운동장 사진 추가"| HN["<b>S1_HN2</b><br/>차 기본 모델"]
  V1 --> R33["R33 576×432<br/>v1 최고 정확도, 느림"]
  V1 --> R46["R46 448×336"]
  R46 -->|"Conv 19개만 INT8"| TAIL["<b>TAIL004</b><br/>팀 최종 릴리스"]
  HN -.->|"구조부터 다시 설계"| V2["v2 탐지기 rc_detector_v2<br/>후보 A~E"]
  Y["yolo26n (교사)"] -.->|"지식 증류"| B
  V2 --> B["<b>B (p3_kd_B_s1)</b><br/>연구 최종 모델"]
```

| 모델 | 입력 | Pi 4 처리 시간 | mAP50:95 (12-06 기준 평가) | mAP50:95 (E1) | 역할 |
|---|---|---:|---:|---:|---|
| TAIL004 | 448×336 INT8 | 155 ms | 0.259 | – | 팀 프로젝트 최종 릴리스 (2026-08-20) |
| S1_HN2 | 320×240 FP32 | 74~75 ms | 0.267 | 0.254 | **차의 기본 모델** (2026-12-06 ~) |
| v2 B | 320×240 FP32 | **58.6 ms** | – | **0.325** | 연구 최종 모델 (2026-12-13). 집에서 차로 시연함, 기본 모델은 아님 |

두 평가는 사진 수와 축소 방식이 달라 서로 비교하지 않습니다. S1_HN2의 두 값이 다른 것도 이 때문입니다.

2026-11-25 전시회 때 차에서 돌던 것은 팀 통합 코드의 `S1_HN2` INT8 파일입니다. 팀 README는 TAIL004로 적었지만, 실제 코드(`legacy/team_deployed_2026-11-25/rc_car_cpp/main.cpp` 148행)는 S1_HN2를 불러옵니다.

## 3. 헷갈리기 쉬운 이름

**"v2"가 네 군데에 나오고, 모두 다른 것입니다.**

| 이름 | 뜻 |
|---|---|
| Person Detector v2 (`2026-08-06_legacy-v2-prototype`) | 8월 초에 만든 anchor 기반 초기 모델. 수업 모델을 변형한 노트북에서 출발해 구조를 다시 설계함 |
| `opt_v2` | 팀 차량 코드를 11월에 정리한 복사본 |
| `rc_car_v2` | 12월에 새로 쓴 차량 프로그램. 폴더 이름은 v2지만 V3 기능까지 들어 있음 |
| detector v2 (`rc_detector_v2`) | 12월에 새로 설계한 탐지 모델 |

**"v1"과 "v4"도 두 가지씩 있습니다.**

| 이름 | 뜻 |
|---|---|
| 초기 v1 (`finale`) | 7월 말의 통합 노트북. 약 98만 파라미터 |
| v1 탐지기 (`rc_detector`) | 8월에 직접 설계한 탐지기. 약 32만 파라미터. R46, TAIL004, S1_HN2의 바탕 |
| 초기 v4 | v2를 고친 anchor 기반 노트북. 저장소에 파일 없음 |
| temporary v4 | 8/12 임시 모델. 수업 모델과 같은 구조, 약 287만 파라미터 |

**실험 번호도 세 종류입니다.**

| 표기 | 뜻 |
|---|---|
| `results.4`, `results20` | 노트북에서 회수한 결과 묶음 번호 |
| `results.33.zip` ~ `results.38.zip` | 8/19에 회수한 압축 파일. R33~R38 실험과 다름 |
| R22 ~ R50 | 개별 학습 실험 번호 (예: R46 = 448×336, seed 15) |

**그 밖의 용어**

| 용어 | 뜻 |
|---|---|
| mAP50:95 | 탐지 정확도의 대표 지표. 박스가 정답과 얼마나 정확히 겹치는지까지 봄 (0~1, 높을수록 좋음) |
| Recall / Precision | 실제 사람 중 찾은 비율 / 찾았다고 한 것 중 진짜 사람의 비율 |
| FP32 / INT8 | 모델 안의 숫자를 32비트 소수 / 8비트 정수로 저장하는 방식 |
| hard-negative (HN) | 사람이 없는데 사람으로 착각하기 쉬운 사진. 오탐을 줄이려고 학습에 넣음 |
| 지식 증류 (KD) | 큰 모델(교사)의 예측을 따라 작은 모델을 학습시키는 방법 |
| 선생님 모델 / 증류 교사 | 수업에서 받은 모델 / KD에 쓴 yolo26n. 서로 다름 |
| E1 · E2 · E3 · T | v2 연구의 평가셋: 검증 1,531장 · 겹침 없는 235장(개발)과 509장(최종) · COCO 2,686장 · 시험 1,531장 |
| AEB (`SAFETY_STOP`) | 앞에 사람이 있으면 전진을 막는 비상 제동 |
| PFC | 추적·속도 추정·제어를 초당 50번 도는 제어 루프 |
