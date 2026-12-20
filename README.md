# 2026 Summer Vacation Projects

2026년 여름방학 동안 진행한 개발 프로젝트와 실험 기록, 그리고 이후의 회고와 개인 개발을 정리하는 개인 저장소입니다.

## 지금 상태 (2026-12-13)

| 항목 | 상태 |
|---|---|
| RC카 탑재 모델 | `S1_HN2 320×240 FP32` (Pi 4 약 74 ms) · 실차에는 2026-11-25부터 S1_HN2 INT8, 2026-12-06 rc_car_v2 기본을 TAIL004에서 S1_HN2 FP32(zoo)로 확정 |
| 다음 탑재 후보 | **rc_detector v2 B (`p3_kd_B_s1`)**: Pi 4 58.6 ms, 모든 평가셋에서 S1_HN2보다 mAP 높음(test +0.072), KPI 10/12 · 차 등록 완료(12-13, 비활성), 전환은 실차 확인 뒤 |
| RC카 런타임 | [`rc_car_v2/`](./rc_car_v2/): 하드웨어 독립 C++ 런타임 + Qt UI ([`SPEC.md`](./SPEC.md)). **V3 코어(AEB `SAFETY_STOP`, `PERSON_FOLLOW`, 50 Hz PFC, 코어 고정)를 12-13 main에 병합**([`ARCHITECTURE_V3.md`](./rc_car_v2/ARCHITECTURE_V3.md)). `--drive simulated`로만 검증, 실차 바닥 보정·Step 3 시험 전 ([`HARDWARE_SETUP.md`](./rc_car_v2/HARDWARE_SETUP.md)) |

## 최근 기록 (최신순)

| 날짜 | 내용 | 바로가기 |
|---|---|---|
| 2026-12-13 | **RC카 런타임 V3 코어 병합**(`13d4b62`): AEB·사람 추종·PFC 루프·코어 고정, 하드웨어 연결 가이드 | [`ARCHITECTURE_V3.md`](./rc_car_v2/ARCHITECTURE_V3.md) · [`HARDWARE_SETUP.md`](./rc_car_v2/HARDWARE_SETUP.md) |
| 2026-12-13 | **detector v2 Phase 3 완료**: KD + seed 2 평가로 최종 모델 B 선정, 운영 임계값 0.25, Pi 4 최종 벤치 | [`FINAL_REPORT.md`](./rc-car-person-detection/07_post-project/2026-12-08_detector-v2-research/FINAL_REPORT.md) · [`PHASE3_REPORT.md`](./rc-car-person-detection/07_post-project/2026-12-08_detector-v2-research/PHASE3_REPORT.md) |
| 2026-12-10 ~ 12 | detector v2 Phase 2b 본학습(100 epoch), 후보 C·B 선정 | [`PHASE2B_REPORT.md`](./rc-car-person-detection/07_post-project/2026-12-08_detector-v2-research/PHASE2B_REPORT.md) |
| 2026-12-08 ~ 10 | detector v2 시작: Pi 4 지연 지도, 기준선, Phase 1 스크리닝, Phase 2a 옵티마이저 점검(AdamW) | [연구 폴더 README](./rc-car-person-detection/07_post-project/2026-12-08_detector-v2-research/) |
| 2026-12-08 | 수업 자료 선생님 모델과 같은 조건 비교: mAP 2.8배, 1.8배 빠름, 9분의 1 크기 | [`TEACHER_BASELINE.md`](./rc-car-person-detection/07_post-project/2026-12-06_pi4-model-zoo/TEACHER_BASELINE.md) |
| 2026-12-06 | Pi 4 모델 21종 재비교, rc_car_v2 기본 모델을 S1_HN2 FP32로 확정(실차 S1_HN2 INT8은 11-25부터), 모델 Zoo와 재학습 가이드 | [`2026-12-06_pi4-model-zoo`](./rc-car-person-detection/07_post-project/2026-12-06_pi4-model-zoo/) |
| 2026-12-06 | RC카 런타임 v2 (Phase 1 코어, Phase 2 Qt UI, Phase 3 모델 선택) | [`rc_car_v2/`](./rc_car_v2/) · [`SPEC.md`](./SPEC.md) |
| 2026-11-25 | 회고: 의사결정 기록, R46 오류 분석, 개인 개발 로드맵 | [`06_retrospective`](./rc-car-person-detection/06_retrospective/) · [`07_post-project`](./rc-car-person-detection/07_post-project/) |
| 2026-08-06 ~ 08-21 | 팀 프로젝트: 개발, 실험, 경량화, 릴리스(TAIL004) | [`rc-car-person-detection/`](./rc-car-person-detection/) `01` ~ `05` |

## 저장소 구조

| 폴더 | 내용 |
|---|---|
| [`rc-car-person-detection/`](./rc-car-person-detection/) | 사람 탐지 AI 파트 전체 기록: 데이터, 모델 설계, 학습 실험, 경량화, 릴리스, 회고, 이후 개인 개발 |
| [`rc_car_v2/`](./rc_car_v2/) | 하드웨어 독립 RC카 런타임 (C++, Qt6, ONNX Runtime). 설계는 [`SPEC.md`](./SPEC.md) |
| [`rc_car_cpp/`](./rc_car_cpp/) | 원본 협업 저장소(`GGulBe/rc-car-project`)에서 가져온 하드웨어 드라이버 C++ 코드 (모터, PWM, GPIO, IMU) |
| [`legacy_pi_qt_gps/`](./legacy_pi_qt_gps/) | 2026-12-06 Pi에서 가져온 기존 소스 스냅샷 (원본은 수정하지 않음) |

## RC Car Person Detection

Raspberry Pi 4 + PiCar-X 기반 RC카에서 실시간으로 사람을 탐지하기 위한 경량 객체 탐지 모델을 처음부터 설계하고 배포한 AI 파트 기록입니다.

- 프로젝트 폴더: [`rc-car-person-detection/`](./rc-car-person-detection/)
- 원본 협업 저장소: `GGulBe/rc-car-project` · 브랜치 `ai-model` · 기준 커밋 `76c814c5ee31d6903c48ba61b9ebbc59e7d55047`
- 방학 최종 릴리스 모델: TAIL004 (R46 448×336 기반 선택적 INT8, 0.70 MiB)
- 개발 흐름: 데이터 감사 → 모델 설계 → 반복 학습·비교 → ONNX/INT8 경량화 → Raspberry Pi 실차 벤치마크 → 최종 모델 선정

| 핵심 숫자 (방학 프로젝트 기준) | 값 |
|---|---|
| 데이터 | 15,384장, 사람 박스 113,460개, split 간 누수 0 |
| 모델 | DSConv + Residual · FPN48(P2~P5) · anchor-free, 약 32만 파라미터 |
| R46 (Valid) | mAP50:95 0.262 · Precision 0.817 · Recall 0.413 |
| TAIL004 | INT8 Conv 19개, 크기 47% 감소, FP32 출력 보존 97.90% |

> 저장소에서는 연구회 선배를 "선생님"으로 표기합니다. 날짜 폴더는 그 시점의 기록이며, 이후 확인한 사실은 날짜를 적은 추가 노트로 덧붙입니다.
