# 2026 Summer Vacation Projects

2026년 여름방학 동안 진행한 개발 프로젝트와 실험 기록, 그리고 이후의 회고와 개인 개발을 정리하는 개인 저장소입니다.

## RC Car Person Detection

Raspberry Pi 4 + PiCar-X 기반 RC카에서 실시간으로 사람을 탐지하기 위한 경량 객체 탐지 모델을 처음부터 설계하고 배포한 AI 파트 기록입니다.

- 프로젝트 폴더: [`rc-car-person-detection/`](./rc-car-person-detection/)
- 원본 협업 저장소: `GGulBe/rc-car-project` · 브랜치 `ai-model` · 기준 커밋 `76c814c5ee31d6903c48ba61b9ebbc59e7d55047`
- 최종 선택 모델: TAIL004 (R46 448×336 기반 선택적 INT8, 0.70 MiB)
- 2026-12-06 갱신: Pi 4 실측 재비교 후 RC카 탑재 모델을 S1_HN2 320×240 FP32로 변경. 재사용 가능한 Pi 4 모델 Zoo와 재학습 가이드: [`07_post-project/2026-12-06_pi4-model-zoo`](./rc-car-person-detection/07_post-project/2026-12-06_pi4-model-zoo/)
- 2026-12-08 갱신: 수업 자료 선생님 모델과 같은 조건(누수 없는 509장, 같은 320×240, 같은 Pi 4) 비교. 받은 모델 대비 mAP 2.8배·1.8배 빠름·9분의 1 크기: [`TEACHER_BASELINE.md`](./rc-car-person-detection/07_post-project/2026-12-06_pi4-model-zoo/TEACHER_BASELINE.md)
- 개발 흐름: 데이터 감사 → 모델 설계 → 반복 학습·비교 → ONNX/INT8 경량화 → Raspberry Pi 실차 벤치마크 → 최종 모델 선정

| 핵심 숫자 | 값 |
|---|---|
| 데이터 | 15,384장, 사람 박스 113,460개, split 간 누수 0 |
| 모델 | DSConv + Residual · FPN48(P2~P5) · anchor-free, 약 32만 파라미터 |
| R46 (Valid) | mAP50:95 0.262 · Precision 0.817 · Recall 0.413 |
| TAIL004 | INT8 Conv 19개, 크기 47% 감소, FP32 출력 보존 97.90% |

| 기간 | 내용 | 위치 |
|---|---|---|
| 2026-08-06 ~ 08-21 | 팀 프로젝트: 개발, 실험, 경량화, 릴리스 | `01` ~ `05` |
| 2026-11-25 | 전시회 준비와 회고: 의사결정 기록, R46 오류 분석, 수업 연결 | [`06_retrospective`](./rc-car-person-detection/06_retrospective/) |
| 2026-11-25 ~ | 하드웨어를 가져와 실기 검증과 성능 개선 | [`07_post-project`](./rc-car-person-detection/07_post-project/) |

> 저장소에서는 연구회 선배를 "선생님"으로 표기합니다. 날짜 폴더는 그 시점의 기록이며, 이후 확인한 사실은 날짜를 적은 추가 노트로 덧붙입니다.
