# 개선 로드맵 (2026-11-25)

근거: [`06_retrospective/2026-11-25_r46-error-analysis`](../../06_retrospective/2026-11-25_r46-error-analysis/), `05_final-release/2026-08-20_tail004/MODEL_CARD.md`의 알려진 한계.

## 출발점

| 항목 | 현재 값 (R46 / TAIL004) |
|---|---|
| Valid mAP50:95 / AP50 / AP75 | 0.262 / 0.561 / 0.211 |
| Precision / Recall / F1(0.25) | 0.817 / 0.413 / 0.549 |
| tiny / small Recall | 0.002 / 0.155 |
| 배포 모델 | TAIL004, 0.70 MiB, FP32 출력 보존 97.90% |
| Pi 실측 | 8/12 임시 모델 2 threads 카메라→결과 137.75 ms, 8/18 통합(results20 INT8) 21~27 FPS. **TAIL004 통합 수치표는 없음** |
| Test split | 미평가 |

## 실험 순서 (비용이 싼 것부터)

| 순서 | 실험 | 근거 | 재학습 | 측정 양식 | 판단 기준 |
|---|---|---|---|---|---|
| 1 | TAIL004 Pi 통합 수치표 | 최종 모델 실기 수치 공백 | 없음 | `templates/pi_benchmark.csv` | 2 threads에서 75°C 미만으로 10분 이상, 목표 5~10 FPS 이상 |
| 2 | 운동장 기준 점수 0.15~0.40 비교 | F1 최고점이 약 0.19 | 없음 | `templates/field_threshold_sweep.csv` | 사람 놓침 감소 대비 반복 오탐이 늘지 않는 값 |
| 3 | 거리별 탐지 범위, 부분 가림 평가 | tiny Recall 0.002 | 없음 | `templates/distance_range.csv` | "몇 m까지 안정적으로 잡는지"를 수치로 명시 |
| 4 | 운동장 무인 사진 hard-negative를 R46에 재적용 | D13 절차 보존 | 짧게 | 기존 hard-negative 평가 60장 | 고정 FP 감소 + Valid Recall 유지 |
| 5 | 작은 사람 증강·손실 가중 | 학습 후반 small Recall 하락 | 있음 | history.csv | small Recall 상승, 전체 mAP 유지 |
| 6 | 사전학습 경량 backbone 비교, 깊이 축 실험 | 처음부터 학습의 한계, 미실험 축 | 있음 | history.csv + 1번 양식 | 정확도 이득이 Pi 속도·발열 비용을 감수할 만한가 |
| 7 | 후보 확정 후 Test 1회 공식 평가 | 지금까지 전부 Valid | 없음 | summary.json | 결과를 새 릴리스 폴더에 기록 |

명암 증강은 낮 환경 가정으로 제외했으므로, 3번에서 구름·역광·그림자 장면의 미탐이 많이 보일 때만 5번에 추가 후보로 넣는다.

## 기록 규칙

- 실험마다 `07_post-project/YYYY-MM-DD_주제/README.md`에 목적, 바꾼 변수 하나, 결과, 결론을 남긴다.
- 영상·사진은 저장하지 않고 숫자 결과만 남긴다(초상권). 무인 장면 사진만 hard-negative용으로 보관한다.
- 새 배포 후보는 SHA-256과 함께 기록하고, TAIL004와 같은 양식으로 비교한다.
