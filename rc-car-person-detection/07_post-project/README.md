# 07. 프로젝트 이후 개인 개발 (2026-11-25 ~ 12-24, 완료)

> **이어지는 곳:** 이 폴더는 끝난 기록입니다. 모델 개발은 [클린룸 저장소의 `ai-model/`](https://github.com/Newvvi/2026_27_CLEANROOM-ENV-CONTROL/tree/main/ai-model)에서 이어집니다. 전시 영상 채점 도구(`tools/overhead_ft/`)도 그곳에서 고칩니다.

팀 프로젝트에서 부족했던 **실제 기기 검증**을 직접 하고 탐지 모델을 끌어올린 기록입니다.

**결과 한 줄:** Pi 4에서 21종을 직접 재서 차 기본 모델을 정했고(팀 최종 155 → 75 ms), 구조부터 다시 설계한 v2 모델 B로 정확도와 속도를 함께 높였습니다(E1 mAP 0.254 → 0.325, 73.7 → 58.6 ms).

| 날짜 | 폴더 | 내용 |
|---|---|---|
| 2026-11-25 | [`improvement-roadmap`](2026-11-25_improvement-roadmap/) | 개선 실험 7가지 계획과 **실제로 한 것·못 한 것** |
| 2026-12-06 | [`pi4-model-zoo`](2026-12-06_pi4-model-zoo/) | Pi 4 모델 21종 비교, 차 모델 선정, 바로 쓸 수 있는 모델 모음 |
| 2026-12-06 | ↳ [`RETRAINING_GUIDE.md`](2026-12-06_pi4-model-zoo/RETRAINING_GUIDE.md) | 측정으로 알게 된 사실 (INT8, 해상도, 활성화 함수)과 재설계 계획 |
| 2026-12-08 | ↳ [`TEACHER_BASELINE.md`](2026-12-06_pi4-model-zoo/TEACHER_BASELINE.md) | 수업 때 받은 선생님 모델과 같은 조건 비교 |
| 2026-12-08~13 | [`detector-v2-research`](2026-12-08_detector-v2-research/) | v2 연구: 지연 지도 → 스크리닝 → 본학습 → 지식 증류 |
| 2026-12-13 | ↳ [`FINAL_REPORT.md`](2026-12-08_detector-v2-research/FINAL_REPORT.md) | **v2 최종 보고서** |

같은 기간에 만든 C++ 런타임은 [`rc_car_v2/`](../../rc_car_v2/)에 있습니다.

지킨 원칙은 세 가지입니다. 한 번에 한 변수만 바꾸고, 판정 규칙은 결과를 보기 전에 정하고, Test는 최종 후보를 확정한 뒤 1회만 썼습니다.
