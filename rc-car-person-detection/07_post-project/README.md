# 07. 프로젝트 이후 개인 개발 (2026-11-25 시작)

팀 프로젝트가 끝난 뒤 RC카 하드웨어를 집으로 가져와, AI 파트가 부족했던 **실기 검증**을 직접 하고 탐지 모델의 성능을 끌어올리는 개인 개발 기록이다. 새 기록은 기존과 같이 `YYYY-MM-DD_주제` 폴더로 추가한다.

| 날짜 | 폴더 | 내용 |
|---|---|---|
| 2026-11-25 | [`2026-11-25_improvement-roadmap`](2026-11-25_improvement-roadmap/) | 개선 실험 순서, 판단 기준, 측정 양식 |
| 2026-12-06 | [`2026-12-06_pi4-model-zoo`](2026-12-06_pi4-model-zoo/) | Pi 4 모델 21종 비교(정확도·지연·프로파일), RC카 모델 선정, 재사용 모델 Zoo, [재학습 가이드](2026-12-06_pi4-model-zoo/RETRAINING_GUIDE.md) |
| 2026-12-08 | [`2026-12-06_pi4-model-zoo/TEACHER_BASELINE.md`](2026-12-06_pi4-model-zoo/TEACHER_BASELINE.md) | 선생님 모델(수업 자료)과 같은 조건 비교: 누수 없는 clean 509장, Pi 4 실측, 노트북 디코드 버그 분석, RC카 UI 비교 모드 |
| 2026-12-08 | [`2026-12-08_detector-v2-research`](2026-12-08_detector-v2-research/) | 자체 탐지기 v2 연구: Pi 4 지연 맵, 베이스라인, 통합 학습/평가 스크립트, Colab 노트북 ([학습 가이드](2026-12-08_detector-v2-research/TRAINING_GUIDE.md)) |
| 2026-12-13 | [`2026-12-08_detector-v2-research/FINAL_REPORT.md`](2026-12-08_detector-v2-research/FINAL_REPORT.md) | **v2 Phase 3 완료, 최종 모델 B (`p3_kd_B_s1`)**: Pi 4 58.6 ms, S1_HN2보다 모든 평가셋에서 mAP 높음(test +0.072), KPI 10/12, 운영 임계값 0.25. 차 배포는 승인 대기 |

원칙은 프로젝트 때와 같다. 한 번에 한 변수만 바꾸고, 비교는 v1_grouped Valid에서 하며, Test는 후보를 확정한 뒤 1회만 쓴다. 최종 릴리스(`05_final-release/2026-08-20_tail004`)는 덮어쓰지 않고, 새 후보는 새 날짜 폴더로 낸다.

> 학교 RC카 하드웨어는 반납 대상이므로, 방학 당시 팀 코드와 SD 카드 내용은 수정하지 않고 별도 작업 공간에서 진행한다.
