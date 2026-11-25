# 01. 모델 개발

> **2026-11-25 추가 · 읽는 법:** 날짜 폴더는 그 시점의 기록이라 "예정", "진행 중", "아직" 같은 문구는 당시 상태를 뜻한다. 최종 결과는 [`05_final-release`](../05_final-release/), 이후 회고와 재분석은 [`06_retrospective`](../06_retrospective/), 개인 개발 계획은 [`07_post-project`](../07_post-project/)를 본다.

데이터 분할, 모델 구조, 손실 함수, 학습·평가 코드가 있는 파트입니다.

| 날짜 | 폴더 | 상태 | 설명 |
|---|---|---|---|
| 2026-08-06 | [`2026-08-06_legacy-v2-prototype`](2026-08-06_legacy-v2-prototype/) | Legacy | 프로젝트 초기에 사용한 v2 학습 노트북과 체크포인트 |
| 2026-08-12 | [`2026-08-12_custom-anchor-free-detector`](2026-08-12_custom-anchor-free-detector/) | **현재 개발 기준** | group-aware 데이터 파이프라인과 직접 설계한 경량 anchor-free detector |

새 학습이나 코드 검토는 `2026-08-12_custom-anchor-free-detector`에서 시작합니다. Legacy 폴더는 설계 변화 과정을 확인할 때만 사용합니다.
