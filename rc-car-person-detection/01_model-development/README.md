# 01. 모델 개발

데이터 분할, 모델 구조, 손실 함수, 학습·평가 코드가 있는 단계입니다.

> 날짜 폴더는 **그 시점의 기록**입니다. "현재", "예정" 같은 말은 당시 상태를 뜻하고, 이후 결과는 각 문서 맨 위에 적었습니다.

| 날짜 | 폴더 | 상태 | 설명 |
|---|---|---|---|
| 2026-07-28 | [`early-development-log`](2026-07-28_early-development-log/) | 과거 | 7/28 ~ 8/18 초기 모델(v1 `finale`, v2, v4, v5)의 개발 일지. 문제와 원인, 실험 수치, `rc_detector`와의 관계 |
| 2026-08-06 | [`legacy-v2-prototype`](2026-08-06_legacy-v2-prototype/) | 과거 | v1 `finale`와 v2(anchor 기반)의 학습 노트북, v2 체크포인트 |
| 2026-08-12 | [`custom-anchor-free-detector`](2026-08-12_custom-anchor-free-detector/) | **v1 계열의 기준 코드** | 데이터 누수 없는 분할과 직접 설계한 경량 anchor-free 탐지기. R46, TAIL004, S1_HN2가 모두 이 코드에서 나옴 |

코드를 볼 때는 `2026-08-12_custom-anchor-free-detector`에서 시작하세요. 12월에 구조부터 다시 설계한 v2 코드는 [`07_post-project/2026-12-08_detector-v2-research`](../07_post-project/2026-12-08_detector-v2-research/)에 있습니다.
