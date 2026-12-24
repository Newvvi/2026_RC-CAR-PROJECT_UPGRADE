# 04. 팀 연동 및 전달

AI 개발·경량화 결과를 캘리브레이션 팀과 로봇 제어 담당에게 넘기기 위해 만든 자료입니다.

> 날짜 폴더는 **그 시점의 기록**입니다. "현재", "예정" 같은 말은 당시 상태를 뜻하고, 이후 결과는 각 문서 맨 위에 적었습니다.

| 날짜 | 문서 | 대상 | 설명 |
|---|---|---|---|
| 2026-08-12 | [`calibration-interface-guide`](2026-08-12_calibration-interface-guide/) | 캘리브레이션 팀 | 박스·시각·발 위치·거리 추정의 역할 분담 (사전 협의안) |
| 2026-08-13 | [`results4-training-handoff`](2026-08-13_results4-training-handoff/) | 캘리브레이션·AI 팀 | 당시 최고 모델 results.4와 이어학습 절차 (과거 인계본) |
| 2026-08-20 | [`INTEGRATION_CONTRACT.md`](../05_final-release/2026-08-20_tail004/INTEGRATION_CONTRACT.md) | 로봇 제어·통합 담당 | **팀 최종 규격.** OpenCV C++ 입력, ONNX Runtime 전처리·후처리, 좌표·시각 출력 |

개인 개발에서 만든 C++ 런타임은 이 규격의 입출력(`images` → `boxes`, `scores`)을 그대로 쓰며, [`rc_car_v2/`](../../rc_car_v2/)에 있습니다.
