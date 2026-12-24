# legacy — 예전 차량 코드 (보관용)

지금 쓰는 프로그램은 [`../rc_car_v2/`](../rc_car_v2/)입니다. 이 폴더는 그 전 단계의 코드를 비교와 기록을 위해 보관합니다. **스냅샷 안의 파일은 수정하지 않았습니다.**

| 순서 | 폴더 | 내용 | 출처 |
|---:|---|---|---|
| 1 | [`team_driver_baseline/`](team_driver_baseline/) | 팀 저장소의 초기 드라이버 코드(모터, PWM, GPIO, 방향 센서)와 수동 조종 | `GGulBe/rc-car-project`, 2026-12-06에 가져옴 |
| 2 | [`personal_opt_v2_2026-11-09/`](personal_opt_v2_2026-11-09/) | 팀 최종 데모(`0820_last`)의 복사본을 정리한 버전: 안전 종료, 입력 끊김 정지, GPS 재연결 ([설명](personal_opt_v2_2026-11-09/rc_car_cpp/README_v2.md)) | Pi의 `~/rc_work/opt/` |
| 3 | [`team_deployed_2026-11-25/`](team_deployed_2026-11-25/) | **전시회 때 차에서 돌던 팀 통합 코드.** 사람 탐지, 좌표 변환, 휴대폰 GPS, 지도 표시 | Pi의 `~/26_11_14/rc-car-project/`. `6ab1a8c`에 커밋하지 않은 `main.cpp` 변경이 더해진 상태 |
| – | [`misc/`](misc/) | UART GPS 시험 코드와 2번을 설치하던 스크립트 | Pi의 홈 폴더 |

`rc_car_v2`는 2번의 구조와 3번의 바닥 보정값을 이어받아 새로 작성했습니다.

## 읽을 때 주의할 점

- `team_deployed_2026-11-25/README.md`는 팀이 쓴 원문입니다. 그 안의 `ai-model/` 링크는 이 저장소에서 열리지 않습니다. 같은 내용이 [`../rc-car-person-detection/`](../rc-car-person-detection/)에 있습니다.
- 그 README는 사용한 모델을 TAIL004로 적었지만, 실제 `main.cpp` 148행은 `S1_HN2_U8_E7_320_Q3Q4_INT8.onnx`를 불러옵니다.
- 그 README의 "20~25fps"는 화면이 다시 그려지는 속도입니다(`main.cpp`의 `measuredFps`). AI는 별도 스레드에서 돌고, 같은 모델의 Pi 4 처리 시간은 79 ms(초당 약 13회)입니다.
- `team_driver_baseline/main.cpp`의 카메라 서보 이름(P0 = pan, P1 = tilt)은 2026-12-06에 차에서 확인한 것과 반대입니다. 실제로는 P1이 좌우(pan), P0이 상하(tilt)입니다.

## 넣지 않은 파일

ONNX Runtime 1.29.0(aarch64) 빌드, 모델 파일(`*.onnx`), 실행 파일(`robot_app` 등), 그리고 Pi의 `ai-model/`(421 MB, `rc-car-person-detection/`과 같은 내용)은 뺐습니다. 뺀 모델의 SHA-256은 [`_excluded_binaries.txt`](_excluded_binaries.txt)에 있습니다.
