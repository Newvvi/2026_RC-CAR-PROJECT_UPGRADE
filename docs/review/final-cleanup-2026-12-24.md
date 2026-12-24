# 저장소 최종 정리 기록 (2026-12-24)

프로젝트를 마무리하면서 저장소 전체를 다시 읽고 구조, 중복, 모순을 정리한 기록입니다. 정리 전 상태는 커밋 `df19675`에서 볼 수 있습니다.

## 1. 옮긴 위치

| 예전 | 지금 |
|---|---|
| `SPEC.md` | `rc_car_v2/docs/SPEC_V2.md` |
| `rc_car_v2/ARCHITECTURE_V3.md`, `HARDWARE_SETUP.md` | `rc_car_v2/docs/` |
| `rc_car_cpp/` | `legacy/team_driver_baseline/` |
| `legacy_pi_qt_gps/current_2026-11-25/` | `legacy/team_deployed_2026-11-25/` |
| `legacy_pi_qt_gps/opt_v2_2026-11-09/` | `legacy/personal_opt_v2_2026-11-09/` |
| `legacy_pi_qt_gps/misc/` | `legacy/misc/` |

`rc-car-person-detection/`과 `rc_car_v2/`의 이름은 그대로입니다. `config.json`과 스크립트가 이 경로로 모델을 찾기 때문입니다.

## 2. 지운 파일

내용이 완전히 같은(SHA-256 일치) 사본만 지우고 한 부를 남겼습니다. 빌드 결과물과 편집기 설정도 지웠습니다.

| 지운 사본 | 남긴 원본 (`rc-car-person-detection/` 기준) |
|---|---|
| `03/2026-08-13_int8-model-evolution…/models/` 4개 | 08-07, 08-12, 08-13 각 원본 폴더 |
| `03/2026-08-18_results27…/comparison/models/` 4개 | `03/2026-08-16…/models/`, `03/2026-08-18…/models/` |
| `03/2026-08-18_results27…/source/`의 checkpoint와 학습 기록 4개 | `02/2026-08-18…/results27/stage1_640_seed11/` |
| `03/2026-08-20_r46-tail004-final/models/`의 TAIL004, R46 FP32 | `05_final-release/2026-08-20_tail004/models/` |
| `02/2026-08-14…/scripts/`의 25~29번 스크립트 5개 | `01/2026-08-12…/scripts/` |
| `rc_car_cpp/robot_app`(실행 파일), `.vscode/` | – |

사본 경로를 쓰던 `comparison/models.json`과 `scripts/common.py`는 원본을 가리키도록 고쳤습니다. 모델 Zoo의 `r46_448x336_fp32.onnx`는 Zoo만 떼어 쓸 수 있도록 사본으로 남겼습니다.

## 3. 고친 모순과 옛 내용

| 내용 | 전 | 후 |
|---|---|---|
| S1_HN2 연산량 (ONNX 그래프로 다시 셈) | 0.129 GMAC, 선생님 모델의 1/11.6 | **0.217 GMAC, 1/6.9** |
| "최종 모델" 표기 | 문서마다 TAIL004, S1_HN2, B로 다름 | 시점별 표로 통일 |
| "Pi에서 21~27 FPS" | AI 속도로 읽힘 | 화면 갱신 속도임을 명시. 같은 모델의 추론은 106 ms |
| INT8의 효과 | "CPU 비용이 줄어든다"로 읽힘 | 크기만 줄고 Pi 4 속도는 3~7% 느림 |
| hard-negative 모델 | "최종 배포에 채택하지 않음" | 이후 S1_HN2가 차 기본 모델이 된 사실을 추가 |
| TAIL004 Pi 수치 | "아직 없음" | 155 ms (2026-12-06) |
| Test 사용 여부 | "아직 평가하지 않음" | 2026-12-13 모델 B로 1회 사용. R46·TAIL004는 평가하지 않음 |
| 재학습 가이드의 계획 | "미착수" | 항목별 결과 표 추가 |
| 개선 로드맵 | 계획만 있음 | 한 것·못 한 것 표 추가 |
| v2 최종 보고서 | "배포 전", 빈칸(`__`) | 등록 완료·전환 안 함, "미측정" |
| V3 설계 문서 | 목표값과 실측이 구분되지 않음, 없는 파일을 언급 | 구현 상태를 맨 위에 추가, D5·D6 결정 칸 채움 |
| 선생님 모델 비교의 ONNX Runtime 버전 | 1.27.0 (Python 패키지) | 1.29.0 (`rc_bench`가 쓰는 C++ 버전) |
| `results27` 파일 크기 | 같은 파일이 0.73 MB와 0.76 MB | 0.73 MiB로 통일 |
| R45 Precision | 0.806294 | 0.806272 (원본 CSV) |
| 학교 결과 ZIP | "이전 라운드 결과도 일부 포함" | R32~R37 실험이 들어 있음을 표로 정리 |
| 08-18 학습 기록 | 닫히지 않은 코드 블록 때문에 뒷부분이 깨져 보임 | 서식 복구 (내용 동일) |
| 전시회 자료 | 저장소에 PDF가 있는 것처럼 적힘 | 파일이 없음을 명시 |
| 안내 문서의 접속 주소(내부 IP)와 PC 경로 | 그대로 노출 | 자리표시자로 바꿈. 스크립트 기본 경로는 홈 폴더 기준 |

날짜 폴더의 본문은 당시 기록이라 고치지 않았고, 문서 맨 위에 기록 시점과 이후 결과를 붙였습니다.

## 4. 확인한 것

- 문서의 내부 링크: `legacy/`의 팀 원문을 빼고 모두 열림
- 차량 프로그램: x86 리눅스에서 빌드(Qt 포함), 테스트 20개 통과
- `config.json`의 모델: 파일이 있고 SHA-256이 맞음
- 첫 화면의 수치: 원본 평가 파일(`results/eval/*.jsonl`, `pi4_latency.csv`, `summary.csv`)과 일치

## 5. 남겨 둔 것

- **코드 문제 2건 (RC-07, RC-08):** 실제 기기 확인이 필요해 보류한 상태 그대로입니다. [점검 기록](consistency-findings-2026-12-19.md)과 [`rc_car_v2` 안내](../../rc_car_v2/README.md#알려진-문제)에 있습니다.
- **학교 결과 ZIP 6개 (258 MB):** 저장소 용량의 대부분입니다. R32~R37의 유일한 checkpoint가 들어 있어 지우지 않았습니다.

## 6. 확인 후 반영한 것 (2026-12-25)

- **선생님 모델 비공개:** 수업에서 받은 모델이라 `teacher_320x240_fp32.onnx`, `teacher_fixed_320x240_fp32.onnx`와 `config.json`의 항목 2개를 뺐습니다. 비교 수치는 [`TEACHER_BASELINE.md`](../../rc-car-person-detection/07_post-project/2026-12-06_pi4-model-zoo/TEACHER_BASELINE.md)에 남겼습니다.
- **모델 B:** 집에서 차에 올려 동작을 확인한 사실을 반영했습니다. 수치 기록은 없고, 기본 모델은 S1_HN2 그대로입니다.
- **전시회 자료:** 개인 사진이 많아 파일은 넣지 않고 진행 기록만 남깁니다.
