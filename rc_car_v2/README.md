# rc_car_v2 — RC카 차량 프로그램

카메라, 사람 탐지 AI, 센서, 모터, 화면을 하나로 묶어 Raspberry Pi 4에서 돌리는 C++20 프로그램입니다. 센서가 빠지거나 도중에 끊겨도 나머지는 계속 동작하고, 오류나 연결 끊김에는 모터를 멈추도록 만들었습니다.

> **상태 (2026-12-24 마무리):** V2(수동 조종)는 실제 차에서 바퀴를 띄우고 확인했습니다. V3(비상 제동, 사람 따라가기)는 `--drive simulated`로만 확인했고 **바닥 주행 시험은 하지 않았습니다.** 폴더 이름은 v2지만 V3 기능까지 들어 있습니다.

![rc_qt 화면](../docs/images/rc_qt_ui.png)

*PC에서 가짜 카메라 영상(`--camera synthetic`)으로 실행한 화면입니다. GPS와 방향 센서가 없는 상태(`NO_GPS`, `ABSENT`)에서도 나머지가 동작합니다. 화면의 AI 처리 시간은 PC 값이며, Pi 4에서는 74~84 ms입니다.*

| 문서 | 내용 |
|---|---|
| [`docs/ARCHITECTURE_V3.md`](docs/ARCHITECTURE_V3.md) | V3 구조: 코어 배치, 추적, 센서 융합, 안전 계층, 테스트 기준 |
| [`docs/SPEC_V2.md`](docs/SPEC_V2.md) | V2 설계와 단계별 측정·적용 기록 (영문) |
| [`docs/HARDWARE_SETUP.md`](docs/HARDWARE_SETUP.md) | 바닥 거리 보정, GNSS 모듈 배선, Pi 설정 변경과 되돌리는 방법 |

## 빌드 (Pi에서)

```sh
cmake -S . -B build -G Ninja -DONNXRUNTIME_ROOT=<ONNX Runtime 1.29 폴더>
cmake --build build -j4
ctest --test-dir build --output-on-failure
```

- 필요한 것: CMake 3.20+, C++20 컴파일러, OpenCV 4. Qt 화면은 Qt6(`qt6-base-dev`)이 있을 때만 빌드됩니다.
- `ONNXRUNTIME_ROOT`가 없어도 빌드되고, AI는 `ABSENT (inference runtime not built)`로 표시됩니다.
- 빠른 테스트: `ctest --test-dir build -LE "stress|pi"` (`pi`는 설정에 있는 모델을 모두 불러오는 `test_model_contract`)
- 동시성 점검: `-DRC_SANITIZE=thread` (또는 `address`, `undefined`)로 빌드합니다.

## 실행

```sh
./build/apps/qt/rc_qt --drive simulated          # Qt 화면, 모터는 건드리지 않음 (처음에는 이것부터)
./build/rc_headless --drive simulated            # 화면 없이 터미널에서
./build/rc_headless --camera synthetic --gps-off --model s1_hn2_320
./build/rc_bench --models tail004,s1_hn2_320 --iters 50   # 모델 속도 측정
```

`--drive`를 생략하면 설정값인 `hardware`로 실행되어 **실제 모터가 움직입니다.** 처음에는 바퀴를 띄우고 확인하세요.

| 옵션 | 뜻 |
|---|---|
| `--config PATH` · `--model NAME` · `--camera SPEC` | 설정 파일 · 모델 · 카메라(`libcamera`, `synthetic`, `file:경로`, `none`) |
| `--gps-off` · `--imu-off` · `--drive hardware\|simulated\|off` | 장치 끄기, 모터 모드 |
| `--policy MANUAL\|SAFETY_STOP` | 시작할 때의 주행 모드 |
| `--roi` · `--csv` · `--record` | ROI 확대, CSV 기록, 영상 녹화 (모두 기본 꺼짐) |
| `--no-pin` · `--no-pfc` | 코어 고정 끄기, 인지·제어 루프 끄기 |
| `--fullscreen` · `--screenshot FILE` | Qt 화면 전용 |

## 조종

| 키 | 동작 |
|---|---|
| `W` / `S` | 전진 / 후진 |
| `Space` | **정지** |
| `A` / `D` / `X` | 조향 왼쪽 / 오른쪽 / 가운데 |
| `+` / `-` | 속도 |
| `M` | 다음 모델 |
| `J` `L` `I` `K` `C` | 카메라 좌우 · 상하 · 가운데 (Qt) |
| `1` `2` `3` | 주행 모드 (아래 표) |
| `T` / `U` / `F` | 가장 가까운 사람 잠금 / 해제 / 따라가기(누르는 동안) |
| `R` `G` `V` `N` | ROI · CSV · 녹화 · 레이더 보기(Qt) |
| `Q` | 종료 |

**주의: Qt 화면은 `W`를 한 번 누르면 손을 떼도 계속 달립니다**(`ui.drive_mode: "latch"`). `Space`로 멈추고, 15초 동안 입력이 없으면 스스로 멈춥니다. 누르는 동안만 달리게 하려면 `"hold"`로 바꾸세요. 터미널(`rc_headless`)은 누르는 동안만 달립니다.

| 주행 모드 | 동작 |
|---|---|
| `MANUAL` (기본) | 수동 조종. 추적과 거리는 화면에 표시만 하고 모터에는 관여하지 않음 |
| `SAFETY_STOP` | 수동 조종 + 비상 제동. 정지 거리 안에 사람이 있으면 전진을 막음(후진은 가능). 1초 동안 비고 전진 키를 뗐다 다시 누르면 풀림 |
| `PERSON_FOLLOW` | 잠근 사람을 1.5 m 간격으로 따라감. 0.8 m에서 정지, 최대 출력 35%. **`F`를 누르는 동안만 움직이고** 수동 입력이 들어오면 `MANUAL`로 바뀜 |

`PERSON_FOLLOW`는 차량 보정값(`control.steer.wheelbase_m`, `fusion.speed_model.mps_per_pct`)이 0이면 시작하지 않습니다. 지금 설정은 0(보정 안 됨)입니다. 켜기 전에 `imu.forward_axis`와 `imu.yaw_rate_sign`도 스탠드에서 확인해야 합니다.

## 장치 상태

| 상태 | 뜻 |
|---|---|
| `OK` | 정상 |
| `ABSENT` (GPS는 `NO_GPS`) | 장치가 없음. 뒤에서 계속 다시 찾음 |
| `FAULT` | 찾았지만 오류가 나거나 끊김. 간격을 늘려 가며 다시 연결 |
| `DISABLED` | 설정에서 끔 |

GPS는 실행 중에 꽂아도 인식합니다(`/dev/ttyACM*`, `/dev/ttyUSB*`, `/dev/serial0`, 속도 9600/38400/115200 자동 감지).

## 모델 바꾸기

`config/config.json`의 `ai.active_model`만 바꾸면 되고, 다시 빌드할 필요가 없습니다.

| 이름 | 모델 | Pi 4 | 기준 점수 |
|---|---|---:|---:|
| `s1_hn2_320` (기본) | S1_HN2 320×240 | 75 ms | 0.30 |
| `rc_v2_B_320` | detector v2 모델 B 320×240 | 58.6 ms | 0.25 |
| `s1_320` | S1 320×240 | 74 ms | 0.25 |
| `r46_fp32_reference` | R46 448×336 | 145 ms | 0.20 |
| `tail004` | TAIL004 448×336 INT8 | 155 ms | 0.20 |
| `r33_576` | R33 576×432 (카메라 640×480 필요) | 248 ms | 0.20 |
| `teacher_class`, `teacher_class_fixed` | 선생님 모델 (비교 전용) | 136~139 ms | 0.31 |

모델 파일은 [모델 Zoo](../rc-car-person-detection/07_post-project/2026-12-06_pi4-model-zoo/)와 [팀 릴리스](../rc-car-person-detection/05_final-release/2026-08-20_tail004/) 폴더에서 불러옵니다. 새 모델은 `ai.models`에 항목을 추가하고, 추가 `.onnx` 파일은 `models/`(git 제외)에 둡니다.

## 코드 구조

| 폴더 | 내용 |
|---|---|
| `src/core` · `src/hal` | 상태·JSON·로그 · I2C, GPIO, Robot HAT, BNO055 |
| `src/gps` · `src/devices` | NMEA와 GPS 자동 연결 · 카메라, 방향 센서, 모터와 정지 안전 장치 |
| `src/ai` | 전처리, ONNX Runtime, 후처리, 모델 교체, 바닥 좌표 변환 |
| `src/rt` | 코어 고정, lock-free 큐, 프레임 풀 |
| `src/perception` · `src/fusion` | 사람 추적과 거리 필터 · 차 속도 추정 |
| `src/control` | 주행 모드, 비상 제동, 따라가기 제어 |
| `src/telemetry` · `src/app` | 측정·CSV·녹화 · 설정과 전체 조립 |
| `apps/qt` · `apps/headless` · `tools` · `tests` | 화면 · 터미널 · 벤치와 카메라 마운트 시험 · 테스트 20개 |

스레드는 역할별로 코어를 나눴습니다. 카메라·화면·제어(`rc-pfc`, 초당 50회)는 CPU0, AI는 CPU1, ONNX Runtime 작업 스레드는 CPU2~3입니다. 기록은 `~/rc_logs`에 남습니다.

## 알려진 문제

코드를 바꿔야 하지만 실제 기기에서 확인할 수 없어 남겨 둔 두 건입니다. 지금 `config.json`을 그대로 쓰면 영향이 없습니다. 자세한 내용은 [점검 기록](../docs/review/consistency-findings-2026-12-19.md)의 RC-07, RC-08에 있습니다.

- 설정의 `drive.mount`가 없거나 잘못되면, 코드의 옛 기본값 때문에 카메라 좌우·상하 서보가 서로 바뀌어 움직입니다.
- 설정에 `fusion.lia_axis`나 `fusion.imu_rate_hz`를 넣으면 `imu.*` 값을 경고 없이 덮어씁니다.
