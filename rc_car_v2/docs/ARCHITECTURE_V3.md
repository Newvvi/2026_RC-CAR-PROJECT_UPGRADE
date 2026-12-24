# rc_car_v2 → V3 런타임 아키텍처 (청사진)

- 상태: **승인됨 (2026-12-11)**. §14 D1–D4는 권고안 그대로 확정했다. Step 2 구현은 브랜치 `rc-v3/step2-core`에서 진행했고, 2026-12-13 `13d4b62`로 main에 병합했다. 이후 작업은 main 기준이다(브랜치는 2026-12-20 삭제).
- **구현 상태 (2026-12-24 정리)**
  - Step 2(코드): 완료. 단위·스트레스 테스트를 포함한 CTest 20개가 통과한다. ROI 확대, CSV, 녹화는 기본 꺼짐이다.
  - Step 3(§12 실측·바닥 시험): 하지 않았다. 그래서 `V3_BENCH_REPORT.md`는 없고, §0과 §3의 [목표] 값은 **실측으로 확인하지 않은 설계 목표**다.
  - 시스템 변경(§4.3): S1–S3를 2026-12-13 차량 Pi에 적용했다. §0-1과 F8(UART 콘솔), F9(w1-gpio)는 이것으로 해결했다. 결과는 [`HARDWARE_SETUP.md`](HARDWARE_SETUP.md) 3장에 있다.
  - v2 모델 B는 2026-12-13에 `rc_v2_B_320`으로 등록했다(비활성). 기본 모델은 `s1_hn2_320`이다.
  - `tools/pi_probe/`(부록 C)는 저장소에 넣지 않았다.
- 작성일: 2026-12-11
- 기준 커밋: `8cbfc13` (main). Pi 개발본 `~/rc_car_v2_dev/rc_car_v2` 65개 파일 md5가 일치함을 확인했다.
- 대상 HW: Raspberry Pi 4B Rev 1.5 (Cortex-A72 ×4 @1.8 GHz, 3.7 GiB), ov5647, BNO055, SunFounder Robot HAT (0x14), USB/UART GPS
- 입력 문서:
  - `rc_car_v2/docs/SPEC_V2.md` (당시 루트 `SPEC.md`)
  - `rc-car-person-detection/07_post-project/2026-12-08_detector-v2-research/` 의 `RESEARCH_SPEC.md`, `LATENCY_MAP.md`, `PHASE1_REPORT.md`, `FINAL_REPORT.md`, `PI_DEPLOY_GUIDE.md`, `src/rc_detector_v2/*`, `configs/*`
  - `07_post-project/2026-12-06_pi4-model-zoo/manifest.json`

표기:
- 수치 근거는 셋으로 구분한다. **[측정]** 2026-12-11 Pi 실측, **[계산]** 문서·모델에서 계산한 값, **[목표]** 설계 목표.
- 파일 표시는 NEW(신규), CHG(변경), ADD(기존 API는 그대로 두고 추가만)로 쓴다.

---

## 0. 요약

| 항목 | V2 현재 [측정] | V3 목표 | 핵심 수단 |
|---|---|---|---|
| 카메라 변환 CPU | 25.3% (NV12→`videoconvert`→BGR) | **≤ 6%** (BGR direct 4.8% [측정]) | ISP가 BGR888을 직접 출력, `videoconvert` 제거 |
| 프레임당 힙 할당 | 매 프레임 `cv::Mat`+`make_shared`, ORT 출력 `assign`, 전처리 중간 Mat 4개, projector `vector` | **0회** (정상 상태) | FramePool, 고정 버퍼, IoBinding |
| 스레드 배치 | 고정 없음, 4코어 사이를 이동 | Core0 = I/O·UI·제어, Core1 = AI, Core2–3 = ORT worker | `sched_setaffinity` 상속과 ORT affinity |
| 추론 (앱 내) | s1_hn2_320 79–84 ms, 12.2–12.6 Hz (bench p50 74.1 ms) | v2 d_n@320 **≤ 60 ms, ≥ 16 Hz** (bench p50 58.6 ms [측정]) | 간섭 제거, 단일 패스 전처리, v2 모델 |
| Pre | bench 기준 pre+post 약 2.0–2.7 ms | **Pre ≤ 2 ms (p95)** | resize 1회 + 융합 패스 1회 (bit-exact) |
| 화면 깜빡임·거리 지터 | 원시 박스를 그대로 표시, 박스 하단에서 바로 거리 계산 | 30 Hz 보간, 가림 0.7 s 유지, foot 지터 −50% 이상 | ByteTrack-lite + 지면 EKF |
| 자율 기능 | 없음 (수동 조종만) | MANUAL / SAFETY_STOP(AEB) / PERSON_FOLLOW | PFC 루프 + 기존 안전 계층 위에 얹음 |
| IMU | **heading만** 사용 (Euler, CALIB) | heading + 자이로 + 선가속도, 속도 추정 | BNO055 burst read, EgoEstimator |
| 계측 | AI EMA (pre/infer/post), fps | 단계별 ms·코어 CPU·온도·throttle을 HUD에, CSV·HW H.264 녹화 | Profiler / SysMonitor / Telemetry |
| 모델 교체 | AI 스레드 안에서 reset 후 load (수 초 중단) | 백그라운드 로드 + 경계 swap (중단 2×추론 이하) | ModelManager, 전역 thread pool |

조사 중 새로 드러난 사실. 상세는 §2.4, 결정은 §14에 정리했다.
1. **UART GPS 포트에 로그인 콘솔이 붙어 있다.** `serial-getty@ttyS0.service`가 active이고 cmdline은 `console=ttyS0,115200`이다. UART GPS를 연결하면 agetty와 GpsService가 같은 tty를 나눠 읽게 되어 NMEA가 깨질 수 있다. 보존 대상인 GPS 기능에 직접 걸리는 위험이다.
2. **캘리브레이션이 물리적으로 맞지 않을 수 있다.** 4점 H는 자기 점을 정확히 재현한다. 그러나 핀홀 분해(주점 (224, 150–190))로는 카메라 높이 ≈ 0.87–0.95 m, f ≈ 198–216 px(HFOV ≈ 92–97°)가 나온다. RC카 카메라 높이(대략 0.1–0.2 m)와 맞지 않는다. 보존 원칙에 따라 **수정하지 않는다.** 대신 AEB와 추종 기능을 실제 바닥에서 쓰기 전에 줄자 검증을 Step 3 관문으로 둔다(§2.5, R4).
3. 현재 앱의 추론 시간은 bench보다 7–10 ms 느리다. `videoconvert`(코어 하나의 25%), GUI, w1 커널 스레드(8.3%)가 ORT worker와 같은 코어를 나눠 쓰기 때문이다. 코어 고정만으로 bench 수준까지 회복할 수 있다고 본다.

---

## 1. 보존 계약 (깨면 안 되는 것)

V3의 모든 변경은 아래 불변식을 그대로 감싸거나 기존 API 옆에 추가하는 방식으로만 한다. **기존 7개 CTest는 코드를 고치지 않고 그대로 통과해야 한다.**

| # | 불변식 | 현재 위치 | V3에서 보존하는 방법 | 지키는 테스트 |
|---|---|---|---|---|
| I1 | 검출 I/O 계약 `images → boxes[1,N,4] xyxy(input px), scores[1,N]` | `ModelSpec`, `PersonDetector` decoder registry `boxes_scores_xyxy` | decoder와 출력 이름은 그대로 둔다. IoBinding으로 같은 텐서를 고정 버퍼에 받는다 | test_letterbox(유지), **test_model_contract**(신규) |
| I2 | letterbox bit-exact (preprocess.py와 동치): `s=min(W/w,H/h)`, `round`, `pad=(W−new)//2`, INTER_LINEAR, 114, BGR→RGB, /255, NCHW | `Preprocess.cpp` | 기존 함수를 **참조 구현으로 보존**한다. 융합 경로는 참조 경로와 `memcmp==0`이어야 한다 | test_letterbox, **test_preprocess_fused** |
| I3 | 448×336 지면 투영 캘리브레이션 (base 스케일링, 마운트가 중앙일 때만 거리 표시) | `GroundProjector`, `MainWindow`(`!mount.armed \|\| mount.atCenter()`) | H 계산식과 base 스케일링은 그대로 둔다. 할당 없는 경로와 Jacobian은 **추가**만 하고, 기존 `toMeters`와 동치임을 테스트한다. 마운트 중앙 규칙은 AEB와 추종에도 적용한다 | test_letterbox(projector), **test_unletterbox_dynamic** |
| I4 | GPS 핫플러그 자동 감지(USB 우선, UART 다음), `NO_GPS`일 때도 주행 지속 | `GpsService`, `Nmea` | **변경 없음.** 소비자(EgoEstimator, MiniMap)는 NO_GPS를 정상 상태로 취급한다 | test_gps_hotplug, test_nmea |
| I5 | BNO055 heading (declination −8, yaw offset, `headingTrusted()`는 calMag ≥ 3) | `ImuService`, `Bno055` | heading 계산식은 그대로 둔다. 자이로와 선가속도 읽기는 **추가**만 한다 | test_no_hardware + **test_ego_estimator** |
| I6 | Robot HAT 비상정지: stop 실패 시 3회 재시도(5 ms 간격) 후 board drop | `DriveService::ManagedOutput` | **변경 없음.** 자율 명령도 모두 `VehicleController → ManagedOutput` 경로만 쓴다 | test_vehicle, test_no_hardware |
| I7 | 데드맨 워치독: lease 600 ms, heartbeat 700 ms, inhibit map, 출력 에러 시 target 0 | `VehicleController`, `MainWindow` control timer(50 ms) | 기존 API와 동작은 그대로 둔다. `driveAt`, 이름 붙은 heartbeat, 전진 전용 inhibit, owner는 **추가**만 한다 | test_vehicle(유지), **test_vehicle_autonomy** |
| I8 | Qt6 Widgets 단일 통합 UI (VNC 최적화, 15 Hz repaint) | `apps/qt` | 단일 창을 유지한다. HUD는 상태바와 오버레이로 넣는다. 기본 repaint는 15 Hz를 유지한다 | `--screenshot` 스모크 |
| I9 | 장치 모델 Disabled/Absent/Ok/Fault, 하드웨어가 없어도 동작 | `HealthCell`, `test_no_hardware` | 신규 서비스도 같은 패턴을 따른다. 하드웨어가 없으면 Absent를 표시하고 계속 동작한다 | test_no_hardware |
| I10 | 시작·종료 순서 (종료 시 emergencyStop이 맨 먼저) | `AppCore::start/stop` | 신규 구성요소를 기존 순서 사이에 끼워 넣는다(§5.6). emergencyStop이 최우선인 것은 유지한다 | test_no_hardware |
| I11 | 모델 롤백 (s1_hn2_320 유지) | `config.json` models | 레지스트리를 확장하되 기존 항목은 그대로 둔다 | test_json |

V3 기본값은 **현행 동작과 같다**. 정책 MANUAL, ROI off, 녹화와 CSV off, 카메라 448×336 그대로다. 달라지는 것은 성능 관련 사항(코어 고정, BGR direct, 할당 제거)뿐이다.

---

## 2. 기준선 (Pi 실측, 2026-12-11)

### 2.1 플랫폼 사실 [측정]
- 커널 6.18.34+rpt-rpi-v8, `PREEMPT`, HZ=250, `NO_HZ_IDLE`.
  - `CPU_ISOLATION=y`, `CPUSETS=y`, `SCHED_AUTOGROUP=y`(활성), `ARM64_VA_BITS=39`
  - `NO_HZ_FULL`, `RCU_NOCB_CPU`, `RT_GROUP_SCHED`는 **없음**. 따라서 `nohz_full=`와 `rcu_nocbs=`는 쓸 수 없고, SCHED_FIFO에 cgroup rt budget을 따로 줄 필요도 없다.
- 장치 IRQ(eth0, VCHIQ, uart, mmc, i2c, unicam)는 **전부 CPU0**에 있다.
- 사용자 한도: `ulimit -r 0`, `-e 0`, `-l 8192`. 즉 RT 우선순위와 음수 nice는 쓸 수 없다. 우선순위는 **낮추는 방향으로만** 조정할 수 있다.
- governor ondemand (부하 시 1.8 GHz), `sched_rt_runtime_us=950000`.
- 라이브러리: libcamera 0.7.1, GStreamer libcamerasrc, OpenCV 4.10.0, Qt 6.8.2, g++ 14.2, CMake 3.31.6, Ninja 1.12.1, ORT 1.29.0.
  - GStreamer와 libcamera **dev 헤더는 없다**. 그래서 Tier B 캡처는 선택 사항이다(§6.1).
- ORT 1.29 C API에 전역 thread pool이 있다: `CreateEnvWithGlobalThreadPools`, `SetGlobalIntraOpThreadAffinity`, `SetGlobalSpinControl`, `SetGlobalDenormalAsZero`, `DisablePerSessionThreads`, `SetGlobalCustomCreateThreadFn`.
  - session 키 `session.intra_op_thread_affinities`도 있다. 형식은 "1부터 세는 논리 CPU 번호를 `;`로 스레드별 구분, 개수는 intra−1개"다.
- 하드웨어 H.264 인코더 `v4l2h264enc`가 있다. 입력은 I420/NV12/RGB 계열이다.
- 온도는 `/sys/class/thermal/thermal_zone0/temp`, 저전압 경보는 `/sys/class/hwmon/hwmon1/in0_lcrit_alarm`(rpi_volt)에서 읽는다.
  - `vcgencmd get_throttled`는 video 그룹 권한으로 실행된다(`/dev/vchiq` 0660 root:video). `get_throttled` sysfs 노드는 없다.
- ov5647 센서 모드:

  | 모드 | 프레임률 | 크롭 |
  |---|---|---|
  | 640×480 | 62.5 fps | (16,0)/2560×1920 |
  | 1296×972 | 46.3 fps | full |
  | 1920×1080 | — | crop |
  | 2592×1944 | 15.6 fps | — |

  - libcamera 모드 선택 로그로 확인한 결과, **448×336과 640×480 출력은 둘 다 640×480 센서 모드**를 쓰므로 FOV가 같다. 따라서 캘리브레이션은 640/448 스케일만으로 그대로 맞는다.
  - **960×720은 1296×972 모드로 바뀌므로** 캘리브레이션을 다시 해야 한다.

### 2.2 카메라 파이프라인 CPU (`gst-launch`, 6 s, 코어 하나 기준 %) [측정]

| 파이프라인 | fps | CPU |
|---|---|---|
| A: 현행 NV12 448×336 + `videoconvert`→BGR | 30.24 | **25.3%** |
| B: `format=BGR` direct 448×336 | 30.05 | **4.8%** |
| C: BGR direct 640×480 | 30.00 | 4.2% |
| D: NV12 640×480 (변환 없음) | 30.04 | 3.0% |
| E: BGR direct 960×720 | 30.01 | 5.2% |

### 2.3 현행 앱 프로파일 [측정]

`rc_headless --drive simulated --gps-off`, s1_hn2_320, 15 s 창, 8 s 워밍업.

| 항목 | 값 |
|---|---|
| AI total / fps | 79–84 ms / 12.2–12.6 Hz |
| 코어별 사용률 | 59–98% (고정 없음, 이동함), 합계 ≈ 290% |
| AI 호출 스레드 | ≈ 103% (ORT의 worker 0 역할 + pre/post) |
| ORT worker 2개 | 75%, 68% |
| GStreamer `task0` (videoconvert) | **24.6%** |
| CameraManager / IPAProxyRPi / capture read | 6.3% / 2.7% / 2.5% |
| rc_qt (`-platform offscreen`) GUI main | 19.6% 추가 |
| 온도 | 40 → 58 °C, throttled 0x0 |
| 기타 | 커널 스레드 `w1_bus_master1` 8.3% (`dtoverlay=w1-gpio`) |

`rc_bench` (3 threads, 40 iters, warmup 포함) [측정]:

| 모델 | 출력 N | infer mean | total p50 | p95 | fps |
|---|---|---|---|---|---|
| s1_hn2_320 (v1, 운영 중) | 6380 | 72.18 | 74.13 | 75.45 | 13.49 |
| d_n_320x240 (latency probe) | 1580 | 56.25 | 58.58 | 60.19 | 17.07 |
| d_n_dw_384x288 (latency probe) | 2268 | 57.17 | 59.83 | 60.80 | 16.71 |

측정 중 온도 54.5 °C, 0x0. probe는 학습되지 않은 latency 측정용이며 `~/rc_work/v2_latency_map/probes/` 에 있다. **학습된 v2 ONNX(p2a/p2b/KD)는 아직 Pi에 배포되지 않았다**(§14 D5).

### 2.4 병목과 결함 목록

| ID | 내용 | 영향 | V3 대응 |
|---|---|---|---|
| F1 | NV12→BGR `videoconvert` | 코어 하나의 25%, ORT와 같은 코어를 놓고 경쟁 | BGR direct (§6.1) |
| F2 | 매 프레임 할당: `CameraService`의 새 `cv::Mat`과 `make_shared`, 전처리 중간 Mat 4개(letterbox, rgb, float, split), `OrtEngine` 출력 `assign`, `GroundProjector`의 `vector` | 지연 편차, 캐시 오염 | FramePool, LetterboxPlan, IoBinding, 고정 버퍼 |
| F3 | 코어 고정 없음. IRQ는 전부 CPU0 | ORT worker 선점, 추론이 bench보다 +7–10 ms | 코어 맵 (§4) |
| F4 | 모델 교체가 AI 스레드 안에서 reset 후 load | 수 초 동안 검출 없음 | ModelManager (§6.4) |
| F5 | IMU는 heading만 | 속도와 yaw rate가 없어 TTC와 자차 보상 불가 | Bno055 확장, EgoEstimator |
| F6 | 박스마다 즉시 거리 계산, 추적 없음, 수평선 검사 없음 | 깜빡임, 거리 지터, 수평선 위 점의 거리 발산 | Tracker, GroundEkf, 유효성 플래그 |
| F7 | 단계별 계측 없음, throttle·온도 미표시 | 현장 튜닝 불가 | Profiler, SysMonitor, HUD |
| F8 | **`serial-getty@ttyS0` active**, `console=ttyS0,115200` | UART GPS 데이터를 agetty와 나눠 읽음, 에코 | 콘솔 해제 (승인 필요, §4.3) |
| F9 | `w1-gpio` 커널 스레드가 코어 하나의 8.3% 사용, 떠다님 | 비트뱅잉으로 ORT worker를 주기적으로 선점 | 1-Wire를 안 쓰면 overlay 해제 (승인 필요) |
| F10 | autogroup 활성 | 데스크톱(VNC) 그룹이 ORT 코어에서 시간 절반을 가져갈 수 있음 | 데스크톱 프로세스 core0 고정(같은 사용자라 sudo 불필요, 선택) |

### 2.5 캘리브레이션 기하 분석 [계산]

`config.json` 의 4점(base 448×336)으로 계산한 H를 정리하면 다음 닫힌 식과 정확히 같다.

```
t = v − 77                         (수평선 v_h = 77 px @448×336, 640×480에서는 110 px)
x_fwd  = 227.5 / t − 0.25   [m]
y_right = (u − 224) / t     [m]    (주점 열 = 224, roll/yaw 0)
```

| 거리 | foot 행 v (448×336) | 1 px당 거리 오차 |
|---|---|---|
| 0.63 m | 335 (화면 맨 아래) | — |
| 1 m | 259 | 0.7 cm |
| 2 m | 178 | 2.2 cm |
| 3 m | 147 | 4.6 cm |
| 5 m | 120 | 11.8 cm |
| 8 m | 105 | 28.9 cm |

- 3 m 지점의 횡방향 해상도는 1.43 cm/px다.
- **0.63 m보다 가까우면 발이 화면 아래로 잘린다.** V3는 이 경우 `TRUNCATED`로 표시하고 AEB를 즉시 동작시킨다.
- 위 닫힌 식은 테스트 오라클로 쓴다. 런타임은 기존처럼 일반 H(`getPerspectiveTransform`)를 그대로 쓴다.
- **물리 정합성 경고:** 주점을 (224, 150–190)으로 두고 분해하면 f ≈ 198–216 px(HFOV 92–97°), 카메라 높이 ≈ 0.87–0.95 m, 하향 각도 ≈ 19–30°(주점이 중앙이면 24°)가 나온다.
  - 4점 간격(1 m→3 m가 112행 차이, 폭 1 m가 182 px→70 px)은 높이 0.15 m 카메라로는 동시에 만족할 수 없다.
  - 가능성: 측정점이 바닥 평면이 아니었거나, 거리값이 근사였거나, 당시 카메라가 높이 달려 있었다.
  - 이 문서는 **H를 바꾸지 않는다**. 실제 바닥 줄자 검증(1, 2, 3, 5 m)을 AEB와 PERSON_FOLLOW를 바닥에서 켜기 전의 관문으로 둔다(§12, §14 D6).
  - 자이로 영상 보상에 쓰는 f_x는 H에서 바로 끌어내지 않고(기본값 227.5 px @448) Step 3에서 자기 보정한다(§6.2).

---

## 3. 목표 예산과 KPI

| 단계 | 정의 | 예산 [목표] |
|---|---|---|
| Cap | 센서 PTS부터 FramePool commit까지 (ISP 지연 포함, 추정치) | 관측만 함 (≈ 30–40 ms 예상) |
| Age | commit부터 AI가 프레임을 가져갈 때까지 | 평균 ≤ 17 ms (최신 프레임 정책) |
| **Pre** | ROI 선택 + resize + 융합 정규화 | **p95 ≤ 2.0 ms** (320×240 ≈ 0.6–0.9 ms, 384×288 ≈ 1.1 ms 예상) |
| Infer | ORT Run (IoBinding) | v2 후보: bench p50 + 2 ms 이내 (≈ 58–62 ms) |
| Post | decode(이중 임계값) + NMS + unletterbox | ≤ 0.5 ms |
| Track | 예측, 연관, 갱신 (트랙 32개 이하) | ≤ 0.3 ms |
| Ctrl | Ego, 지면 EKF, 정책, AEB, 명령 | ≤ 0.3 ms |
| E2E_app | commit부터 명령 적용까지 | **p50 ≤ 80 ms, p95 ≤ 100 ms** (V2 추정 ≈ 95–100 ms) |
| AI rate | — | d_n@320에서 ≥ 16 Hz |
| 카메라 | — | 30 fps 유지, 드롭 < 0.5% |

자원 목표:
- Core0 rc 프로세스 합계 ≤ 55% (데스크톱 제외)
- GUI ≤ 20% (15 Hz)
- 10분 연속 주행에서 < 75 °C, throttled 비트 0
- 정상 상태 프레임당 힙 할당 0 (`mallinfo2` 델타)

안전 목표:
- AEB가 판단한 뒤 다음 PFC tick(≤ 33 ms) 안에 `VehicleController` target이 0이 된다. HAT 쓰기는 기존 경로를 쓴다.
- watchdog 수치(lease 600, heartbeat 700 ms)는 바꾸지 않는다.

---

## 4. 코어와 스레드 배치

### 4.1 코어 맵

```
CPU0  ─ IRQ 전부(기존) · libcamera/GStreamer · rc-cap · rc-gui(Qt) · rc-pfc · rc-veh-wd · rc-drive
        rc-imu · rc-gps · rc-policy · rc-tlm · rc-rec · rc-load            ← "I/O · UI · 제어 코어"
CPU1  ─ rc-ai  (orchestrator: ROI → Pre → ORT Run에서 worker 0으로 참여 → Post → DetBatch)
CPU2  ─ ort-w2 (ORT intra-op worker)
CPU3  ─ ort-w3 (ORT intra-op worker)          intra_op_num_threads = 3 (호출 스레드 + 2), spin off
```

| 스레드 | 이름 | 코어 | 스케줄 (기본 / rtprio 승인 시) | 주기 | 역할 | 예산 |
|---|---|---|---|---|---|---|
| Qt main | `rc-gui` | 0 | OTHER | 15 Hz paint, 20 Hz control timer | UI, 입력, `heartbeat("ui")`, 데드맨 | ≤ 20% |
| libcamera/GStreamer 내부 | (lib) | 0 (상속) | OTHER | 30 Hz | ISP 제어, 버퍼 | ≈ 9% [측정 합] |
| 캡처 | `rc-cap` | 0 | OTHER / FIFO 40 | 30 Hz | appsink → FramePool slot (memcpy 1회) | ≈ 2–3% |
| AI | `rc-ai` | 1 | OTHER (코어 단독) | ≈ 16–17 Hz | 추론 파이프라인 | core1의 100% |
| ORT worker | `ort-w2`, `ort-w3` | 2, 3 | OTHER | op마다 | 병렬 커널 | 각 ≈ 75–85% |
| PFC | `rc-pfc` | 0 | OTHER / FIFO 50 | 프레임 이벤트(30 Hz), 검출 이벤트, 50 ms fallback | 추적, 융합, 정책, AEB, 명령 | ≤ 3% |
| 차량 워치독 (기존) | `rc-veh-wd` | 0 | OTHER / FIFO 60 | 20 ms | lease, heartbeat | < 1% |
| 드라이브 감시 (기존) | `rc-drive` | 0 | OTHER / FIFO 55 | 200 ms + 1 Hz keepalive | HAT 재연결, 3회 재시도 stop | < 1% |
| IMU | `rc-imu` | 0 | OTHER / FIFO 45 | 50 Hz (100 Hz 옵션) | EUL+GYR(+LIA) burst | ≈ 1–2% |
| GPS (기존) | `rc-gps` | 0 | OTHER | 이벤트 | NMEA, 핫플러그 | < 1% |
| 정책 감시 (기존) | `rc-policy` | 0 | OTHER | 200 ms | camera Fault → inhibit (유지) | < 1% |
| 텔레메트리 | `rc-tlm` | 0 | BATCH, nice 10 | 10 Hz CSV, 1 Hz sysmon | CSV, 시스템 모니터 | < 1% |
| 녹화 | `rc-rec` | 0 + HW 인코더 | BATCH, nice 10 | 30 Hz (켜졌을 때만) | appsrc → `v4l2h264enc` | 측정 예정 |
| 모델 로더 | `rc-load` | 0 | SCHED_IDLE | 요청 시 | ONNX 파싱, 최적화 | 순간 부하 |

### 4.2 적용 방법
1. `main()`의 첫 줄(Qt, libcamera, OpenCV, 어떤 스레드도 만들기 전)에서 `sched_setaffinity(0, {0})`를 호출한다. 이후 생성되는 모든 스레드(라이브러리 내부 스레드 포함)는 CPU0을 상속한다.
   - `cv::setNumThreads(1)`로 OpenCV 내부 병렬화도 막는다. 전처리는 단일 스레드로 충분하고 결정적이다.
2. `rc-ai`는 시작할 때 자신을 `{1}`에 고정한 다음 `Ort::Env`를 만든다.
   - **전역 thread pool**: `SetGlobalIntraOpNumThreads(3)`, `SetGlobalIntraOpThreadAffinity("3;4")`, `SetGlobalSpinControl(0)`, `SetGlobalDenormalAsZero()`
   - 세션마다 `DisablePerSessionThreads()`
   - "3;4"는 ORT 문서 기준 1부터 센 번호, 즉 CPU2와 CPU3이다. 호출 스레드는 ORT가 고정하지 않으므로 앞에서 직접 고정한다.
   - 전역 pool을 쓰므로 hot-swap 중 두 세션이 같은 worker 2개를 공유한다. 스레드가 늘지 않는다.
3. 검증: 시작 시 `/proc/self/task/*/{stat,status}`의 `Cpus_allowed_list`와 마지막 실행 CPU를 읽어 **코어 맵 표를 로그와 HUD에 출력**한다.
   - affinity 문자열 해석이 다르면 ORT env 생성 전후의 tid 차이로 worker를 찾아 `pthread_setaffinity_np`로 다시 고정한다.
4. 스레드 이름은 `pthread_setname_np`로 붙인다(15자 이하). 텔레메트리의 스레드별 CPU 측정에도 쓴다.
5. RT 우선순위는 `RLIMIT_RTPRIO`가 허용될 때만 적용하고, 실패하면 OTHER로 동작하며 로그만 남긴다. **안전 기능은 RT에 의존하지 않는다**(모든 타이머가 SCHED_OTHER에서도 성립한다).
   - 지금처럼 rtprio 0일 때는 배경 스레드를 BATCH나 IDLE로 낮춰서 상대적 우선순위를 만든다.
6. 우선순위 역전 대비: `VehicleController` 뮤텍스를 `PTHREAD_PRIO_INHERIT` 래퍼(`PiMutex`)로 바꾼다. 동작 의미는 같다.

### 4.3 시스템 수준 옵션 (모두 선택이며, 적용 전 개별 승인 필요)

| ID | 변경 | 권한 / 되돌리기 | 효과 | 권고 |
|---|---|---|---|---|
| S0 | 데스크톱 프로세스(wayvnc, labwc, Xwayland)를 `taskset -a -cp 0`으로 고정 | **sudo 불필요**(같은 사용자), 재시작하면 원복 | ORT 코어 간섭 제거. 대신 core0 부하 증가 | Step 3에서 A/B 측정 |
| S1 | `/etc/security/limits.d/90-rc.conf`: `h2au1 - rtprio 60` | sudo, 파일 삭제로 원복, 재로그인 필요 | 워치독, PFC, IMU, 캡처 지터 감소 | 권장 |
| S2 | cmdline `console=ttyS0,115200` 제거 (`serial-getty@ttyS0` 중지) | sudo + 재부팅, 원복 가능 | **UART GPS 데이터 무결성 확보** | **강력 권장** (UART GPS를 쓸 경우) |
| S3 | `dtoverlay=w1-gpio` 해제 | sudo + 재부팅 | 떠도는 커널 부하 8.3% 제거 | 1-Wire 장치를 안 쓰면 권장 |
| S4 | `isolcpus=1-3 irqaffinity=0` | sudo + 재부팅 | 스케줄러 수준 격리 | S0–S1로 부족할 때만 |
| S5 | governor `performance` | sudo, 런타임에 원복 | 클럭 상승 지연 제거 | 효과가 작음, 선택 |
| S6 | `libcamera-dev`, `libgstreamer*-dev` 설치 | sudo apt | Tier B 캡처(zero-copy, 센서 타임스탬프) | 나중에 |

---

## 5. 소프트웨어 구조

### 5.1 레이어

```
apps/    rc_qt · rc_headless · rc_bench · rc_mount_test
  └ app/        AppCore(조립 루트) · AppConfig · PfcLoop(NEW)
     ├ rt/          (NEW) CpuAffinity · SpscRing · Seqlock · FramePool · PiMutex · StageClock
     ├ devices/     CameraService(CHG) · FrameHub(호환 facade) · ImuService(CHG) · Vehicle(ADD) · DriveService(유지)
     ├ ai/          Preprocess(ADD) · OrtEngine(CHG) · PersonDetector(CHG) · AiService(CHG)
     │              ModelCard · ModelManager · RoiPlanner (NEW) · GroundProjector(ADD)
     ├ perception/  (NEW) KalmanBox · Hungarian · Tracker · CameraMotion · GroundEkf
     ├ fusion/      (NEW) EgoEstimator · WorldState
     ├ control/     (NEW) PolicyEngine · AebSupervisor · GapController · PurePursuit · CommandShaper
     ├ telemetry/   (NEW) Profiler · SysMonitor · TelemetryWriter · VideoRecorder
     └ core/ hal/ gps/   (유지. hal/Bno055만 ADD)
```

의존 방향은 아래로만 흐른다. `perception`, `fusion`, `control`은 **OpenCV `cv::Matx`(고정 크기, 스택 할당) 외에는 하드웨어나 라이브러리에 의존하지 않는다.** 그래서 단위 테스트를 하드웨어 없이 돌릴 수 있다. Eigen 같은 새 의존성은 넣지 않는다.

### 5.2 클래스 다이어그램

```mermaid
classDiagram
direction TB
class AppCore {
  +start()
  +stop()
  +snapshot() SystemSnapshot
  +world() WorldState
  +switchModel(name) bool
}
class FramePool {
  +beginWrite() int
  +commit(slot, meta)
  +acquireLatest() FrameRef
  +acquireById(id) FrameRef
}
class FrameRef {
  +mat() Mat
  +meta() FrameMeta
}
class CameraService {
  -pipeline BGR direct
  +snapshot() CameraSnapshot
}
class AiService {
  -thread rc-ai core1
  +snapshot() AiSnapshot
}
class ModelManager {
  +requestSwap(name)
  +active() PersonDetector
}
class PersonDetector {
  +detect(frame, plan, out) Timing
}
class Preprocessor {
  +plan(src, dst, roi) LetterboxPlan
  +run(bgr, plan, chw)
}
class OrtEngine {
  +run()
  -IoBinding
  -global thread pool
}
class ModelCard {
  +opThr float
  +thrLow float
  +footErrMedian float
}
class RoiPlanner {
  +next(frameMeta, world) Roi
}
class PfcLoop {
  -thread rc-pfc core0
  +tick()
}
class Tracker {
  +predict(t)
  +update(batch, imu)
  +tracksAt(t) List~TrackOut~
}
class KalmanBox
class GroundEkf
class CameraMotion
class EgoEstimator {
  +update(imu, gps, cmd) EgoState
}
class PolicyEngine {
  +mode Policy
  +step(world) Command
}
class AebSupervisor {
  +evaluate(world) AebState
}
class GapController
class PurePursuit
class CommandShaper
class VehicleController {
  +drive(dir) bool
  +driveAt(pct, owner) bool
  +heartbeat(source)
  +setInhibit(src, on)
  +setForwardInhibit(src, on)
}
class DriveService {
  -ManagedOutput 3-retry stop
}
class ImuService {
  +history() ImuHistory
}
class GpsService
class Profiler
class SysMonitor
class TelemetryWriter
class VideoRecorder
class MainWindow
class CameraView
class MiniMap
class HudBar

AppCore *-- FramePool
AppCore *-- CameraService
AppCore *-- AiService
AppCore *-- PfcLoop
AppCore *-- DriveService
AppCore *-- ImuService
AppCore *-- GpsService
AppCore *-- TelemetryWriter
CameraService --> FramePool : commit
AiService --> FramePool : acquireLatest
AiService *-- ModelManager
AiService --> RoiPlanner
ModelManager o-- PersonDetector : active and staged
PersonDetector *-- Preprocessor
PersonDetector *-- OrtEngine
PersonDetector --> ModelCard
AiService ..> PfcLoop : SpscRing DetBatch
PfcLoop *-- Tracker
Tracker *-- KalmanBox
Tracker *-- GroundEkf
Tracker --> CameraMotion
PfcLoop *-- EgoEstimator
PfcLoop *-- PolicyEngine
PolicyEngine *-- AebSupervisor
PolicyEngine *-- GapController
PolicyEngine *-- PurePursuit
PolicyEngine *-- CommandShaper
PfcLoop --> VehicleController : driveAt and heartbeat pfc
DriveService *-- VehicleController
PfcLoop ..> ImuService : Seqlock read
PfcLoop ..> GpsService : snapshot
MainWindow --> AppCore
MainWindow *-- CameraView
MainWindow *-- MiniMap
MainWindow *-- HudBar
CameraView --> FramePool : FrameRef
TelemetryWriter --> Profiler
TelemetryWriter --> SysMonitor
TelemetryWriter *-- VideoRecorder
```

### 5.3 데이터 흐름

```mermaid
flowchart LR
  subgraph C0["CPU0: I/O · UI · 제어"]
    CAM["libcamera ISP<br/>BGR888 448x336 @30"] --> CAP["rc-cap<br/>appsink → slot memcpy 1회"]
    IMU["rc-imu 50/100 Hz<br/>EUL+GYR+LIA"] --> IMUS[("Seqlock ImuHistory")]
    GPS["rc-gps 기존"] --> GPSS[("GpsSnapshot")]
    PFC["rc-pfc<br/>Tracker → GroundEKF → Ego → Policy → AEB"]
    VEH["VehicleController 기존<br/>lease · heartbeat · inhibit"] --> HAT["ManagedOutput → RobotHat<br/>3-retry stop 기존"]
    GUI["rc-gui Qt6 15 Hz<br/>CameraView · HUD · MiniMap"]
    TLM["rc-tlm CSV · SysMonitor · REC"]
  end
  subgraph C1["CPU1"]
    AI["rc-ai<br/>ROI → Pre fused → ORT Run → decode/NMS → unletterbox"]
  end
  subgraph C23["CPU2-3"]
    W2["ort-w2"]
    W3["ort-w3"]
  end
  CAP --> POOL[("FramePool 6 slots<br/>refcount lock-free")]
  POOL --> AI
  AI <--> W2
  AI <--> W3
  AI --> Q[("SpscRing DetBatch")]
  Q --> PFC
  POOL --> GUI
  POOL --> TLM
  IMUS --> PFC
  GPSS --> PFC
  PFC --> VEH
  PFC --> WS[("Seqlock WorldState")]
  WS --> GUI
  WS --> TLM
  GUI -- "수동 명령 · heartbeat ui" --> VEH
```

**주파수 브리지 타임라인** (30 Hz 카메라, 약 16 Hz 추론):

```
t[ms]   0      33      67      100     133     167     200
cam     F0     F1      F2      F3      F4      F5      F6           FramePool commit
ai      [F0: pre 1 + infer 57 + post]→D0  [F2 ...]→D2  [F4 ...]→D4   최신 프레임 정책
pfc     p0     p1   u(D0@t0) p2  p3  u(D2@t2) p4  p5  u(D4@t4)      프레임마다 예측, 검출이 오면 그 캡처 시각에 갱신
ui         r        r        r        r                             15 Hz, 표시 프레임 시각으로 예측한 박스
```
- 필터 상태는 **마지막 측정 시각(t_meas)**에 유지한다. 표시와 제어용 값은 상태를 복사한 뒤 표시 프레임 시각까지 외삽해서 만든다(원본 상태는 바꾸지 않는다).
- 검출은 AI 스레드 하나에서 순서대로 도착하므로 OOSM(순서 뒤바뀐 측정)이 생기지 않는다. 지연 보상이 정확하고 단순하다.

### 5.4 데이터 계약 (모두 trivially copyable, 고정 크기)

```cpp
struct FrameMeta { uint64_t id; int64_t tCaptureNs, tCommitNs; uint16_t w, h; };   // tCapture: PTS 기반 추정

struct Det { float x1, y1, x2, y2, score; uint8_t flags; };   // frame px. flags: FROM_ROI, ROI_EDGE_{L,R,T,B}
struct DetBatch {                                             // SPSC로 이동, 약 3 KB
  uint64_t frameId; int64_t tCaptureNs, tDoneNs;
  uint32_t modelEpoch;                                        // hot-swap마다 증가
  float opThr, thrLow, footSigmaK;                            // ModelCard 값을 배치마다 복사해서 swap에 안전
  uint16_t frameW, frameH, count; uint8_t roiMode;
  std::array<Det, 128> dets;
  float preMs, inferMs, postMs;
};

struct TrackOut {                                             // WorldState 안, 약 80 B
  uint32_t id; uint8_t state /*TENT,CONF,LOST*/, flags /*TRUNCATED,ABOVE_HORIZON,CALIB_INVALID,COAST*/;
  float score, x1, y1, x2, y2;                                // tFrame 시각으로 예측한 frame px
  float footU, footV, footSigmaPx;
  float gx, gy, gvx, gvy;                                     // ego 좌표 [m],[m/s] (x 전방, y 우측), 무효면 NaN
  float range, rangeRate, bearingDeg, sigmaRange, ttc;
  float ageS, sinceUpdateS;
};
struct EgoState { float v, sigmaV, yawRateDps, headingDeg; uint8_t headingSrc, gpsLabel; double lat, lon; };
struct StageStats { float emaMs[8], p95Ms[8]; };              // Cap Age Pre Infer Post Track Ctrl E2E
struct WorldState {                                           // Seqlock, 약 3 KB
  uint64_t frameId; int64_t tFrameNs, tComputedNs;
  EgoState ego; StageStats stages;
  uint8_t policy, pfState, aebState; char aebReason[24];
  int32_t targetId; float cmdSpeedPct, cmdSteerDeg; bool calibValid;
  uint16_t nTracks; std::array<TrackOut, 32> tracks;
};
```

### 5.5 모듈별 파일 구조

```
rc_car_v2/
├─ docs/ARCHITECTURE_V3.md                  (이 문서)
├─ CMakeLists.txt                     CHG   새 소스와 테스트, RC_SANITIZE=address|thread|undefined 옵션, NEON 자동 감지
├─ config/config.json                 CHG   선택 섹션 추가 (runtime/tracker/fusion/control/telemetry). 기본값 = V2 동작
├─ src/
│  ├─ rt/                             NEW
│  │  ├─ CpuAffinity.{h,cpp}                pinSelf/pinThread/verify/coreMap, ThreadSpec, 스케줄 fallback
│  │  ├─ SpscRing.h                         bounded SPSC (2의 거듭제곱 크기, cache-line padding, acq/rel)
│  │  ├─ Seqlock.h                          단일 writer와 다중 reader, 워드 단위 relaxed atomic 복사 (TSAN 통과)
│  │  ├─ FramePool.{h,cpp}                  refcount slot pool, FrameRef(RAII), latest(idx,seq) 64-bit 원자값
│  │  ├─ PiMutex.h                          PTHREAD_PRIO_INHERIT
│  │  └─ StageClock.h                       CLOCK_MONOTONIC ns, ScopedStage
│  ├─ hal/Bno055.{h,cpp}              ADD   readGyroEuler() (0x14–0x1F, 12 B), readLinearAccel() (0x28–0x2D, 6 B)
│  ├─ devices/
│  │  ├─ CameraService.{h,cpp}        CHG   BGR direct, FramePool producer, PTS 타임스탬프, stall/backoff/fallback 유지
│  │  ├─ FrameHub.{h,cpp}             CHG   FramePool 위의 호환 facade (shared_ptr deleter가 FrameRef를 해제)
│  │  ├─ ImuService.{h,cpp}           ADD   gyro/LIA, ImuHistory(64 샘플) Seqlock 게시. heading 식은 그대로
│  │  ├─ Vehicle.{h,cpp}              ADD   driveAt, named heartbeat, forward inhibit, owner, PiMutex
│  │  └─ DriveService.{h,cpp}         유지   (3회 재시도 stop 경로 무변경)
│  ├─ ai/
│  │  ├─ Preprocess.{h,cpp}           ADD   LetterboxPlan, preprocessFused (LUT 경로 + NEON 경로, 시작 시 자체 검증)
│  │  ├─ InferenceEngine.h, OrtEngine.cpp CHG 전역 pool, IoBinding, 정적 출력 버퍼, N 검증, warm-up
│  │  ├─ OrtStub.cpp                  유지
│  │  ├─ ModelSpec.h                  CHG   opThr, thrLow, cardPath, expectedN, roi 필드 추가
│  │  ├─ ModelCard.{h,cpp}            NEW   sidecar JSON 또는 zoo manifest 파싱, 기본값 fallback
│  │  ├─ ModelManager.{h,cpp}         NEW   백그라운드 로드 → AI 스레드에서 warm-up → 경계 swap → 지연 해제와 롤백
│  │  ├─ RoiPlanner.{h,cpp}           NEW   FULL / 교대 N:1 / 트랙 기반 crop, AEB 커버리지 규칙
│  │  ├─ PersonDetector.{h,cpp}       CHG   고정 버퍼, 이중 임계값 decode, ROI 역매핑
│  │  ├─ AiService.{h,cpp}            CHG   FramePool, ModelManager, DetBatch ring. health 의미는 그대로
│  │  └─ GroundProjector.{h,cpp}      ADD   toMetersFast(u,v), jacobian(u,v), horizonRow(), validity
│  ├─ perception/                     NEW
│  │  ├─ KalmanBox.h                        8상태 CV 칼만 (cv::Matx, 가변 dt)
│  │  ├─ Hungarian.h                        O(n³) 할당, n ≤ 32
│  │  ├─ Tracker.{h,cpp}                    ByteTrack-lite (2단계 연관, n_init, TTL)
│  │  ├─ CameraMotion.{h,cpp}               자이로 Δψ → Δu (f_x 설정값 또는 자기 보정)
│  │  └─ GroundEkf.{h,cpp}                  트랙별 지면 EKF, 픽셀 영역 측정 모델
│  ├─ fusion/                         NEW   EgoEstimator.{h,cpp}, WorldState.h
│  ├─ control/                        NEW   PolicyEngine, AebSupervisor, GapController, PurePursuit, CommandShaper (.h/.cpp)
│  ├─ telemetry/                      NEW   Profiler, SysMonitor, TelemetryWriter, VideoRecorder (.h/.cpp)
│  └─ app/
│     ├─ AppCore.{h,cpp}              CHG   rt 부트스트랩, PFC, ModelManager, 텔레메트리 조립
│     ├─ AppConfig.{h,cpp}            CHG   새 섹션과 CLI (--policy, --no-pin, --roi, --record, --csv)
│     └─ PfcLoop.{h,cpp}              NEW   perception-fusion-control 루프
├─ apps/qt/  MainWindow.{h,cpp} CHG · Widgets.{h,cpp} CHG (HudBar, 트랙 오버레이, AEB 회랑, MiniMap RADAR와 예측 경로)
├─ apps/headless/main.cpp             CHG   상태줄에 단계별 ms와 트랙 추가, 자율 정책은 simulated 전용
├─ tools/ bench.cpp                   CHG   --pin, --iobinding, --alloc-count, --verify-fused
│         pi_probe/{cam_probe.sh, app_probe.sh}  NEW  (이번 기준선 측정 스크립트를 정리해서 추가)
└─ tests/  기존 7개 무변경
          + NEW: test_spsc_ring · test_seqlock · test_frame_pool · test_affinity · test_preprocess_fused
                 test_unletterbox_dynamic · test_model_contract · test_tracker · test_ground_ekf
                 test_ego_estimator · test_controller_safety · test_policy_modes · test_vehicle_autonomy
```

### 5.6 시작과 종료 순서 (기존 순서에 끼워 넣기)

```
start: rt::bootstrap(main을 core0에 고정, 이름, 코어 맵)
       → drive → camera(FramePool) → imu → gps → ai(rc-ai@core1 + ORT env)
       → pfc(MANUAL로 시작) → telemetry → 정책 감시 스레드(기존)
stop:  emergencyStop (기존, 최우선)
       → pfc 정지(자율 owner 해제, pfc heartbeat 요구 해제)
       → 정책 감시 스레드 join → drive.stop
       → FramePool close → ai(ModelManager 로더 join) → telemetry flush
       → gps → imu → camera
```

---

## 6. 목표별 상세 설계

### 6.1 목표 1: 코어 고정, lock-free, zero-copy 파이프라인

**캡처 Tier A** (지금 바로, 새 패키지 없음):
- 파이프라인: `libcamerasrc ! video/x-raw,width=W,height=H,framerate=30/1,format=BGR ! appsink drop=true max-buffers=1 sync=false`
  - `videoconvert`와 `queue`를 뺀다. 스레드 경계가 하나 줄어든다.
  - 25.3%에서 4.8%로 줄어든다 [측정].
- `cap.read(slot.mat)`: 미리 할당된 같은 크기·타입의 Mat이면 OpenCV `copyTo`가 재할당하지 않는다. 즉 **memcpy 1회, 할당 0회**이며, 슬롯 data 포인터가 그대로인지를 검사한다.
- 색 동등성 확인: ISP BGR888(Full range)과 기존 NV12+`videoconvert` 결과를 같은 장면에서 비교한다. 채널별 평균과 표준편차, 그리고 검출 일치율(같은 모델, IoU 0.5 이상 일치 95% 이상)을 확인한다. 학습 분포와의 차이를 막기 위한 **Step 2 승인 조건**이다.
- 타임스탬프: OpenCV 백엔드는 센서 시각을 바로 주지 않는다. 버퍼 PTS(`CAP_PROP_POS_MSEC`)에 `min(t_read − PTS)` 오프셋 추정을 더해 단조 시계로 바꾼다(단방향 시계 동기 방식). 정확도는 1–3 ms 수준으로 예상하며 문서에 정직하게 표기한다. 읽을 수 없으면 `t_read − 설정 지연값`으로 대체한다.
- 해상도:
  - 기본은 448×336이다(캘리브레이션 원본).
  - 640×480은 같은 센서 모드라 FOV가 같다. 캘리브레이션이 스케일만으로 정확히 맞고 ROI 확대(§6.4)에 쓴다. CPU는 4.2% [측정]이다.
  - 960×720은 센서 모드가 바뀌므로 **금지**한다(재캘리브레이션 필요).

**캡처 Tier B** (선택, S6 승인 후): libcamera C++ API를 직접 쓰고 dmabuf를 mmap해서 Tier A의 memcpy 1회까지 없앤다. 정확한 `SensorTimestamp`도 얻는다. FramePool slot이 libcamera Request 버퍼를 refcount로 붙잡는 구조라 인터페이스는 그대로다.

**FramePool** (N=6, 640×480 기준 5.5 MB, 모든 할당은 생성자에서):
- slot 상태 워드: `bit31 = WRITER`, `bit0..30 = refcount`. `latest_`는 `(idx, seq)`를 64비트 하나에 담는다.
- Writer(`rc-cap`, 단일):
  - 현재 latest가 아닌 slot을 라운드로빈으로 찾아 CAS `0 → WRITER`로 확보한다.
  - 실패하면(전부 참조 중이면) **프레임을 버리고 `starved`를 센다. 생산자는 절대 막히지 않는다.**
  - 쓰기가 끝나면 `seq` 저장 → `fetch_and(~WRITER, release)` → `latest_.store(release)` → 대기자를 깨운다.
- Reader(`rc-ai`, GUI, 녹화, facade):
  - `L = latest_.load(acquire)` → `fetch_add(1, acq_rel)`
  - 이전 값에 WRITER가 있으면 감소 후 재시도
  - `slot.seq != L.seq`이면 감소 후 재시도(재활용 감지, 64비트 seq라 ABA 없음)
  - 통과하면 FrameRef를 돌려준다. 비용은 원자 연산 몇 번(수십 ns)이다.
- `acquireById(id)`: GUI가 `WorldState.frameId`에 해당하는 프레임을 골라 **박스와 영상을 정확히 맞추는** 데 쓴다.
- 참조 상한: AI 1, GUI 1–2, 녹화 1, facade 1. 여기에 latest 1과 쓰는 중 1을 더해 6 이하라 starvation이 생기지 않는다(테스트로 확인).
- `FrameHub`는 이 위의 facade로 남긴다. 기존 `frames()->latest().image`와 test_no_hardware를 그대로 지원한다.

**전처리 (bit-exact 단일 패스)**:
1. `LetterboxPlan`: (src 크기, dst 크기, ROI)마다 한 번 계산한다. scale, newW, newH, padX, padY, roi rect를 담는다.
2. `cv::resize(src(roi), scratch8u, {newW,newH}, INTER_LINEAR)`: 미리 할당한 scratch에 쓴다.
   - OpenCV의 8U 고정소수점 bilinear를 그대로 써서, 기존 C++ 경로와 **같은 함수 호출이므로 bit-exact**다. resize를 다시 구현하지 않는다.
3. 융합 패스 한 번:
   - 행 단위로 pad 영역은 `LUT[114]`로 채운다.
   - 내용 영역은 BGR 바이트 3개를 읽어 R/G/B 평면 `[y*W+x]`에 `LUT[byte]`를 쓴다.
   - 출력 버퍼는 **IoBinding에 묶인 ORT 입력 텐서 메모리 자체**다(복사 0).
   - LUT는 기존 `convertTo(CV_32F, 1/255)`를 0–255 값에 적용해서 만든다. 그래서 정의상 같은 float 값이 나온다.
   - NEON 경로(`vld3q_u8` → widen → `vcvtq_f32` → `vmulq`)는 시작할 때 256개 값을 LUT와 비교하는 자체 검증을 통과해야만 켠다. 실패하면 LUT 경로로 간다.
4. 프레임은 resize 직후 바로 해제한다(FrameRef를 쥐는 시간 ≈ 0.4 ms).
- 비용 예상: 448×336→320×240에서 resize 약 0.35 ms + 융합 약 0.2–0.4 ms. **Pre ≤ 2 ms를 넉넉히 만족**한다.

**ORT 엔진**:
- `Ort::Env`(전역 pool, §4.2)를 쓴다. 세션 옵션은 ORT_ENABLE_ALL, sequential, `DisablePerSessionThreads`다.
- spin은 기본 off(지시대로)이며 설정 키로 둔다. Step 3에서 off와 `allow_spinning=1`을 A/B 비교해 채택 여부만 보고한다.
- IoBinding:
  - 입력 `Ort::Value`는 우리 float 버퍼 위에 **모델당 1회** 생성한다.
  - 출력 `boxes [1,N,4]`, `scores [1,N]`은 정적 shape에서 크기를 정해 고정 버퍼에 묶는다.
  - CPU arena가 warm-up을 마친 뒤에는 **Run마다 malloc이 0**이어야 한다. `rc_bench --alloc-count`로 측정한다.
- 모델 메타 자동 감지: 입력 H×W와 출력 N을 읽어 `expectedN(strides, W, H)`와 비교한다. 다르면 경고만 하고 사용 여부는 레지스트리 설정을 따른다.

**후처리**:
- `score ≥ min(thrLow, opThr)`인 후보만 고른다(대부분 수십 개 이하). NaN, inf, w/h ≤ 1을 버리는 규칙은 기존 decoder와 같다.
- 그다음 NMS 0.5(O(k²), k가 작음) → `max_det` → unletterbox(+ROI offset) → frame px 순서다. 벡터는 `reserve` 후 `clear`만 써서 할당이 없다.

### 6.2 목표 2: C++20 경량 칼만 트래커 (주파수 브리지)

**이미지 평면 필터 `KalmanBox`** (연관과 표시용):
- 상태 `[u, v, w, h, u̇, v̇, ẇ, ḣ]`. 여기서 u는 박스 하단 중앙 x, v는 **하단 y(foot 행)**다.
- 측정 `z = [u, v, w, h]`.
- 프로세스 노이즈와 측정 노이즈는 h에 비례한다(ByteTrack 방식).
- foot 측정 σ는 **ModelCard의 `foot_err_median`**에서 가져온다(연구 §8 지표). `σ_v = 1.48 × foot_err_median × h`인데, 1.48은 중앙값 절대오차를 표준편차로 바꾸는 계수다.
  - 예: p2a_B_adamw의 foot_err 0.026이면 h=100 px에서 σ_v ≈ 3.9 px.
  - 모델을 바꾸면 노이즈 사전값도 함께 바뀐다(DetBatch에 복사된 값을 쓴다).
- 가변 dt: 상태는 t_meas에 두고, 표시와 제어용 값은 `predictCopy(t_frame)`으로 만든다(§5.3).

**연관** (DetBatch 하나에 대해, 캡처 시각 t_c 기준):
1. 모든 트랙을 t_c로 예측한다. 이때 **CameraMotion**을 적용한다. `[t_meas, t_c]` 구간 자이로 yaw를 적분해 `Δu = f_x · Δψ`만큼 이동시킨다. 회전하는 동안 연관이 끊기는 것을 막는다.
2. 1단계: 고신뢰 검출(score ≥ opThr)과 전체 트랙(TENT, CONF, LOST)을 비용 `1 − IoU`로 Hungarian 매칭한다.
   - 게이트는 IoU ≥ 0.2다. 작은 박스(h < 40 px)는 foot 점 Mahalanobis가 χ²₂ 9.21 이하이면 IoU가 0이어도 비용 0.9로 허용한다.
3. 2단계: **저신뢰 검출**(thrLow ≤ score < opThr)과 남은 활성 트랙을 IoU ≥ 0.5로 매칭한다. 신뢰도가 op_thr 근처에서 오르내릴 때 생기는 깜빡임을 없애는 ByteTrack의 핵심 단계다.
4. 매칭되지 않은 고신뢰 검출 중 score ≥ opThr + 0.05인 것은 TENTATIVE로 만든다. `n_init = 2`회 연속 매칭되면 CONFIRMED가 된다(15 Hz에서 약 133 ms).
5. 매칭되지 않은 트랙은 LOST로 바꾸고 **`max_age = 700 ms`**가 지나면 삭제한다.
   - 30 Hz 카메라 기준 21프레임, 15 Hz AI 기준 10프레임이다. 요구사항의 "5–10프레임 가림"은 어느 기준으로 읽어도 충족한다.
   - LOST 상태에서는 점선으로 coast 표시만 한다. 제어는 **갱신 후 300 ms 이내** 트랙만 쓴다. AEB는 TTL까지 σ를 키워 가며 보수적으로 쓴다.
- 복잡도: IoU 행렬 O(T·D) + Hungarian O(n³)이고 n ≤ 32이므로 50 µs 미만이다. 결정적으로 동작한다(ID 단조 증가).
- f_x 기본값은 H의 방위각 모델에서 나온 227.5 px(@448, 해상도에 비례)다. **Step 3에서 제자리 회전 시험**(자이로 적분 대 영상 위상상관 이동량)으로 자기 보정해 `camera.fx_px`에 저장한다.

**지면 필터 `GroundEkf`** (트랙별, 제어용):
- 상태 `[x, y, vx_w, vy_w]`. 위치는 ego 좌표(x 전방, y 우측), 속도는 대상의 **월드 속도를 ego 축으로 표현**한 값이다.
- 예측: ego 이동(`v_ego·dt`, `Δψ` 회전)을 빼고 등속으로 진행한다.
- 측정: **원시 검출의 foot 픽셀**(이미지 필터 출력이 아님). 같은 측정을 두 번 필터링하지 않기 위해서다.
  - 측정 모델 `h(x) = π(H⁻¹·[x,y,1])`(base 좌표로 스케일 후)이고 Jacobian은 해석식이다.
  - 측정 노이즈는 픽셀 영역 `R = diag(σ_u², σ_v²)`다. 먼 거리의 비선형(8 m에서 29 cm/px)에 강하다.
- 출력: 거리 r, ṙ(= p·v_rel/|p|), 방위, σ_r, TTC(= r / max(ε, −ṙ)).
- 유효성:
  - `v ≤ v_h + 8 px`(약 28 m 이상) → ABOVE_HORIZON, 무효
  - 박스 하단 ≥ H−2 → TRUNCATED. 거리를 0.63 m 이하로 간주하고 AEB를 즉시 동작시킨다.
  - 마운트가 중앙이 아니면 → CALIB_INVALID, 거리 숨김(기존 규칙)

### 6.3 목표 3: 공간 센서 융합과 예측 제어

**Bno055와 ImuService 확장** (heading 경로는 그대로):
- 한 주기의 I2C 트랜잭션:
  - `0x14–0x1F` 12 B: GYR + EUL. EUL 바이트는 기존과 같은 식으로 heading을 만든다.
  - `0x28–0x2D` 6 B: LIA
  - CALIB_STAT은 1 Hz로만 읽는다.
- 기본 주기는 50 Hz다. 버스 부하가 현재의 약 3배(HAT와 같은 i2c-1 공유)이고, 100 Hz는 옵션이다.
- **버스 클럭은 바꾸지 않는다**(Pi의 clock-stretching 버그 때문). 에러가 늘면 기존 failLimit과 backoff가 처리한다. Step 3에서 에러율을 측정한다.
- 게시는 `Seqlock<ImuHistory>`(최근 64샘플 링, 각 샘플: t, gyroZ, liaX, liaY, heading, valid)로 한다. PFC가 구간 적분에 쓴다.

**EgoEstimator** (속도):
- 상태 `[v, b_a]`. 입력은 LIA 전방축(설치 축 매핑은 설정).
- 의사측정:
  1. **명령 모델** `v_cmd = g(duty)`: 데드밴드와 기울기. Step 3에서 GPS나 줄자로 보정하고, σ는 0.3 m/s로 크게 둔다.
  2. **ZUPT**: 명령 0이 300 ms 이상, |gyro| < 2°/s, LIA 분산이 작음 → v = 0, σ 0.02
  3. **GPS 속도**: FIX이고 v > 0.5 m/s일 때 σ 0.3
- IMU가 Fault이면 명령 모델과 GPS만 쓰고 σ_v를 키운다. AEB 여유거리도 이에 맞춰 자동으로 늘어난다.
- 예상 정확도는 ±0.2–0.3 m/s다. 진동이 큰 RC카에서 LIA만으로 적분하지 않는 이유다.

**정책** (`PolicyEngine`, Qt에서 전환):

| 정책 | 조종 주체 | AEB | 설명 |
|---|---|---|---|
| `MANUAL` | UI (현행) | 꺼짐 | **현재 동작과 비트 단위로 같다.** PFC는 HUD용 계산만 하고 차량에는 아무것도 쓰지 않는다 |
| `SAFETY_STOP` | UI | **켜짐** | 수동 조종에 자동 제동만 추가. 전진만 막고 후진은 허용한다 |
| `PERSON_FOLLOW` | PFC (`driveAt`) | 켜짐 (우선) | 잠근 대상과 거리를 유지. 자율 후진 없음, 속도 상한 있음 |

전환 조건과 규칙:
- PERSON_FOLLOW 진입 조건: 정지 상태, 캘리브레이션 유효(마운트 중앙), AI 정상, 대상 잠금(클릭하거나 `T` 키로 회랑 안 가장 가까운 CONFIRMED 사람을 잠금), 데드맨 유지.
- 자율 모드에서는 **마운트를 중앙에 고정**하고 J/L/I/K 키를 비활성화한다.
- **조작 개입**: PF 중 W/S/A/D 키를 누르면 즉시 정지하고 MANUAL로 바뀐다.
- 데드맨을 놓으면 정지한다(PF IDLE). 인지가 300 ms 이상 갱신되지 않거나 대상을 0.5 s 이상 잃으면 완만히 정지하고 대기한다. 자동 재잠금은 기본 꺼져 있다(다른 사람을 따라가는 것을 막기 위해).

**AebSupervisor**:
- 회랑: `|y + v_y·TTC| ≤ 차폭/2 + 여유`(기본 0.25 m), `0 < x ≤ max_range`(기본 4 m). 측면에서 들어오는 사람도 포함한다.
- 정지거리 `d_stop = v·t_react + v²/(2·a_brake) + margin`. 기본값은 t_react 0.2 s(E2E_sensor와 작동 지연 포함), a_brake는 Step 3 측정값(그 전에는 보수적으로 1.5 m/s²), margin 0.3 m다.
- 트리거(전진 중이거나 전진 명령이 있을 때만):
  - `r − 2σ_r ≤ d_stop`
  - 또는 `TTC < 1.0 s`이면서 접근 속도 > 0.2 m/s
  - 또는 TRUNCATED
  - 또는 1.0 m 이내의 단일 고신뢰 검출(≥ opThr + 0.1). 확인을 기다리지 않는 빠른 경로다.
- 동작: `setForwardInhibit("aeb")` → 기존 inhibit 경로로 target이 즉시 0이 된다 → `ManagedOutput`의 stop(3회 재시도)이 그대로 실행된다.
- 해제: 회랑이 1.0 s 동안 비어 있고 **전진 키를 한 번 뗐다가 다시 누르면** 해제한다(갑자기 다시 출발하는 것을 막기 위해).
- 인지가 멈추면 SAFETY_STOP과 PF에서 `"perception"` 전진 inhibit을 건다. 카메라 Fault inhibit(기존)은 그대로 유지한다.

**추종 제어**:
- 속도: duty 영역에서 PD를 쓴다. `duty = clamp(Kp·(r − r*) + Kd·ṙ, 0, cap)`. 데드밴드 보상(최소 유효 duty = `speed.min`), 가속과 저크 제한을 둔다. `r ≤ r_stop`(0.8 m)이면 0이다. 적분항은 기본 0이며 쓸 때는 조건부 적분으로 anti-windup을 건다.
- 조향(Pure Pursuit): `κ = 2y/(x²+y²)`, `δ = atan(κ·L_wb)` → `servo = center + gain·δ`.
  - **기존 clamp [−90, −50]과 center −75를 유지**한다. 슬루 제한은 120°/s다.
  - 조향각이 크면 속도를 줄인다.
- `CommandShaper`는 마지막 단계다. NaN이나 inf가 들어오면 (0, center)를 내보낸다. 모든 출력은 설정 한계 안으로 clamp한다.

**VehicleController 추가 API** (기존 시그니처와 의미는 그대로):

```cpp
enum class CmdOwner : uint8_t { Manual, Autonomy };
bool driveAt(double signedPct, CmdOwner who);       // 연속 속도 명령, 호출마다 lease 연장. Autonomy는 0 이상만 허용
void heartbeat(std::string_view source);            // "ui"는 기존 heartbeat()와 같음, "pfc" 추가
void requireHeartbeat(std::string_view source, bool on);   // pfc는 자율 engaged 동안만 요구
void setForwardInhibit(const std::string& src, bool on, const std::string& reason = {});   // 전진만 차단
void setOwner(CmdOwner);                            // owner가 아닌 쪽의 이동 명령은 거부. stop과 emergencyStop은 항상 허용
```
- 기존 20 ms 워치독 tick이 필요한 named heartbeat 타임아웃을 함께 검사한다.
- PFC가 멈추면 `pfc` heartbeat 250 ms(`control.heartbeat_ms`, 범위 60–2000)와 `driveAt` lease 600 ms 가운데 먼저 끝나는 쪽이 차를 세운다. 700 ms는 `ui` heartbeat(`drive.heartbeat_timeout_ms`) 값이다.

### 6.4 목표 4: v2 모델 전체 지원과 적응형 런타임

**입력과 출력 자동 감지**. N = Σ h·w (stride-2 conv마다 ceil(x/2)):

| 모델 | 입력 | stride | N | 근거 | Pi p50 (3T) |
|---|---|---|---|---|---|
| s1_hn2_320 (v1, 롤백용) | 320×240 | p2–p5 | 6380 | [측정] ONNX | 74.1 ms (bench total) |
| **B** d_n | 320×240 | p3–p5 | 1580 | [측정] ONNX | 58.6 ms [측정] / 59.5 (LATENCY_MAP) |
| **D** d_n_dw | 384×288 | p3–p5 | 2268 | [측정] ONNX | 59.8 ms [측정] / 60.4 |
| **C** d_t_p2 | 384×288 | p2–p5 | 9180 | [계산] | 59.3 (LATENCY_MAP) |
| d_t_dw | 448×336 | p3–p5 | 3094 | [계산] | 48.6 (LATENCY_MAP) |
| KD (p3_kd_B 등) | 학생 모델과 같음 | — | 학생과 같음 | 계약 동일 | 학생과 같음 |

- 캘리브레이션 정렬 연쇄: model px → (ROI px) → frame px(unletterbox) → base 448×336(projector 스케일) → m.
  - (frame, model, ROI)의 모든 조합에 대해 **test_unletterbox_dynamic**이 왕복 오차 ≤ 1e-3 px와 미터 불변성을 확인한다.

**ModelCard** (`<model>.card.json`, 없으면 zoo manifest, 그래도 없으면 config):
```json
{ "name": "rc_v2_B_320x240_fp32", "input": [320, 240], "strides": [8, 16, 32], "expected_n": 1580,
  "op_thr": 0.27, "thr_low": 0.10, "p75_thr": null, "foot_err_median": 0.026,
  "sha256": "…", "pi4_p50_ms": 58.6, "source": "FINAL_REPORT p2a_B_adamw E1" }
```
- `op_thr`는 고신뢰 임계값이다(PI_DEPLOY_GUIDE: p2a_B_adamw E1 = 0.27). 카드가 없으면 기존 `conf`(예: s1_hn2_320은 0.30)를 쓴다. 하위 호환이다.
- `sha256`은 선택 검증이다. `ModelSpec`의 Phase 3 예약 필드를 이 단계에서 활성화한다.

**Hot-swap** (`ModelManager`):
1. UI가 `requestSwap(name)`을 호출하면 즉시 반환한다.
2. `rc-load`(core0, SCHED_IDLE)가 세션을 만들고(그래프 최적화) I/O와 N을 검증한다.
3. AI 스레드가 프레임 경계에서 warm-up을 2회 돌린 뒤 원자적으로 교체하고 `modelEpoch++`한다.
4. 이전 세션은 로더 스레드가 해제한다.
- 실패하면 기존 세션을 유지하고(롤백) UI에 `FAILED: 이유`를 표시한다.
- 검출 공백은 warm-up 2회(약 120 ms)뿐이고 그동안 트랙은 coast한다. 트랙은 frame 좌표계이므로 **교체 후에도 이어진다.**

**ROI 고해상도 crop** (`RoiPlanner`, 기본 off):
- 목적: 먼 거리의 작은 사람.
- 640×480으로 캡처하면 전체 프레임 패스는 0.5배 축소다. ROI 패스는 320×240을 1:1로 잘라 쓰므로 **2배 확대**다. 448×336 캡처에서는 1.4배다.
- ROI 위치: 가로 중앙, 위쪽 = `v_h − 0.35·H_roi`. 640×480에서는 26–266행, 160–480열이다.
  - foot 행 기준으로 약 1.9 m보다 먼 곳과 방위 ±26° 범위를 덮는다. 가까운 영역은 전체 프레임 패스가 맡는다.
- 스케줄 모드:
  - `alt` (FULL, FULL, ROI): 전체 프레임 약 11 Hz, ROI 약 5.5 Hz
  - `track`: PF 대상이 3 m보다 멀고 h < 60 px일 때 대상 주변을 crop
- **안전 규칙**: 전진 중에는 전체 프레임 검출 간격이 150 ms를 넘지 않게 한다(AEB 커버리지).
- ROI 가장자리에 닿은 박스는 `ROI_EDGE_*` 플래그를 단다. 아래쪽 가장자리에 닿았으면 foot 측정에 쓰지 않는다.
- 효과(먼 거리 recall)는 Step 3에서 측정하고 채택 여부를 정한다.

### 6.5 목표 5: 단계별 프로파일러와 텔레메트리 HUD

- **Profiler**:
  - 단계마다 writer 하나가 쓰는 lock-free 링(최근 256샘플)을 둔다.
  - 단계: Cap, Age, Pre, Infer, Post, Track, Ctrl, E2E_app, E2E_sensor, GUI paint
  - reader(HUD 2 Hz, CSV)가 EMA, p50, p95, max를 계산한다. 핫 패스에는 락이 없다.
- **SysMonitor** (`rc-tlm`, 1 Hz):
  - `/proc/stat` 코어별 사용률, `/proc/self/task/*/stat` 스레드별 사용률(이름 기준)
  - `thermal_zone0`, `rpi_volt/in0_lcrit_alarm`, `scaling_cur_freq`
  - `vcgencmd get_throttled`: 5초마다 `posix_spawn`으로 실행하고 비트를 해석한다. 0 저전압, 1 클럭 제한, 2 throttle, 3 soft temp, 16–19는 "발생 이력" 비트다.
- **HUD (Qt)**:
  - 상태바: `Cap 34 | Age 15 | Pre 0.8 | Inf 57.9 | Post 0.2 | Trk 0.05 | Ctl 0.04 | E2E 76 ms | AI 16.9 Hz | CPU 41/99/80/79% | 63.2°C | THR 0x0`
  - CameraView 오버레이:
    - 트랙 박스(표시 프레임 시각으로 예측), ID, `r ± σ`, 지면 속도 벡터(foot에서 그린 화살표), TTC
    - **AEB 회랑**(지면 사각형을 H⁻¹로 투영, 상태에 따라 색 변경), ROI 사각형, 잠금 표시
  - MiniMap:
    - GEO 모드: map.jpg + GPS(기존) + **예측 경로 호**(v, 조향 곡률, 2 s)
    - RADAR 모드: NO_GPS이거나 토글했을 때. ego 중심, 거리 링 1/2/3/5 m, 트랙 점과 속도 벡터, 회랑, 예측 경로
  - 컨트롤: 정책 선택, 모델 콤보(비동기 swap), ROI, CSV, REC 토글, 대상 잠금, 데드맨 표시
  - 비용 관리: 정적 레이어(지도, 링)는 QPixmap으로 캐시한다. QImage는 FrameRef를 감싸기만 해서 복사가 없다. 기본 15 Hz를 유지한다.
- **CSV** (10 Hz 기본, 30 Hz 옵션). 위치는 `~/rc_logs/YYYYmmdd_HHMMSS/` 아래 `telemetry.csv`, `video.mkv`, `meta.json`(config 스냅샷, ModelCard, git hash)이다.
  - 열:
    - `t_mono_ns, frame_id, policy, model, cap_ms … e2e_ms, ai_hz`
    - `cpu0..3, temp_c, throttled`
    - `v_ego, v_sigma, yaw_deg, yaw_rate_dps, lia_x`
    - `gps_label, lat, lon, gps_speed`
    - `cmd_speed_pct, cmd_steer_deg, aeb_state, aeb_reason`
    - `target_id, target_x, target_y, target_r, target_rdot, target_ttc, n_tracks`
    - `tracks`(`id:x:y:vx:vy;…`)
  - 쓰기는 버퍼링한 fwrite이고 1 Hz로 flush하며 50 MB마다 파일을 넘긴다.
- **녹화**: `cv::VideoWriter`(GStreamer `appsrc ! video/x-raw,format=BGR ! (v4l2convert 또는 videoconvert) ! v4l2h264enc ! h264parse ! matroskamux ! filesink`)를 쓴다. 하드웨어 인코딩이라 프레임 복사 1회만 든다. 인코더 입력 caps와 변환 경로는 WP10에서 확인한다(`v4l2h264enc`는 I420/NV12/RGB 계열 입력).
  - frame_id와 시각을 CSV와 맞춰 둔다. 재생은 기존 `camera.source=file:`로 AI와 트래커를 오프라인에서 다시 돌려 튜닝하는 데 쓴다.

---

## 7. 안전 설계

**계층** (아래 계층은 위 계층과 무관하게 동작):

| 계층 | 메커니즘 | V3 변경 |
|---|---|---|
| L0 | RobotHat 초기화 시 모터 0, ManagedOutput 3회 재시도 stop, board drop 후 재연결 | 없음 |
| L1 | VehicleController lease 600 ms, heartbeat 700 ms("ui"), 출력 에러 시 target 0 | `driveAt` lease, `pfc` heartbeat(자율 시) **추가** |
| L2 | AppCore 정책 감시: camera Fault → `camera` inhibit | 자율 모드에 `perception` 전진 inhibit 추가 |
| L3 | AebSupervisor (SAFETY_STOP, PF) | 신규 |
| L4 | PolicyEngine 가드: 속도 상한, 자율 후진 금지, 데드맨, 마운트 중앙 고정, 조작 개입 | 신규 |

**장애 매트릭스**:

| 장애 | 감지 | 반응 | 테스트 |
|---|---|---|---|
| 카메라 정지 또는 분리 | stall 1500 ms (기존) | Fault → `camera` inhibit (기존), PF 종료 | test_no_hardware, test_policy_modes |
| AI 정지 또는 swap 실패 | DetBatch가 300 ms 이상 없음 | `perception` 전진 inhibit, 트랙 coast 후 만료, swap 롤백 | test_controller_safety |
| PFC 정지 | `pfc` heartbeat 250 ms(`control.heartbeat_ms`), lease 600 ms | 기존 워치독이 정지 | test_vehicle_autonomy |
| GUI 정지 | `ui` heartbeat 700 ms (기존) | 정지 (기존) | test_vehicle |
| IMU Fault | 기존 failLimit | Ego는 명령 모델과 GPS로, CMC 끔, σ_v 증가 → AEB 여유 증가 | test_ego_estimator |
| GPS 없음 | NO_GPS (기존) | Ego는 GPS 없이, MiniMap은 RADAR | test_gps_hotplug |
| HAT I2C 오류 | ManagedOutput (기존) | 3회 재시도 stop, 재연결 (기존) | test_vehicle |
| 열 throttle | SysMonitor | HUD 경고, PF 속도 상한 축소(설정) | — |
| 잘못된 모델 (N 또는 shape 불일치) | ModelManager 검증 | swap 거부 | test_model_contract |
| 캘리브레이션 무효 (마운트가 중앙 아님) | MountState (기존) | 거리 숨김(기존), AEB와 PF 불가 표시, SAFETY_STOP은 전진 속도 상한 | test_policy_modes |
| 입력 NaN이나 inf | CommandShaper | (0, center) | test_controller_safety |

---

## 8. 기존 코드 → V3 매핑

| 기존 | V3 | 비고 |
|---|---|---|
| `core/Clock.h, DeviceHealth, Json, Log` | 유지 | Backoff, HealthCell 패턴 재사용 |
| `hal/I2cDevice, GpioLine, HalError, RobotHat` | 유지 | — |
| `hal/Bno055` | ADD | `readEuler()` 무변경 |
| `gps/Nmea, GpsService` | 유지 | I4 |
| `devices/Vehicle` | ADD | I7. 기존 test_vehicle 무변경 통과 |
| `devices/DriveService` | 유지 | I6 |
| `devices/ImuService` | ADD | 50 Hz 유지, heading 식 동일 |
| `devices/CameraService` | CHG | 파이프라인 문자열과 출력처(FramePool)만 바뀌고 stall, backoff, V4L2/file/synthetic/none은 유지 |
| `devices/FrameHub` | CHG (facade) | 기존 API 유지 |
| `ai/ModelSpec, InferenceEngine, OrtEngine` | CHG | 계약 I1 유지, OrtStub 유지 |
| `ai/Preprocess` | ADD | 기존 함수를 참조 구현으로 유지 (I2) |
| `ai/PersonDetector, AiService` | CHG | decoder registry와 health 의미 유지 |
| `ai/GroundProjector` | ADD | 기존 `toMeters` 유지, 동치 테스트 (I3) |
| `app/AppConfig, AppCore` | CHG | 기본값 = V2 동작, 순서 보존 (I10) |
| `apps/qt/*` | CHG | 단일 창 유지 (I8) |
| `apps/headless`, `tools/bench` | CHG | 옵션 추가 |
| `tests/*` 7개 | **무변경** | CMake 목록에 신규 테스트만 추가 |

## 9. detector-v2 연구 스펙 → 런타임 매핑

| 연구 산출물 | 런타임 처리 |
|---|---|
| ExportWrapper 출력 계약 (`boxes` xyxy input px, `scores` = sigmoid(cls), 품질 헤드가 있으면 곱함), opset 17, 그래프 내부 decode, 정적 shape | decoder `boxes_scores_xyxy` 그대로, 정적 출력에 IoBinding, N 검증 |
| `preprocess.py` bit-exact (RESEARCH_SPEC §6 원칙) | 참조 경로와 융합 경로 `memcmp` (test_preprocess_fused) |
| 입력 320×240 / 384×288 / 448×336 | LetterboxPlan을 모델에서 자동 생성, frame 좌표를 거쳐 캘리브레이션과 정렬 |
| Phase 2 후보 B d_n@320, D d_n_dw@384, C d_t_p2@384 (LATENCY_MAP 59–60 ms) | 모두 약 16 Hz 수준이며 ModelCard로 등록 |
| KD (p3_kd_B, teacher p1_yolo26n) | 계약이 같으므로 그대로 swap 가능 |
| op_thr (PI_DEPLOY_GUIDE: p2a_B_adamw E1 = 0.27) | ModelCard `op_thr`, 저신뢰 2단계용 `thr_low` |
| foot 오차 지표 (RESEARCH_SPEC §8, FINAL_REPORT foot err 0.026) | 트래커와 EKF의 측정 노이즈 사전값 |
| NMS 0.5, FP32. INT8, XNNPACK, 4번째 스레드, HardSwish는 이득 없음 | 그대로 따른다. intra 3 고정, XNNPACK 기본 off |
| KPI: 추론 ≤ 70 ms, 앱 total ≤ 80 ms (§9) | §3 예산에 반영, Step 3에서 판정 |
| zoo 명명 `rc_v2_<cand>_<W>x<H>_fp32.onnx`, s1_hn2_320 롤백 유지 | ModelManager 레지스트리, I11 |

---

## 10. 테스트 계획 (CTest)

- 기존 7개는 무변경이다.
- 신규 테스트의 레이블: `unit`(하드웨어 없음), `pi`(ORT나 모델 필요. 없으면 **exit 77 = SKIP**, `SKIP_RETURN_CODE`), `stress`.
- 동시성 테스트는 `-DRC_SANITIZE=thread` 빌드로도 돌린다(Pi aarch64 39-bit VA, best-effort).

| 테스트 | 검증 내용 | 경계와 엣지 케이스 | 합격 기준 |
|---|---|---|---|
| **test_spsc_ring** | FIFO, full/empty, wraparound, 2스레드 10⁶개 연속성 | 용량 1·2·N, 정확히 가득 찬 상태 | 순서와 개수 일치, 손실 0 |
| **test_seqlock** | 고속 writer 1 + reader 2, 중복 필드 검증 | 1 s 스트레스 | torn read 0 |
| **test_frame_pool** | 포인터 불변(할당 0), 참조 중 slot 덮어쓰기 금지, latest 의미, starvation 시 드롭, byId hit/miss, close 시 깨우기, 다중 reader 스트레스(slot 패턴 = meta.id) | 슬롯 N−1개 보유, reader 0명 | 불일치 0, starved 카운트 정확 |
| **test_affinity** | 각 CPU에 고정 후 `sched_getcpu` 확인, 잘못된 CPU는 실패 처리, coreMap 파싱 | 단일 CPU 환경 | 실패해도 예외 없이 false |
| **test_preprocess_fused** | 참조 경로와 융합 경로 `memcmp == 0` | src {448×336, 640×480, 1280×720, 333×251} × dst {320×240, 384×288, 448×336} × ROI {full, center, edge}, NEON과 LUT | 전 조합 bit-exact |
| **test_unletterbox_dynamic** | frame→model→frame 왕복, ROI 연쇄, 경계 clamp, 640×480과 448×336 미터 불변 | 화면 가장자리 박스, 0 크기 ROI 거부 | ≤ 1e-3 px, ≤ 1e-4 m |
| **test_model_contract** | N 공식(1580, 2268, 9180, 3094, 6380), ModelCard 파싱과 fallback, decoder NaN/inf/w≤1, 이중 임계값. Pi에서는 실제 ONNX의 I/O shape | 카드 없음, 필드 누락 | 전부 일치. ORT가 없으면 SKIP |
| **test_tracker** | (a) 15 Hz 검출(σ 2 px, 5% 드롭)에서 30 Hz 보간 RMSE (b) 가림 10프레임(카메라 기준과 AI 기준 모두)에서 ID 유지, TTL이 지나면 삭제 (c) 교차하는 두 대상 (d) 저신뢰 2단계 유지 (e) 1회성 FP는 확인되지 않음 (f) foot 지터 감소 (g) 90°/s 회전 CMC | 검출 0개, 1개, 128개, 중복 박스 | RMSE ≤ 1.5 px, ID 스위치 0, 지터 ≥ 50% 감소 |
| **test_ground_ekf** | 1 m/s로 접근하는 합성 대상(5 m→1 m), 해석 Jacobian과 수치 Jacobian, σ가 거리에 따라 증가, ABOVE_HORIZON과 TRUNCATED, ego 보상 coast | 정지 대상, 측면 횡단 | 3 m 이내 거리 오차 ≤ 5%, ṙ 오차 ≤ 0.15 m/s (1 s 후) |
| **test_ego_estimator** | ZUPT 수렴, 명령 모델 계단 응답, GPS 융합, IMU 없음 fallback, 바이어스 추정 | 센서 전부 없음 | ZUPT 0.3 s 이내 \|v\| < 0.05 |
| **test_controller_safety** | AEB(v 0.5/1/2 m/s, TTC, 회랑 밖은 무시), 전진만 차단·후진 허용, 히스테리시스와 키 재입력, PF 출력 범위 [0, cap], r_stop에서 0, 인지 멈춤이나 대상 상실 시 0, 조향 [min, max]와 슬루, anti-windup, NaN 입력 | 포화 10 s 후 해제 | 범위 위반 0 |
| **test_policy_modes** | 전환 가드(PF는 정지 상태에서만), 조작 개입 → MANUAL과 정지, 마운트 비중앙이면 PF 거부, AI Fault면 PF 종료, 데드맨 해제 시 정지 | 빠른 연속 전환 | 상태기계 표 일치 |
| **test_vehicle_autonomy** | `driveAt` lease 만료, `pfc` heartbeat 요구와 타임아웃, owner 중재(stop은 항상 허용), forward inhibit | 기존 API와 섞어 호출 | 기존 test_vehicle과 함께 PASS |

---

## 11. Step 2 작업 패키지 (승인 후 진행 순서)

| WP | 내용 | 완료 조건 |
|---|---|---|
| 0 | 기준선 고정: Pi의 현재 빌드를 `~/rc_car_v2_baseline/`로 복사, `tools/pi_probe` 정리, 작업 브랜치 생성 | 기준선 재측정이 §2와 ±5% 이내로 재현 |
| 1 | `rt/` 기본 구성요소와 테스트 | spsc, seqlock, frame_pool, affinity PASS (+TSAN) |
| 2 | 캡처 Tier A, FramePool producer, FrameHub facade | 기존 7개 PASS, 캡처 CPU ≤ 6%, 할당 0, **색 동등성 확인** |
| 3 | 전처리 융합, OrtEngine(전역 pool, IoBinding, affinity), bench 확장 | fused bit-exact, Pre p95 ≤ 2 ms, Run당 malloc 0, 코어 맵 검증 |
| 4 | ModelCard, ModelManager, v2 레지스트리 항목 | model_contract PASS, swap 공백 ≤ 2×추론, 롤백 동작 |
| 5 | Tracker, CameraMotion | tracker PASS |
| 6 | Bno055/Imu 확장, EgoEstimator, GroundEkf | ground_ekf, ego PASS, heading 출력이 V2와 동일 |
| 7 | Vehicle ADD, Policy, AEB, Gap, PurePursuit, Shaper | controller_safety, policy, vehicle_autonomy PASS + 기존 test_vehicle PASS |
| 8 | AppCore 통합(PFC, 스레드와 코어), headless 상태줄 | test_no_hardware PASS, simulated 30분 무중단 |
| 9 | Qt HUD, 오버레이, MiniMap, 컨트롤 | `--screenshot` 스모크, GUI ≤ 20% |
| 10 | 텔레메트리 CSV, SysMonitor, 녹화 | CSV 스키마 검증, 녹화 파일 재생 |
| 11 | RoiPlanner (플래그) | 왕복 테스트 PASS, 기본 off |

- 모든 WP는 Pi에서 빌드하고 `ctest` 전체가 녹색이어야 한다(Windows 노트북에는 g++ 툴체인이 없다).
- 기능 단위로 끊어서 진행하고, 커밋과 푸시는 요청이 있을 때만 한다. 기능이 큰 경우 커밋 전에 code-reviewer 감사를 거친다.

## 12. Step 3 측정 프로토콜

- 비교 조합:
  1. V2 기준선(8cbfc13, s1_hn2_320)
  2. **V3 + s1_hn2_320**: 같은 모델로 런타임 효과만 비교
  3. V3 + d_n@320 / d_n_dw@384: probe로 지연 측정, 학습 모델이 배포되면 정확도 포함
- 시나리오:
  - (a) headless simulated 5분
  - (b) rc_qt를 VNC 데스크톱에 띄우고 뷰어 접속 상태로 10분. S0 적용 전후 A/B
  - (c) hardware 모드, **바퀴를 띄운 상태**로 모터 부하
  - (d) 바닥 시험(사용자 입회): 줄자 거리 검증 1, 2, 3, 5 m → AEB 저속 시험(부드러운 장애물, 20%→30%) → PERSON_FOLLOW 저속
- 지표:
  - 단계별 p50/p95/max, AI Hz, 카메라 fps와 드롭, E2E
  - 코어별·스레드별 CPU, 온도 곡선, throttled
  - 프레임당 할당
  - 녹화 클립 기준 트랙 ID 스위치와 foot 지터
  - AEB 정지거리, 감속도 a_brake 실측
  - f_x 자기 보정값
- 결과물: `rc_car_v2/docs/V3_BENCH_REPORT.md`. V2 대비 표와 KPI(§3) 판정을 담는다.

## 13. 위험과 대응

| ID | 위험 | 대응 |
|---|---|---|
| R1 | Core0 과부하(UI + VNC + 캡처 + IRQ) | GUI 15 Hz와 캐시, S0 A/B 측정. 데스크톱을 core0에 두면 넘칠 경우 데스크톱은 1–3에 두고 ORT 쪽 영향을 비교해서 고른다 |
| R2 | ORT affinity 해석 차이 | 런타임 `/proc` 검증, tid 차이로 수동 고정하는 fallback |
| R3 | 융합 전처리 bit-exact (NEON과 convertTo의 차이) | 시작 시 자체 검증과 LUT fallback, 테스트로 확인 |
| R4 | **캘리브레이션 물리 불일치** (§2.5) | H는 바꾸지 않는다. 바닥 검증 전에는 AEB와 PF를 바닥에서 쓰지 않는다. 재캘리브레이션 여부는 사용자가 결정 |
| R5 | Tier A 타임스탬프 정밀도 | PTS + 최소 오프셋 추정. 정밀도가 필요하면 Tier B |
| R6 | BNO055 LIA 노이즈와 진동 | 명령 모델과 ZUPT 위주로 추정, σ에 따라 AEB 여유 자동 확대 |
| R7 | duty와 속도 관계 미지(배터리 전압 의존) | Step 3 보정, 보수적 속도 상한 |
| R8 | ttyS0 시리얼 콘솔과 UART GPS 충돌 | S2 승인 시 해결. 그 전에는 USB GPS 권장 |
| R9 | 4코어 연속 부하에서 발열 | SysMonitor, 필요하면 방열판이나 팬 |
| R10 | lock-free 구현 버그 | 단순한 패턴(SPSC, seqlock, refcount CAS), 스트레스와 TSAN |
| R11 | 색 공간 차이(ISP BGR과 videoconvert) | WP2 동등성 확인, 미달이면 NV12 + 자체 변환 경로로 대체(D 파이프라인은 3.0% [측정]) |
| R12 | PF가 엉뚱한 대상을 추종 | ID 잠금, 자동 재잠금 off, 상실 시 정지, 데드맨, 속도 상한 |
| R13 | 범위가 넓음(목표 5개) | 가치가 큰 순서로 WP 배치, ROI는 플래그로 마지막에 |

## 14. 사용자 결정 및 승인 항목

| ID | 결정 | 권고 기본값 | 확정 (2026-12-11) |
|---|---|---|---|
| D1 | PERSON_FOLLOW 데드맨 방식 | **누르고 있는 동안만 동작**(키를 유지해야 함). latch + idle 타임아웃은 옵션 | 확정: 키(`F`) 또는 UI 홀드 버튼을 누르는 동안만 |
| D2 | 자율 속도 상한, 추종 거리, 정지 거리 | 35%, 1.5 m, 0.8 m | 확정: 기본값 유지, 모두 `config.json`에서 수정 가능 |
| D3 | 시스템 변경 S0–S6 (§4.3) | Step 3 직전에 항목별로 다시 묻는다. S2(UART 콘솔 해제)는 강력 권장 | 확정: Step 2 완료 후 Step 3 직전에 항목별 승인 |
| D4 | 캡처 해상도 | 기본 448×336 유지, 640×480은 ROI를 켤 때만 | 확정 |
| D5 | 기본 모델 | 학습된 v2(Phase 2b, KD)를 Pi에 배포하기 전까지는 s1_hn2_320 유지. 배포는 PI_DEPLOY_GUIDE 절차를 따른다 | B를 등록만 함(2026-12-13), 기본은 `s1_hn2_320` 유지 |
| D6 | 바닥 캘리브레이션 검증(줄자) 참여 | AEB와 PF 바닥 시험의 선행 조건 | 하지 않음(Step 3 미실시) |

---

## 부록 A. 설정 스키마 추가안 (모두 선택, 기본값 = V2 동작)

```json
{
  "runtime":  { "pin": true, "io_core": 0, "ai_core": 1, "ort_worker_cores": [2, 3],
                "rt": { "watchdog": 60, "drive": 55, "pfc": 50, "imu": 45, "capture": 40 } },
  "camera":   { "format": "BGR", "pool_slots": 6, "fx_px": 0 },
  "ai":       { "spin": false, "thr_low": 0.10,
                "roi": { "mode": "off", "pattern": [1, 1, 0], "size": [320, 240], "max_full_gap_ms": 150 } },
  "tracker":  { "n_init": 2, "max_age_ms": 700, "iou_high": 0.2, "iou_low": 0.5,
                "new_track_margin": 0.05, "foot_sigma_k": 1.48, "control_fresh_ms": 300 },
  "fusion":   { "imu_rate_hz": 50, "lia_axis": "+x",
                "speed_model": { "deadband_pct": 10, "mps_per_pct": 0.0 },
                "zupt": { "cmd_zero_ms": 300, "gyro_dps": 2.0 }, "gps_speed_min_mps": 0.5 },
  "control":  { "default_policy": "MANUAL", "heartbeat_ms": 250,
                "follow": { "distance_m": 1.5, "stop_distance_m": 0.8, "max_speed_pct": 35,
                            "kp": 20, "kd": 8, "accel_pct_per_s": 40, "hold_to_run": true, "lost_timeout_ms": 500 },
                "aeb":    { "corridor_half_width_m": 0.25, "max_range_m": 4.0, "ttc_s": 1.0,
                            "decel_mps2": 1.5, "t_react_s": 0.2, "margin_m": 0.3, "clear_s": 1.0 },
                "steer":  { "wheelbase_m": 0.0, "gain_deg_per_rad": 57.3, "slew_deg_per_s": 120 } },
  "telemetry": { "csv_hz": 10, "dir": "~/rc_logs", "record_video": false, "video_bitrate": 2000000 }
}
```

> **주의 (알려진 문제 RC-08):** 이 스키마의 `fusion.lia_axis`와 `fusion.imu_rate_hz`를 `config.json`에 넣으면 `imu.forward_axis`(실제 기본 `"+y"`)와 `imu.poll_hz`를 경고 없이 덮어쓴다. 실제 `config.json`처럼 `imu.*`만 쓴다.

`mps_per_pct`와 `wheelbase_m`가 0이면 미보정 상태다. 이 상태에서 PERSON_FOLLOW는 진입을 거부하고 보정 절차를 안내한다.

## 부록 B. 출력 N 계산

`N = Σ_{s∈strides} ceil(W/s)·ceil(H/s)`. 단, stride-2 conv를 거칠 때마다 ceil이 반복 적용된다.
- 320×240, p3–p5: 40·30 + 20·15 + 10·8 = **1580**
- 384×288, p3–p5: 48·36 + 24·18 + 12·9 = **2268**
- 384×288, p2–p5: 96·72 + 1728 + 432 + 108 = **9180**
- 448×336, p3–p5: 56·42 + 28·21 + 14·11 = **3094**
- 320×240, p2–p5: 80·60 + 1580 = **6380** (s1_hn2_320)

## 부록 C. 측정 재현 방법
- 카메라 CPU: `tools/pi_probe/cam_probe.sh`. 파이프라인별 `fpsdisplaysink`와 `/proc/PID/stat` utime+stime 6 s 구간을 쓴다.
- 앱 프로파일: `tools/pi_probe/app_probe.sh`. `BIN`을 바꿔 가며 30 s 실행, 8 s 워밍업 후 15 s 동안 코어별·스레드별 사용률을 잰다.
- 추론: `rc_bench --threads 3 --iters 40 --models <name>` (V3에서는 `--pin --iobinding --alloc-count` 추가).
