# 2026_RC-CAR-PROJECT_UPGRADE 논리 모순 점검

- 날짜: 2026-12-19
- 대상: `Newvvi/2026_RC-CAR-PROJECT_UPGRADE` 로컬 클론 (shallow, 모든 브랜치 fetch)
- 검토한 커밋

| 브랜치 | 커밋 |
|---|---|
| `main` (= `origin/main`) | `498f012` |
| `origin/detector-v2/phase2b-results` | `dd39ac7` |
| `origin/detector-v2/phase3-results` | `e59f80e` |
| `origin/rc-v3/step2-core` | `fb6db21` |

## 범위

- 읽은 것
  - 루트 `README.md`, `SPEC.md`
  - `rc_car_v2/README.md`, `ARCHITECTURE_V3.md`(요약·KPI·코어 맵·안전·테스트·부록 A/B), `HARDWARE_SETUP.md`(숫자 grep), `config/config.json`
  - `rc_car_v2/src`: `app/AppConfig.*`, `app/PfcLoop.h`, `ai/ModelSpec.h`, `ai/ModelCard.cpp`, `hal/RobotHat.*`, `hal/Bno055.*`, `devices/Vehicle.*`, `control/*.h` 기본값, `apps/qt/MainWindow.cpp`(drive 모드), `apps/headless/main.cpp`, `tools/mount_test.cpp`, `CMakeLists.txt`(테스트 등록)
  - `rc-car-person-detection/07_post-project`: detector-v2 `README.md`, `FINAL_REPORT.md`, `PHASE2B_REPORT.md`(숫자 grep), `PHASE3_REPORT.md`, `BASELINES.md`, `PI_DEPLOY_GUIDE.md` §4–5, pi4-model-zoo `README.md` §1–4, `TEACHER_BASELINE.md` §1–3, `manifest.json`
  - `rc_car_cpp/`: `main.cpp`, `PwmController.cpp`, `ServoController.cpp`, `MotorController.cpp`, `Bno055.*`
  - 브랜치: 세 브랜치 모두 `main`의 조상인지, `git diff origin/main...origin/<branch> --stat` 결과
- 건너뛴 것
  - 바이너리(ONNX·이미지), `results/` 원본 덤프, 노트북, `legacy_pi_qt_gps/`(main 문서가 언급한 Bno055/servo 부분만 확인)
  - PHASE1/PHASE2A/RESEARCH_SPEC/LATENCY_MAP/RETRAINING_GUIDE 본문 정독
  - C++ 빌드·`ctest`: 이 환경에 OpenCV가 없어서(`pkg-config opencv4` 실패) 설치 없이 돌릴 수 없어 건너뜀
  - 모델 파일 sha256은 확인함: `config.json`과 `manifest.json`의 sha256이 실제 파일과 모두 일치(문제 없음)

## 브랜치 상태 요약

세 원격 브랜치는 모두 `main`의 조상입니다(`git merge-base --is-ancestor` 성공, `git diff origin/main...origin/<branch> --stat` 결과 0줄). 따라서 "main에는 없고 브랜치에만 있는 파일"은 없습니다. 브랜치 쪽 문제는 오래된 브랜치를 문서가 여전히 작업 위치로 가리키는 것뿐입니다(RC-10).

## 요약 표

| ID | 심각도 | 한 줄 요약 |
|---|---|---|
| RC-01 | 높음 | `SPEC.md` §4는 기본 모델을 TAIL004라고 하지만, `config.json`과 SPEC §16은 `s1_hn2_320`이 기본(active) |
| RC-02 | 높음 | `rc_car_v2/README.md`는 Qt UI가 "hold W/S"라고 하지만, 기본 `ui.drive_mode`는 `latch`(키를 떼도 계속 달림) |
| RC-03 | 중간 | `rc_v2_B_320`은 12-13에 config·manifest에 이미 등록됐는데, FINAL_REPORT·PHASE3·README 여러 곳이 "등록은 승인 뒤"라고 함 |
| RC-04 | 중간 | 루트 README "2026-12-06 TAIL004에서 교체" vs Zoo README·SPEC "S1_HN2는 2026-11-25에 실차 배포" |
| RC-05 | 중간 | V3 런타임(AEB·PERSON_FOLLOW)이 main에 병합됐는데 루트 README·SPEC은 V2(Phase 4 next)만 서술 |
| RC-06 | 중간 | ARCHITECTURE_V3는 PFC 정지 감지를 `pfc` heartbeat 700 ms라고 하지만, 코드·config는 250 ms(`control.heartbeat_ms`) |
| RC-07 | 중간 | `RobotHatConfig` 기본값은 옛 라벨(pan=P0, tilt=P1, 옛 범위)인데, 실측·config는 pan=P1, tilt=P0. sanitize·`rc_mount_test` 폴백이 이 기본값을 씀 |
| RC-08 | 중간 | `fusion.lia_axis`/`fusion.imu_rate_hz`가 `imu.forward_axis`/`imu.poll_hz`를 조용히 덮어씀. ARCH 부록 A는 `lia_axis: "+x"`, 코드·config 기본은 `"+y"` |
| RC-09 | 낮음 | README의 "빠른 테스트" `ctest -L unit -LE stress`는 V2 테스트 7개(레이블 없음)를 빼고, 300 s짜리 `test_model_contract`(unit;pi)는 포함 |
| RC-10 | 낮음 | ARCHITECTURE_V3는 Step 2를 `rc-v3/step2-core`에서 진행한다고 하지만, 그 브랜치(`fb6db21`)는 main에 병합된 수정 `09e71fb`가 빠진 오래된 상태 |
| RC-11 | 낮음 | FINAL_REPORT §2의 2b 후보 C 충족 수 "9 / 12"는 조정된 small R 목표로 센 값, PHASE2B_REPORT §6은 "8 / 12"(원 목표). 기준 차이 표기가 없음 |

심각도별: 높음 2 · 중간 6 · 낮음 3

## 처리 결과 (2026-12-20, 브랜치 `fix/consistency-2026-12-19`)

main `498f012`(리뷰 시점과 같음)에서 모든 "확인 방법"을 다시 실행해 판정했습니다. 11개 모두 **확인됨**이었고, 항목마다 커밋 하나로 고쳤습니다.

| ID | 판정 | 상태 | 커밋 | 비고 |
|---|---|---|---|---|
| RC-01 | 확인됨 | 수정함 | `8a79442` | SPEC §4 기본 모델 = s1_hn2_320, §15에 "§16에서 대체됨" |
| RC-02 | 확인됨 | 수정함 | `0469295` | README: 터미널 hold, Qt 기본 latch |
| RC-03 | 확인됨 | 수정함 | `e515bf2` | 등록 12-13 `0135cd4`, 전환은 실차 확인 뒤. FINAL §8 라이브 칸은 그대로 빈칸 |
| RC-04 | 확인됨 | 수정함 | `6828019` | 루트 README: 11-25 INT8 실차 배포 / 12-06 rc_car_v2 기본 FP32 확정 |
| RC-05 | 확인됨 | 수정함 | `f95b468` | 루트 README·SPEC 머리말에 V3 병합(`13d4b62`)·HARDWARE_SETUP |
| RC-06 | 확인됨 | 수정함 | `e6e7c3a` | 근거: 구현·config의 250 ms(`fb6db21`, Pi에서 테스트 통과). 문서를 코드에 맞춤 |
| RC-07 | 확인됨 | 수정함 (실기 확인 필요) | `75fcb52` | 코드 기본값을 SPEC §12 실측으로, tilt 채널 충돌 복구 수정, test_mount에 충돌 사례 추가. 이 PC에 컴파일러·OpenCV가 없어 빌드·ctest 미실행 → Pi에서 `ctest`와 config 없이 `rc_mount_test` 확인 필요 |
| RC-08 | 확인됨 | 수정함 | `e6897d2` | `fusion.imu_rate_hz`·`fusion.lia_axis` 읽기 제거, `imu.*`만 사용. config.json에 두 키가 없어 동작 변화 없음. 빌드 미실행(위와 같은 이유) |
| RC-09 | 확인됨 | 수정함 | `7240d49` | README 명령 `-LE "stress\|pi"`. CMakeLists는 그대로 |
| RC-10 | 확인됨 | 수정함 (일부 보류) | `d0936dc` | ARCH 머리말만 수정. 원격 브랜치 3개 정리(삭제)는 푸시가 필요해 사용자 판단으로 보류 |
| RC-11 | 확인됨 | 수정함 | `2fc307f` | 충족 칸에 "(조정 목표 기준, 원 목표 C 8 / 12)" |

### "확인 필요" 조사 결과 (수정하지 않음)

1. 저장소의 `rc_car_cpp`에는 LIA 적분 속도 추정이 있고, Pi 스냅샷 `legacy_pi_qt_gps/current_2026-11-25/rc_car_cpp/main.cpp`에는 없습니다(`speed`는 속도 설정값뿐). "현재 코드 = Pi 배포본"이면 ARCH:35는 맞고, 표현만 다듬을 여지가 있습니다. **보류**: 문구 판단 필요.
2. `rc_car_cpp` MODE_IMU(0x08)·yaw 부호 +1 vs `rc_car_v2` NDOF(0x0C)·`yaw_rate_sign -1`. 원본에 부호 규약이 없어 저장소만으로 판단할 수 없습니다. **보류: 실기 확인 필요**(받침대 회전 시험).
3. PHASE2B §6 제목이 "seed 1개"라서 "seed 1"은 "seed 1개"의 뜻으로 보입니다. 모순 아님, 표기만 모호.
4. 765장 동일 표본에서는 cv2 방식이 +0.003 높고, E1 1,531장(원본 해상도·표본 차이)에서는 낮습니다. "측정 방식"에 표본·해상도를 포함한 뜻이면 맞습니다. 문장 다듬기만 필요.
5. 59.8 ms는 12-12, 59.3 ms는 12-13 측정(PHASE3:167). 측정일 표기가 있어 모순 아님.

---

## RC-01 · 높음 · SPEC §4 기본 모델 = TAIL004 vs 실제 기본 = s1_hn2_320

- 위치 (main `498f012`)
  - `SPEC.md:42` — "Default model: **TAIL004** (`person_detector_tail004_int8.onnx`, input … [1,3,336,448] …)"
  - `SPEC.md:43` — "Registry keeps `s1_hn2_320` (currently deployed) for A/B."
  - `SPEC.md:132` (§15) — "**Applied**: `ai.active_model = r46_fp32_reference`"
  - `SPEC.md:139` (§16) — "**Applied**: `ai.active_model = s1_hn2_320` (zoo FP32 file …)", "The old `s1_hn2_320` INT8 entry … is replaced by the FP32 zoo file."
  - `rc_car_v2/config/config.json:73` — `"active_model": "s1_hn2_320"`, `:97` note "DEFAULT (Phase 3 model zoo 2026-12-06)"
- 어긋나는 점: 설계 문서의 AI 파이프라인 절(§4)은 아직 TAIL004(448×336 INT8)를 기본으로, `s1_hn2_320`을 A/B용 보조 항목으로 적고 있습니다. 같은 문서 §16과 실제 config는 `s1_hn2_320`(320×240 FP32, conf 0.30)이 기본입니다. §15에는 그 사이 단계(r46 적용)도 "Applied"로 남아 있어, §4·§15·§16 세 곳이 서로 다른 기본 모델을 말합니다.
- 왜 문제인지: 루트 README가 "설계는 SPEC.md"라고 안내하므로, 시연이나 채점에서 SPEC §4를 먼저 읽으면 입력 크기(448×336 vs 320×240), 형식(INT8 vs FP32), 지연(≈160 ms vs ≈75 ms)을 모두 잘못 이해합니다.
- 고칠 방향: §4를 현재 기본(`s1_hn2_320`, 320×240 FP32, conf 0.30)과 후보(`rc_v2_B_320`)로 바꾸고, §15의 "Applied"는 "§16에서 대체됨"으로 표시.
- 확인 방법: `sed -n 40,45p SPEC.md; sed -n 130,140p SPEC.md; grep -n active_model rc_car_v2/config/config.json`

## RC-02 · 높음 · README "Qt UI도 hold W/S" vs 기본 latch 모드

- 위치 (main)
  - `rc_car_v2/README.md:22` — "Keys (terminal; the Qt UI uses the same keys, hold W/S): `W/S` or arrows drive (hold) …"
  - `rc_car_v2/config/config.json:172` — `"drive_mode": "latch"`
  - `rc_car_v2/src/app/AppConfig.h:31` — `bool latchDrive = true; // W/S toggles a continuous run until Space/STOP`
  - `rc_car_v2/src/app/AppConfig.cpp:205` — `c.ui.latchDrive = ui["drive_mode"].str() != "hold";` (키가 없어도 latch)
  - `rc_car_v2/apps/qt/MainWindow.cpp:398,457` — latch면 W/S가 토글, 키 release 무시
  - `SPEC.md:94` (§11) — "Driving (default `ui.drive_mode: "latch"`): W/S … toggles a continuous run until Space/STOP"
- 어긋나는 점: README는 Qt UI도 "누르고 있는 동안만" 달린다고 하지만, 실제 기본값은 latch라서 W를 한 번 누르면 Space/STOP(또는 15 s 무입력 idle stop)까지 계속 달립니다. 터미널(`rc_headless`)만 hold 방식입니다(`apps/headless/main.cpp:3`).
- 왜 문제인지: 안전과 직결됩니다. README대로 "손을 떼면 선다"고 믿고 Qt UI로 시연하면 차가 멈추지 않습니다.
- 고칠 방향: README 키 설명을 "터미널 = hold, Qt UI = 기본 latch(Space/STOP으로 정지, `ui.drive_mode: "hold"`로 변경 가능)"로 나눠 적기.
- 확인 방법: `sed -n 22p rc_car_v2/README.md; grep -n drive_mode rc_car_v2/config/config.json rc_car_v2/src/app/AppConfig.cpp; sed -n 395,403p rc_car_v2/apps/qt/MainWindow.cpp`

## RC-03 · 중간 · rc_v2_B_320은 이미 등록됨 vs 문서들은 "등록 승인 대기"

- 위치
  - 등록된 쪽 (main, 커밋 `0135cd4` 2026-12-13 14:52): `rc_car_v2/config/config.json:105-113` (`rc_v2_B_320`, sha256, conf 0.25, note "Registered 2026-12-13, NOT active yet"), `07_post-project/2026-12-06_pi4-model-zoo/manifest.json:162-165` (rank 6, "Registered 2026-12-13"), `models/rc_v2_B_320x240_fp32.onnx`
  - 미등록이라고 하는 쪽
    - `07_post-project/2026-12-08_detector-v2-research/FINAL_REPORT.md:156` — "이름은 `rc_v2_B_320`(예정)입니다. 등록과 `active_model` 전환은 사용자 승인 뒤에 하며, 날짜는 `__`입니다."
    - `FINAL_REPORT.md:3` — "차 등록과 전환(§9)은 빈칸(`__`)으로 두었습니다."
    - `PHASE3_REPORT.md:182-187` — "배포 …: 모두 사용자 승인 뒤에 합니다. zoo에 … 등록 … config에 `rc_v2_B_320`(conf 0.25)을 추가"
    - `2026-12-08_detector-v2-research/README.md:15,30` — "차 등록·전환은 사용자 승인 뒤", "차 등록·전환만 빈칸"
    - 루트 `README.md:10` — "차 등록·전환은 승인 대기"
- 어긋나는 점: 등록(zoo·manifest·config 추가)은 끝났고 남은 것은 라이브 확인과 `active_model` 전환뿐인데, 보고서와 README는 등록 자체가 아직이라고 적습니다. `PI_DEPLOY_GUIDE.md` §5-6("FINAL_REPORT §8·§9를 채우고 커밋")도 수행되지 않았습니다.
- 왜 문제인지: 배포 단계가 어디까지 왔는지를 문서마다 다르게 말합니다. 다음 작업자가 등록을 중복하거나, 반대로 이미 등록된 모델을 미검증으로 오해할 수 있습니다.
- 고칠 방향: FINAL_REPORT §9의 `__` 칸을 "등록 2026-12-13 (`0135cd4`), 전환 대기"로 채우고, PHASE3 §8·연구 README·루트 README의 문구를 "등록 완료, 전환은 라이브 확인 뒤"로 통일.
- 확인 방법: `git show --stat 0135cd4; grep -n "rc_v2_B_320" rc_car_v2/config/config.json; grep -n "등록" README.md rc-car-person-detection/07_post-project/2026-12-08_detector-v2-research/{FINAL_REPORT,PHASE3_REPORT,README}.md`

## RC-04 · 중간 · "2026-12-06 TAIL004에서 교체" vs "S1_HN2는 11-25에 실차 배포"

- 위치 (main)
  - 루트 `README.md:9` — "RC카 탑재 모델 | `S1_HN2 320×240 FP32` … · 2026-12-06 TAIL004에서 교체"
  - `rc-car-person-detection/README.md:13` — "2026-12-06 갱신: … RC카 탑재 모델을 `S1_HN2 320×240 FP32`로 바꿨습니다"
  - 반대쪽
    - `07_post-project/2026-12-06_pi4-model-zoo/README.md:27` — S1_HN2 계열은 "2026-11-25에 실차 배포해 동작을 확인한 계열"
    - `SPEC.md:81` — "`s1_hn2_320 (deployed 11-25)`", `SPEC.md:120` — "The Pi also has `S1_HN2_U8_E7_320_Q3Q4_INT8.onnx` from the 11-25 deployment."
- 어긋나는 점: 차에서 실제로 돌던 모델은 11-25부터 S1_HN2(INT8 Q3Q4)였고, 12-06에 바뀐 것은 rc_car_v2 기본 설정(TAIL004 → r46 → S1_HN2 FP32)과 INT8 → FP32 파일입니다. 루트 README는 12-06에 차 모델이 TAIL004에서 S1_HN2로 바뀐 것처럼 적습니다.
- 왜 문제인지: "언제 어떤 모델이 차에 있었는지"는 회고·비교의 기준선입니다. TAIL004 실차 기간이 실제보다 길게 읽힙니다.
- 고칠 방향: 루트 README를 "11-25 S1_HN2 INT8 실차 배포 → 12-06 rc_car_v2 기본을 S1_HN2 FP32(zoo)로 확정"처럼 두 사건으로 나눠 쓰기.
- 확인 방법: `sed -n 9p README.md; sed -n 27p rc-car-person-detection/07_post-project/2026-12-06_pi4-model-zoo/README.md; sed -n 81p SPEC.md; sed -n 120p SPEC.md`

## RC-05 · 중간 · V3 런타임 병합이 루트 README·SPEC에 반영되지 않음

- 위치 (main)
  - 병합: 커밋 `13d4b62` "merge: V3 runtime core (rc-v3/step2-core) into main" (이후 `0042ca6`, `f259ede`, `498f012`)
  - `rc_car_v2/README.md:35-48` — V3: 정책 `SAFETY_STOP`(AEB), `PERSON_FOLLOW`(모터를 직접 구동), 코어 고정, 텔레메트리
  - 루트 `README.md:5,11,22,31` — "지금 상태 (2026-12-13)", 런타임은 "하드웨어 독립 C++ 런타임 + Qt UI ([`SPEC.md`])", 최근 기록의 런타임 항목은 12-06 V2(Phase 1~3)까지
  - `SPEC.md:3` — "Status: Phase 1 + Phase 2 + Phase 3 done 2026-12-06 · Phase 4 (deploy) next"; SPEC 어디에도 V3·`ARCHITECTURE_V3.md` 언급 없음
- 어긋나는 점: main 코드는 이미 자율 제동·추종 기능과 50 Hz PFC 루프를 포함하는데, 루트 README와 "설계 문서"로 안내되는 SPEC은 V2 상태(수동 조종 + Phase 4 대기)만 말합니다. `HARDWARE_SETUP.md`(12-14 이후 추가)도 루트 README 최근 기록에 없습니다.
- 왜 문제인지: 저장소 첫 화면만 보는 사람(채점자 포함)은 자율 기능의 존재와 그 전제(미보정 시 PERSON_FOLLOW 거부, 바닥 검증 전 AEB 미사용)를 알 수 없습니다.
- 고칠 방향: 루트 README "지금 상태"·"최근 기록"에 V3 병합과 HARDWARE_SETUP을 추가하고, SPEC 머리말에 "V3 설계는 `rc_car_v2/ARCHITECTURE_V3.md`" 한 줄과 현재 단계 표시.
- 확인 방법: `git log --oneline -6 origin/main; sed -n 3p SPEC.md; grep -n "V3\|ARCHITECTURE_V3" SPEC.md README.md` (SPEC·루트 README에서 0건)

## RC-06 · 중간 · PFC 정지 감지: 문서 700 ms vs 코드 250 ms

- 위치 (main)
  - `rc_car_v2/ARCHITECTURE_V3.md:732` — "PFC가 멈추면 heartbeat 700 ms와 `driveAt` lease 600 ms 가운데 먼저 끝나는 쪽이 차를 세운다."
  - `rc_car_v2/ARCHITECTURE_V3.md:832` (§7 장애 매트릭스) — "PFC 정지 | `pfc` heartbeat 700 ms, lease 600 ms"
  - 코드: `rc_car_v2/src/app/PfcLoop.h:55` — `int heartbeatTimeoutMs = 250; // "pfc" beat, required outside MANUAL`; `src/app/PfcLoop.cpp:260` — `vehicle_.requireHeartbeat("pfc", needBeat, cfg_.heartbeatTimeoutMs);`
  - config: `rc_car_v2/config/config.json:209` — `"heartbeat_ms": 250`; `AppConfig.cpp`의 `control.heartbeat_ms` 범위 60–2000, 기본 250
- 어긋나는 점: 문서의 안전 설계표는 `pfc` heartbeat 타임아웃을 700 ms(UI heartbeat와 같은 값)로 적지만, 구현은 별도 키 `control.heartbeat_ms` = 250 ms를 씁니다. 부록 A 스키마에도 `control.heartbeat_ms`가 없습니다.
- 왜 문제인지: 코드 쪽이 더 엄격해서 지금 동작이 위험하지는 않지만, 안전 매트릭스가 실제 정지 시간을 잘못 적고 있어 시험 판정(예: "PFC를 멈추면 0.7 s 안에 정지")이 문서와 달라집니다.
- 고칠 방향: ARCH §6.3·§7과 부록 A에 `control.heartbeat_ms`(기본 250 ms)를 적고, 700 ms는 UI heartbeat에만 남기기.
- 확인 방법: `sed -n 732p rc_car_v2/ARCHITECTURE_V3.md; sed -n 832p rc_car_v2/ARCHITECTURE_V3.md; grep -n heartbeatTimeoutMs rc_car_v2/src/app/PfcLoop.h rc_car_v2/src/app/PfcLoop.cpp; grep -n heartbeat_ms rc_car_v2/config/config.json`

## RC-07 · 중간 · 카메라 마운트 기본값이 실측 채널 매핑과 반대

- 위치 (main)
  - `rc_car_v2/src/hal/RobotHat.h:28-36` — `int panChannel = 0, tiltChannel = 1;`, `panMin = -90, panMax = 20, panCenter = -80`, `tiltMin = -35, tiltMax = 65, tiltCenter = 0`; 같은 블록의 부호 주석은 "bench 2026-12-06: larger P1 = left, larger P0 = down"
  - 실측·config: `SPEC.md:102` — "**P1 = PAN, P0 = TILT. Front = -80 on BOTH channels** … P1 above about -35 hits the mechanical stop"; `config.json:48-51` — `pan_channel 1`, `tilt_channel 0`, pan -90..-35, tilt -90..-30, 둘 다 center -80
  - 폴백 경로: `rc_car_v2/src/app/AppConfig.cpp:364-367` — 범위가 뒤집히거나 채널이 잘못되면 `RobotHatConfig` 기본값으로 되돌림; `rc_car_v2/tools/mount_test.cpp:58` — config 로드 실패 시 "(defaults)"로 그대로 하드웨어를 구동
  - 원본 드라이버: `rc_car_cpp/main.cpp:24-30,76-77` — `cameraPan = P0_CENTER(-80)`, `cameraTilt = P1_CENTER(0)`, P1 범위 -35..65 (SPEC §12가 틀렸다고 밝힌 옛 라벨)
- 어긋나는 점: 코드 기본값은 옛 라벨(P0=pan, P1=tilt, P1 중심 0, P1 범위 -35..65)을 따르고, 부호 기본값만 실측을 따릅니다. 실측으로는 P1이 pan이며 -35 위는 기계적 한계라서, 기본 "tilt" 범위 -35..65 전체가 pan 서보의 한계 밖입니다.
  - 추가로 `AppConfig.cpp:367`은 `tiltChannel == panChannel`일 때 기본값 1로 되돌리는데, config의 pan이 1이면 되돌린 값도 1이라 충돌이 풀리지 않습니다.
- 왜 문제인지: 정상 config에서는 덮어써지므로 지금은 동작하지만, config의 `mount` 항목이 빠지거나 잘못되거나 `rc_mount_test`가 config를 못 읽으면 엉뚱한 서보를 한계 밖으로 움직입니다.
- 고칠 방향: `RobotHatConfig` 기본값을 실측(pan=1, tilt=0, 둘 다 center -80, config와 같은 범위)으로 맞추고, 채널 충돌 폴백이 pan과 다른 채널을 고르게 하기. `rc_car_cpp/main.cpp` 라벨은 원본 보존 대상이면 README에 "P0/P1 라벨은 실측과 반대" 주석만.
- 확인 방법: `sed -n 28,36p rc_car_v2/src/hal/RobotHat.h; sed -n 46,53p rc_car_v2/config/config.json; sed -n 102p SPEC.md; sed -n 360,368p rc_car_v2/src/app/AppConfig.cpp; sed -n 55,60p rc_car_v2/tools/mount_test.cpp`

## RC-08 · 중간 · IMU 축 설정 키가 두 개이고 문서 기본값이 다름

- 위치 (main)
  - `rc_car_v2/src/app/AppConfig.cpp:244-245` — `imu.yaw_rate_sign`, `imu.forward_axis` 읽음
  - `rc_car_v2/src/app/AppConfig.cpp:260-261` — 이어서 `c.imu.pollHz = fu["imu_rate_hz"]…`, `c.imu.forwardAxis = fu["lia_axis"].str(c.imu.forwardAxis);` (있으면 `imu.*`를 덮어씀)
  - `rc_car_v2/config/config.json:28-31` — `"forward_axis": "+y"` ("Check both on a stand before using PERSON_FOLLOW"), `fusion`에는 두 키 없음
  - `rc_car_v2/src/devices/ImuService.h:26` — 코드 기본 `forwardAxis = "+y"`
  - `rc_car_v2/ARCHITECTURE_V3.md:989` (부록 A) — `"fusion": { "imu_rate_hz": 50, "lia_axis": "+x", …`
- 어긋나는 점: 같은 설정(전방 축, IMU 주기)을 `imu.*`와 `fusion.*` 두 곳에서 읽고 뒤의 것이 이깁니다. 설계 문서 스키마는 `fusion.lia_axis`의 기본을 `+x`로 적지만, 코드·config 기본은 `+y`입니다.
- 왜 문제인지: 부록 A를 따라 `fusion` 블록을 넣으면 config의 `imu.forward_axis: "+y"`가 경고 없이 `+x`로 바뀌어 EgoEstimator 속도 추정과 PERSON_FOLLOW·AEB의 속도 입력이 틀어집니다.
- 고칠 방향: 키를 하나로 정리(예: `imu.forward_axis`만 사용, `fusion.lia_axis`는 제거 또는 충돌 시 경고)하고 부록 A 기본값을 `+y`로 수정.
- 확인 방법: `sed -n 243,262p rc_car_v2/src/app/AppConfig.cpp; sed -n 985,992p rc_car_v2/ARCHITECTURE_V3.md; grep -n forward_axis rc_car_v2/config/config.json rc_car_v2/src/devices/ImuService.h`

## RC-09 · 낮음 · "빠른 테스트" 명령이 V2 테스트를 빼고 느린 테스트를 넣음

- 위치 (main)
  - `rc_car_v2/README.md:48` — "`ctest --test-dir build -L unit -LE stress` is the quick run"
  - `rc_car_v2/CMakeLists.txt:146-151` — V2 테스트 7개(`test_json … test_mount`)는 레이블 없음
  - `rc_car_v2/CMakeLists.txt:169` — `test_model_contract`는 `LABELS "unit;pi" TIMEOUT 300` ("loads every configured model")
  - `rc_car_v2/ARCHITECTURE_V3.md:885` — "기존 7개는 무변경"
- 어긋나는 점: `-L unit`은 레이블이 없는 V2 테스트 7개(차량 lease·watchdog를 보는 `test_vehicle` 포함)를 제외하고, 모든 모델을 로드하는 `test_model_contract`는 포함합니다. "quick run"이라는 설명과 실제 선택이 맞지 않습니다.
- 왜 문제인지: 빠른 확인만 돌리면 V2 안전 테스트가 빠진 채 녹색이 나옵니다.
- 고칠 방향: V2 테스트에 `unit` 레이블을 붙이거나, README 명령을 `-LE "stress|pi"`처럼 바꾸기.
- 확인 방법: `sed -n 144,175p rc_car_v2/CMakeLists.txt; sed -n 48p rc_car_v2/README.md`

## RC-10 · 낮음 · 작업 브랜치로 안내된 rc-v3/step2-core가 오래됨

- 위치
  - `rc_car_v2/ARCHITECTURE_V3.md:3` (main) — "Step 2 구현은 브랜치 `rc-v3/step2-core`에서 진행한다."
  - `origin/rc-v3/step2-core` = `fb6db21`. main의 병합 `13d4b62`에는 그 다음 커밋 `09e71fb` "fix(rc_car_v2): keep camera library threads at SCHED_OTHER"가 들어 있음
  - `origin/detector-v2/phase3-results` = `e59f80e`, `phase2b-results` = `dd39ac7`: 둘 다 main의 조상, `0135cd4`(모델 등록) 이전 상태
- 어긋나는 점: 문서가 가리키는 브랜치를 체크아웃하면 RT 우선순위 수정(카메라 라이브러리 스레드가 FIFO 40을 상속하던 문제)이 빠진 코드를 받습니다. 세 브랜치 모두 main과의 차이는 0이라 남겨 둘 이유도 문서에 없습니다.
- 왜 문제인지: 실수로 옛 브랜치에서 빌드·시험할 위험. 기능 차이는 작음.
- 고칠 방향: ARCH 머리말을 "Step 2는 `13d4b62`로 main에 병합"으로 바꾸고, 원격 브랜치는 정리하거나 README에 "병합 완료" 표시.
- 확인 방법: `git merge-base --is-ancestor origin/rc-v3/step2-core origin/main && echo merged; git log --oneline origin/rc-v3/step2-core..origin/main -- rc_car_v2/src/devices/CameraService.cpp`

## RC-11 · 낮음 · 2b 후보 KPI 충족 수 9/12 vs 8/12

- 위치 (main)
  - `07_post-project/2026-12-08_detector-v2-research/FINAL_REPORT.md:23,32` — 2b 후보 C의 E1 small R "0.375 ✓", 충족 "9 / 12 · 6 / 12 (dev)"
  - `PHASE2B_REPORT.md:179,188` — 같은 C의 small R 0.375 (목표 ≥ 0.45, ✓ 없음), 충족 "**8 / 12**"
- 어긋나는 점: FINAL_REPORT는 12-13에 조정한 small R 목표(≥ 0.32)를 2b 후보 열에도 소급 적용해 C를 9/12로 셉니다. 최종 B에 대해서는 원 목표 기준(9/12)을 따로 적었지만(`FINAL_REPORT.md:34`), 2b 열에는 그런 표시가 없습니다.
- 왜 문제인지: 같은 모델의 KPI 충족 수가 보고서마다 다르게 보입니다.
- 고칠 방향: FINAL_REPORT §2의 2b 열 충족 수 옆에 "(조정 목표 기준, 원 목표 8 / 12)"를 덧붙이기.
- 확인 방법: `sed -n 18,34p rc-car-person-detection/07_post-project/2026-12-08_detector-v2-research/FINAL_REPORT.md; sed -n 170,188p rc-car-person-detection/07_post-project/2026-12-08_detector-v2-research/PHASE2B_REPORT.md`

---

## 확인 필요 (근거가 불충분하거나 해석에 따라 다름)

1. **"BNO055 속도 추정은 현재 코드에 없다"**: `rc_car_v2/ARCHITECTURE_V3.md:35`는 "현재 코드는 Euler·CALIB만 읽고 속도 추정은 V3에서 처음 설계"라고 합니다. 그런데 이 저장소의 `rc_car_cpp/Bno055.cpp:53-85`(`Bno055::update`)와 `rc_car_cpp/main.cpp:98-105`(`speedEstimator`)에는 LIA 적분 속도 추정이 이미 있습니다. `legacy_pi_qt_gps/current_2026-11-25`와 `opt_v2`의 Bno055는 Euler만 읽으므로 "현재 코드"가 Pi 배포본을 뜻한다면 맞는 말입니다. "처음 설계" 표현만 다듬을지 판단 필요.
2. **`rc_car_cpp` IMU 모드와 yaw 부호**: `rc_car_cpp/Bno055.h:55`는 `MODE_IMU = 0x08`(자력계 없음), `main.cpp:44`는 yaw 부호 +1입니다. `rc_car_v2`는 NDOF(0x0C)와 `imu.yaw_rate_sign: -1`("+ = 오른쪽 회전")입니다. 원본 코드의 부호 규약이 정의돼 있지 않아 모순인지 판단 불가. 핀(23/24), 모터 채널(13/12), 조향 채널(2), PWM 타이머(0: 351/4095, 3: 847/849), 서보 펄스(500–2500 µs, 4095/20000)는 두 코드가 일치합니다.
3. **FINAL_REPORT §2 열 제목 "2b 후보 C / B (seed 1, KD 전)"**: `PHASE3_REPORT.md:48`은 "p2b는 seed 0만 있습니다"라고 합니다. "seed 1"이 "seed 1개"라는 뜻이면 모순이 아닙니다(PHASE2B §6 제목은 "seed 1개").
4. **BASELINES 해석 문장**: `BASELINES.md:11`은 같은 765장에서 cv2+clamp 방식이 PIL 방식보다 +0.003 높다고 하고, `:39`는 E1 0.254와 Zoo 0.267의 차이를 "측정 방식 차이"라고 설명합니다. 원본 해상도(`:12`)와 표본(765 vs 1,531)까지 "측정 방식"에 포함한 뜻이면 맞지만, 문장만 보면 방향이 반대로 읽힙니다.
5. **PHASE3 §2 C의 Pi 지연 59.8 ms vs FINAL §7·§8 59.3 ms**: 표 제목에 12-12 / 12-13 측정일이 적혀 있어 모순은 아니지만, C 평균 행에 12-12 값을 쓴 것은 B 평균(58.2) 쪽과 함께 판정 당시 값임을 한 번 더 표시하면 좋음.

## 문제 없음으로 확인한 것 (참고)

- FINAL_REPORT §2 KPI 표의 S1_HN2 1/12, 2b C 9/12(조정 목표)·B 6/12, yolo26n_relu 11/12, 최종 B 10/12: 표 값으로 다시 세어 일치.
- PHASE3 §5 운영 임계값: 0.259 → 0.05 단위 반올림 0.25, S1_HN2 @0.30 대비 재현율 +0.125·근접 +0.156·정밀도 −0.044, @0.30 정밀도 +0.052·재현율 +0.062 모두 표와 일치.
- Pi 4 FPS(13.6/17.1/16.9)와 p50의 역수, "15.1 ms 빠름"(73.7 → 58.6), "70 ms까지 11.4 ms" 일치.
- `config.json` `rc_v2_B_320` 메모(E1 0.325, E3 0.259, T 0.318)는 배포 seed `p3_kd_B_s1` 값과 일치. conf 0.25는 FINAL §9와 일치.
- 모델 카드 경로: zoo `manifest.json`에 `op_thr`가 없어 config의 `conf`가 그대로 운영 임계값이 됨(`ModelCard.cpp:107`).
- 선생님 모델 비교(mAP 2.8배, 1.8배 빠름, 1/9 크기): Zoo README §1-1, TEACHER_BASELINE §1, 루트 README가 서로 일치.
- V3 기본값(추종 1.5 m / 정지 0.8 m / 35 %, AEB 파라미터, 트래커 파라미터, 데드맨 400 ms, 코어 배치): config, 코드 기본값, `rc_car_v2/README.md`가 일치.
