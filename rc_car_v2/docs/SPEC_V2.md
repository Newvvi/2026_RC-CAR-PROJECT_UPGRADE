# SPEC — RC Car v2 (rc_car_v2/)

> **읽는 법 (2026-12-24 정리):** V2 런타임의 설계(§1~§8)와 단계별 측정·적용 기록(§9~§16)입니다. 기록은 날짜순이라 앞 절의 "Applied"가 뒤 절에서 바뀌기도 합니다. **최종 기본 모델은 §16의 `s1_hn2_320`** 입니다. 프로젝트는 Phase 3와 V3 코어 병합까지 하고 마무리했으며, **Phase 4(systemd·설치 스크립트)는 진행하지 않았습니다.** 처음 보는 분은 [`../README.md`](../README.md)부터 보세요.

Status: Phase 1 (core) + Phase 2 (Qt UI) + Phase 3 (AI model selection) done 2026-12-06 · Phase 4 (deploy) not started, project closed 2026-12-24 · Target: Raspberry Pi 4B (aarch64, Debian 13, g++ 14, OpenCV 4.10, CMake 3.31)
V3 (2026-12-13): the V3 runtime core (AEB `SAFETY_STOP`, `PERSON_FOLLOW`, 50 Hz PFC loop, core pinning) is merged into main (`8e646e6`); its design is [`ARCHITECTURE_V3.md`](ARCHITECTURE_V3.md), hardware bring-up [`HARDWARE_SETUP.md`](HARDWARE_SETUP.md). Verified with `--drive simulated` only; Step 3 (on-floor tests) was not carried out. This SPEC covers V2.
Base architecture: `legacy/personal_opt_v2_2026-11-09` · Calibration data from `legacy/team_deployed_2026-11-25`

## 1. Goals
| # | Goal | Acceptance |
|---|---|---|
| G1 | Hardware independence (Plug & Play) | Any of GPS / IMU / motor board / camera absent at start or lost at runtime → process keeps running, device shows `ABSENT`/`FAULT`, reconnects automatically when it comes back. No `throw` escapes a device layer. |
| G2 | Hardware GPS with hot-plug | No GPS → `NO_GPS`, everything else works. Plugging a USB/UART GPS (`/dev/ttyACM*`, `/dev/ttyUSB*`, `/dev/serial0`) is detected without rebuild/restart; baud auto-detected. Phone TCP GPS is removed. |
| G3 | Native Qt6 Widgets UI (Phase 2) | One `QMainWindow`: camera + AI overlay, minimap/GPS panel, status lamps (GPS/IMU/MOTOR/CAMERA/AI), speed/steer gauges + buttons. Usable over VNC. |
| G4 | Swappable AI pipeline | Model path, input size, letterbox, color order, thresholds, threads in `config.json`. Model swap = edit config (no rebuild). Bench tool for A/B. |
| G5 | Safety | Ctrl+C/SIGTERM/SIGHUP → motors stop. Drive lease 600 ms + 700 ms control-loop watchdog. Motor board reconnect always starts at speed 0. Driving blocked while motor board is not `OK`. |

Non-goals (V2; braking and person following came later with V3): autonomous driving, RTK, UBX/vendor GPS configuration, multi-camera.

## 2. Device model
```
enum class DeviceStatus { Disabled, Absent, Ok, Fault };
struct DeviceHealth { status, detail, endpoint, since, reconnects };
```
- `Disabled`: turned off in config. `Absent`: probe found nothing (no node / I2C NACK / no NMEA). `Ok`: working. `Fault`: was present but errors (bad CHIP_ID, read errors, stalled stream).
- Every device runs in its own **service thread** with a probe → run → drop → backoff (1 s → 10 s) loop. Public API is thread-safe and never throws.
- GPS label for UI: `NO_GPS` (Absent) · `NO_FIX` (Ok, no fix) · `FIX` (Ok, RMC=A) · `FAULT` · `DISABLED`.

| Service | Probe | Runtime loss detection | Notes |
|---|---|---|---|
| `GpsService` | Glob candidates; open read-only `O_NONBLOCK`; for each baud in `[9600, 38400, 115200]` wait ≤1.2 s for a checksum-valid NMEA sentence | read error / node gone / no valid sentence for 3 s | Never writes to the port. Failed candidates cooled down 10 s. Jump filter (25 m/s) kept from opt_v2. |
| `ImuService` | open `/dev/i2c-1`, read CHIP_ID @0x28 == 0xA0, set NDOF | 5 consecutive read errors | 50 Hz polling. ENOENT/ENXIO/EREMOTEIO/EIO on probe → Absent, wrong ID → Fault. |
| `DriveService` (`ManagedRobotHat`) | I2C write timers @0x14 + request GPIO 23/24 | write error, 1 Hz keep-alive write of current steering | Wrapped by `VehicleController` (lease + watchdog). Absent → vehicle blocked. |
| `CameraService` | GStreamer `libcamerasrc` → V4L2 fallback; also `synthetic`, `file:`, `none` | read failures / no frame for 1.5 s | Publishes to `FrameHub` (latest-only). Stalled thread is reported as Fault; shutdown never blocks > 2 s. |
| `AiService` | model file exists + ORT session loads | 10 consecutive inference errors | Retries load every 5 s (copying the model later works). Built without ORT → `Absent` ("runtime not built"). |

`AppCore` owns all services, exposes `snapshot()` (one struct for any UI) and commands (`drive`, `stop`, `steer`, `speed`). Vehicle is blocked when drive ≠ Ok or camera stalled (configurable).

## 3. Configuration (`rc_car_v2/config/config.json`)
Paths are relative to the config file. Sections: `devices.{i2c_bus,gpio_chip}`, `gps`, `imu`, `drive`, `camera`, `ai` (active model + `models` registry), `calibration` (448×336 ground points, map bounds), `ui`.
CLI overrides: `--config PATH`, `--model NAME`, `--camera SPEC`, `--gps-off`, `--imu-off`, `--drive-off`.

## 4. AI pipeline
`Preprocess (letterbox, color, scale) → IInferenceEngine (OrtEngine | NullEngine) → Decoder (by output_format) → NMS → unletterbox → GroundProjector (homography, meters)`
- Default model (since §16, 2026-12-06): **`s1_hn2_320`** (zoo `s1_hn2_320x240_fp32.onnx`, input [1,3,240,320] RGB 0–1, letterbox pad 114; outputs `boxes` [1,N,4] xyxy, `scores` [1,N]; conf 0.30). Candidate `rc_v2_B_320` (detector v2 B, conf 0.25) is registered but not active.
- Registry keeps TAIL004 (`person_detector_tail004_int8.onnx`, [1,3,336,448], the Phase 1 default) and `r46_fp32_reference` for A/B.
- Optional `sha256` check per model (Phase 3).
- `rc_bench`: per-model mean/p50/p95 latency on synthetic or image input.

## 5. Build
- CMake ≥ 3.20, C++20, `-Wall -Wextra`. Targets: `rc_core` (static), `rc_headless`, `rc_qt` (Phase 2, when Qt6 found), `rc_bench` (when ORT found), tests (`ctest`).
- Options: `RC_WITH_ORT` (auto; `-DONNXRUNTIME_ROOT=...`), `RC_BUILD_QT` (auto), `RC_BUILD_TESTS` (ON).
- Pi packages (Phase 2): `sudo apt install qt6-base-dev qt6-base-dev-tools libgl-dev` (cmake/ninja already present).

## 6. Phases
| Phase | Scope | Done when |
|---|---|---|
| 1 Core | rc_car_v2 skeleton, CMake, device services, GPS hot-plug, config.json, AI pipeline structure, `rc_headless`, tests | Builds on Pi; `ctest` green; `rc_headless` runs with no GPS (and with every device missing) without exiting. |
| 2 Qt UI | `rc_qt` QMainWindow per G3, VNC tuning (fixed 1280×720 layout, no GL, ≤15 Hz repaint) | Manual VNC check. |
| 3 AI | TAIL004 integration check (SHA, shape), bench S1 vs TAIL004 on Pi, interpolation parity | Bench table committed. |
| 4 Deploy (not started) | systemd unit, install script, docs | Boot-to-UI on Pi. |

## 7. Testing
- `test_nmea`, `test_json`, `test_letterbox`: pure logic.
- `test_gps_hotplug`: pseudo-terminal (`openpty`) exposed via a symlink in a temp dir matching the candidate pattern → detect → fix → unplug → `NO_GPS`.
- `test_no_hardware`: `AppCore` with nonexistent I2C/GPIO paths, empty GPS patterns, synthetic camera, no model → runs 3 s, all statuses as expected, commands don't throw, shutdown < 3 s.

## 8. Known risks
- `/dev/serial0` may carry a serial console → disable it (`raspi-config` → Interface → Serial: login shell **No**, hardware **Yes**).
- GStreamer `read()` can hang without timeout → isolated in camera thread; reported as Fault.
- GPIO line offsets differ on Pi 5 (`gpio_chip`, `lines` in config).
- PIL bilinear (training) vs OpenCV `INTER_LINEAR` (runtime) parity: Phase 3.

## 9. Phase 1 results (Pi 4B, 2026-12-06)
- Build: CMake + Ninja, g++ 14, `-Wall -Wextra -Wpedantic` with 0 warnings; ORT 1.29.0 found.
- `ctest`: 6/6 pass (json, nmea, letterbox, vehicle, gps_hotplug, no_hardware).
- `rc_headless` with real config, no GPS module attached: `GPS=NO_GPS` (checked `/dev/serial0`: no NMEA), IMU OK, camera OK 30 fps (ov5647 via libcamerasrc), AI OK (TAIL004); clean exit.
- `rc_bench` (2 intra-op threads, 30 iterations, 59 C, not throttled):

| model | input | infer ms | p50 total ms |
|---|---|---|---|
| tail004 (INT8 QDQ) | 448x336 | 168.2 | 169.8 |
| r46_fp32_reference | 448x336 | 161.4 | 163.3 |
| s1_hn2_320 (deployed 11-25) | 320x240 | 89.1 | 91.5 |

  INT8 QDQ is not faster than FP32 on the Pi 4 CPU EP. This is a Phase 3 item (QOperator export / XNNPACK EP / 4 threads / 320x240 input).
- Not yet exercised on hardware: Robot HAT in `hardware` mode (the test used `--drive simulated` so nothing moved).

## 10. Pre-commit review (code-reviewer, 2026-12-06)
Fixed: exception guards on every service thread (camera/AI/GPS/IMU/motor/policy); a stop write is retried 3x before the board is dropped; RobotHat zeroes motors right after the timer setup; SIGPIPE ignored; a camera that opens but never delivers is detected as stalled; no AI spin after the frame hub closes; NaN/shape checks in the decoder; `nms(maxDet<=0)`; JSON rejects nan/inf/hex and out-of-range ints, and validates surrogate pairs; `sanitizeConfig()` (inverted ranges, zero intervals, camera size, poll rate); `/dev/serial0` termios restored after a failed probe; the reported model is the one actually running.
Deferred:
- Phase 4: systemd `ExecStopPost` that writes zero duty to the motor channels (covers SIGKILL/abort).
- Phase 2: probe USB candidates before the slow `/dev/serial0` pass; split long polls so `stop()` returns in under 200 ms.

## 11. Phase 2 results (Pi 4B, 2026-12-06)
- `rc_qt` (`apps/qt`): one fixed 1280x720 `QMainWindow`, plain QPainter widgets (no GL/QML), repaint 15 Hz (`ui.repaint_hz`). Camera + AI boxes (score, distance), minimap (`map.jpg`, GPS dot, heading arrow from IMU else GPS course, detections via ground metres), lamps GPS/IMU/MOTOR/CAMERA/AI, speed + steer bars, model combo, drive/steer/centre/speed/STOP buttons. Build: 0 warnings.
- Driving (default `ui.drive_mode: "latch"`): W/S or FWD/REV toggles a continuous run until Space/STOP; the same or opposite key brakes (press again to reverse). `"hold"` mode: hold W/S or the buttons; a 50 ms control tick sends heartbeat + `drive()`, so the 600 ms lease covers lost key-release events. Window focus loss, Space/STOP, close and SIGINT/SIGTERM/SIGHUP all stop the car. Keys: A/D steer, X centre, +/- speed, M model, Q/Esc quit.
- GPS: USB candidates are probed before the built-in UART (`/dev/serial0`); a USB node plugged in during a UART probe pre-empts it; a vanished node loses its cooldown (re-plug is probed immediately); probe reads are sliced to 100 ms so `stop()` is prompt. `test_gps_hotplug` step 6: silent `ttyAMA*` listed first, `ttyUSB*` GPS -> FIX in 0.15 s, `stop()` < 0.4 s during a UART probe.
- Hardware (Robot HAT, `--drive hardware`, wheels raised): steering centre -75 aligned, W/Space/lease/watchdog/exit verified (user confirmed wheels stop).
- Run: `./build/apps/qt/rc_qt` (needs a display: VNC desktop or `-platform offscreen --screenshot FILE`). `ctest` 6/6.
- Not yet verified: interactive use over a real VNC session (keyboard/mouse), and a real USB GPS receiver.

## 12. Camera pan/tilt mount + idle stop (2026-12-06)
- Source: original repo `GGulBe/rc-car-project` branches `ai-model`/`master` (`main.cpp`: `P0_CENTER -80`, `P1_CENTER 0`, J/L -> P0 "pan", I/K -> P1 "tilt", C = centre, step 5; `util.cpp` labels "P0 pan / P1 tilt"); the `team_deployed_2026-11-25` build never drove P0/P1. `PERSON_DISTANCE_ESTIMATION.md` section 6: the camera moves with pan/tilt, so a fixed ground homography is only valid at the calibrated pose.
- **Bench result on the car (camera facing front, 2026-12-06) differs from the legacy labels: P1 = PAN, P0 = TILT. Front = -80 on BOTH channels (the legacy P1 centre 0 was 45 deg to the left).** Larger P1 = camera LEFT; larger P0 = camera DOWN. P1 above about -35 hits the mechanical stop (no further motion up to +90). Config `drive.mount`: pan_channel 1, tilt_channel 0, `right_sign -1`, `up_sign -1`, conservative limits pan -90..-35, tilt -90..-30 (further travel not measured: widen only after checking the mechanics).
- `drive.mount` config (channels, centre/min/max per axis, `reversed`, `right_sign`/`up_sign`, `step`); angles saturate at the physical +-90 (legacy -140 is effectively -90). `RobotHat::setPan/setTilt`, `DriveService::mountMove/mountTo/mountCenter/mount()`; state in `DriveSnapshot.mount`.
- Safety: the pan/tilt PWM channels are never written until the first mount command (`armed`), so the camera stays as set by hand; after a board reconnect the last commanded pose is re-applied only if armed.
- UI: Cam pan/tilt gauges, Cam J/L (pan) I/K (tilt) C (centre) keys and buttons, `MNT` info line. While armed and off-centre, ground distances are hidden (camera overlay + minimap) because the homography is only calibrated at centre. TODO (Phase 3): pan/tilt-aware projection from the calibration guide.
- Idle stop (latch mode): `ui.idle_stop_s` (default 15, 0 = off). No key/mouse input for that long while running -> stop with a banner; countdown banner for the last 5 s. Qt cannot detect a dropped VNC client, so input silence is the proxy.
- Tests: `test_mount` (unarmed, first command from centre, clamp, NaN, sanitiser). `ctest` 7/7.
- Verified on hardware: channel mapping, centre and direction (above) using `rc_mount_test`. Not yet verified: UI buttons/keys J/L/I/K/C on the car, mechanical end limits.

## 13. Responsive UI (2026-12-06)
- The window is no longer fixed 1280x720: it starts maximized (`ui.maximized`, default true; `ui.fullscreen` still wins) and the layout adapts to any size. VNC on the Pi (wayvnc/labwc) exposes one headless output whose size follows the viewer (seen: 1557x1408, near-square).
- Fixed 2x2 grid (camera | map over info | controls); only the weights change: wide window (width >= 1.55 x height) -> map takes the free height; tall/square -> top row (camera + map) gets 60 %. Camera/map keep their aspect inside their cell. Font size scales with sqrt(w/1280 x h/720) (10..26 pt, via style sheet, because widgets under a style sheet ignore `QApplication::setFont`); gauges, lamps and buttons size from the font.
- `--drive simulated` never touches the HAT, so the camera servos do not move in that mode either. Use the default (hardware) drive to move them; wheels should be raised because the motors are live in that mode.
- `rc_mount_test --via-service` exercises the `DriveService` path used by the UI.

## 14. Phase 3 kickoff notes (2026-12-06, before the benchmark runs)
Goal: best accuracy / latency balance on Pi 4 (CPU EP vs XNNPACK EP, intra threads 2-4, input 320x240 / 320x320 / 448x448, FP32 vs INT8 QOperator/QDQ). Report a table + recommended `config.json` values, then apply.
- Pi ORT 1.29.0 (`~/rc_work/opt/rc_car_cpp/onnxruntime`) contains `XnnpackExecutionProvider` strings -> XNNPACK EP is available; `OrtEngine.cpp` currently uses the CPU EP only (needs a `runtime.provider` option). Pi: 4 cores, governor `ondemand` (switch to `performance` while benchmarking), clock 1.8 GHz, not throttled.
- Phase 1 numbers (CPU EP, 2 threads): tail004 INT8 QDQ 448x336 = 168 ms; r46 FP32 448x336 = 161 ms; s1_hn2_320 = 89 ms. INT8 QDQ is not faster than FP32 on this CPU.
- Candidate models: `rc-car-person-detection/05_final-release/2026-08-20_tail004/models` (tail004 INT8, r46 FP32 reference; 0.7-1.4 MB) and `03_lightweight-deployment/*/models` (results4/14/20 fpn48 fp32 / qdq minmax / percentile at 320x240; results27 640 variants incl. round2-5 selective INT8; `legacy-int8-onnx`). The Pi also has `S1_HN2_U8_E7_320_Q3Q4_INT8.onnx` from the 11-25 deployment.
- Accuracy: raw datasets are not in the repo, so ground-truth mAP cannot be re-measured here. Use the model cards (tail004: mAP50:95 0.262, AP50 0.561, recall 0.413) and measure FP32-vs-candidate agreement on real camera frames from the Pi; resolution changes are only possible for models exported at that size (check ONNX input shapes, fixed vs dynamic).
- Pi access: `ssh <user>@<pi-ip>` (key auth). Dev copy `~/rc_car_v2_dev/rc_car_v2` (not a git repo; sync with `tar cf - <paths> | ssh ... tar xf -`, build with `cmake --build build -j4`). Local repo is the source of truth. VNC session: wayvnc + labwc, no qt6-wayland (Qt runs via XWayland).
- Tooling to use: `rc_bench` (needs `provider`/threads/size options), `rc_mount_test` is unrelated.

## 15. Phase 3 results (Pi 4B, ORT 1.29.0, 2026-12-06)
Method: `rc_bench` (new: `--onnx`, `--provider`, `--threads`, `--images`, `--ref`, `--csv`), 40 iters, governor `performance`, 58-75 C, never throttled (`get_throttled` 0x0). Pi CPU has no `asimddp`/fp16 (Cortex-A72) -> INT8 has no fast dot-product path.
- **Input size is fixed in every candidate ONNX**: only 320x240, 448x336 and 640x480 exist; 320x320 / 448x448 would need a re-export/retrain (and a square input wastes pixels for 4:3 video).
- **XNNPACK EP = CPU EP** (+-2 %, within noise) for these models; kept as `runtime.provider` option, default `cpu`.
- **INT8 is slower than FP32** on this CPU: 320x240 results20 +40 % (QDQ), 448x336 tail004 +5 %. Threads: 2->3 gives -12 %, 3->4 only -3 %, so 3 leaves one core for camera/Qt/GPS/IMU. `ondemand` vs `performance` governor: no difference under sustained load (150.7 vs 150.6 ms).
- p50 ms @3 threads, CPU EP: r46 FP32 448x336 150 / tail004 158 / tail006 160 / q3q4 156; results20 FP32 320x240 74 (INT8 106); S1_HN2 FP32 77 (INT8 81); results27 640x480 FP32 319 (INT8 313).
- Live-scene agreement (20 camera frames, 1 person indoors, ref = r46 FP32, conf 0.25; matching IoU>=0.5): tail004 / tail006 = FP32 (TP2 FP0 FN0), q3q4 TP2 FP1; 320x240 models miss the person (FN2) and results20 INT8 gives 20 FP; results27 640 FP14. Indoor close-up is out of the training domain (outdoor playground) so only 2/20 frames fire; ground-truth mAP is not re-measurable (no datasets in repo). Note 320 models were run with the letterbox template (s1 is deployed with stretch).
- **Applied** (superseded by §16: active model is now `s1_hn2_320`): `ai.active_model = r46_fp32_reference`, `runtime {provider: cpu, intra_threads: 3}` on all models. ~6.7 FPS (150 ms). Fast fallback for >12 FPS: S1_HN2 FP32 320x240 (74 ms), accuracy lower. Model cards: R46 mAP50:95 0.262 / AP50 0.561 / recall 0.413.

## 16. Phase 3b: model zoo and car model selection (2026-12-06)
Full write-up: `rc-car-person-detection/07_post-project/2026-12-06_pi4-model-zoo/` (README = ranking and usage, RETRAINING_GUIDE = redesign facts, manifest.json, results/, tools/).
- Candidates: 8 existing ONNX from the archive (`deeplearning/03_deployment/2026-08-20_candidate-model-collection`) + 13 new exports from checkpoints (`tools/export_ckpt.py`, venv `~/.venvs/rc-onnx-export`): best checkpoint per training resolution (R33 576, R36 704, S4 480, FPN40 320) and cross-resolution exports. Every candidate has the same FPN48 architecture (323,546 params), so Pi latency depends only on input pixels (~0.95 us/px, SiLU, 3 threads).
- Accuracy: v1_grouped valid, 765 images, all metrics in a 448x336 letterbox reference frame (`tools/eval_onnx.py`); R46 0.2598 vs model card 0.2618.
- Results (Pi p50 @3T / valid mAP50:95 / recall@0.25): S1_HN2 320 75 ms / 0.267 / 0.563; S1 320 74 / 0.267 / 0.527; R46 448 145 / 0.260 / 0.412; R33 576 247 / 0.308 / 0.396; R36 704 377 / 0.300 / 0.435. Re-exporting a checkpoint at another resolution loses 0.02-0.14 mAP (train at the size you run). INT8 is 3-7 % slower than FP32 for every pair.
- **Applied**: `ai.active_model = s1_hn2_320` (zoo FP32 file, sha256 in config), conf 0.30 (P 0.78 / R 0.49; 0.25 gives P 0.65 / R 0.56 at the same F1). Registry: `s1_320` (0.25), `r33_576` (0.20, set camera 640x480 when used), `r46_fp32_reference` and `tail004` conf 0.25 -> 0.20 (best-F1 threshold 0.186). The old `s1_hn2_320` INT8 entry (file only on the Pi) is replaced by the FP32 zoo file.
- Live check on the car (real camera, IMU, simulated drive): `AI[OK s1_hn2_320 82ms 12.3fps]`; `rc_bench` from config: s1_hn2_320 75.7 ms, r46 147 ms, r33 251 ms. ctest 7/7 (`test_json` now checks the default and a model switch by input width).
- Profile (Pi ORT): SiLU runs as a separate `QuickGelu` kernel = 40 % of inference time. Same network with ReLU (latency probe, untrained weights): 320x240 75 -> 46 ms, 448x336 145 -> 89 ms (-39 %); HardSwish no gain. After ReLU the head towers (28 %) and stride-4 blocks (24 %) dominate. Next model work = retrain with ReLU (RETRAINING_GUIDE section 0).
- Camera note: `camera.width/height` stay 448x336; 320x240 models letterbox without padding (both 4:3).
