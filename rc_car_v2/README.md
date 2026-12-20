# rc_car_v2

Hardware-independent RC car runtime (Raspberry Pi 4). Design: [`../SPEC.md`](../SPEC.md).
Hardware setup (camera floor calibration, GNSS module, applied Pi OS changes): [`HARDWARE_SETUP.md`](HARDWARE_SETUP.md).

## Build (on the Pi)
```sh
cmake -S . -B build -G Ninja -DONNXRUNTIME_ROOT=$HOME/rc_work/opt/rc_car_cpp/onnxruntime
cmake --build build -j4
ctest --test-dir build --output-on-failure
```
Without `ONNXRUNTIME_ROOT` it still builds; AI then reports `ABSENT (inference runtime not built)`.

## Run
```sh
./build/rc_headless                      # config/config.json, all devices auto-detected
./build/rc_headless --drive simulated    # never touches the motor board
./build/rc_headless --camera synthetic --gps-off --model s1_hn2_320
./build/rc_bench --models tail004,s1_hn2_320 --iters 50
```
Qt UI (needs a display, e.g. VNC): `./build/apps/qt/rc_qt [--drive simulated] [--fullscreen]` — same options as `rc_headless`; `--screenshot FILE` saves the window and exits (use with `QT_QPA_PLATFORM=offscreen`).
Keys: `W/S` or arrows drive, `A/D` steer, `X` centre, `Space` stop, `+/-` speed, `M` next model, `Q` quit. Terminal (`rc_headless`): W/S drive only while held. **Qt UI: default `ui.drive_mode: "latch"` — one W/S press keeps the car running after you let go; stop with `Space`/STOP** (set `"hold"` to drive only while held; see `SPEC.md` §11).

## Device states
| Status | Meaning |
|---|---|
| `OK` | working |
| `ABSENT` | not detected (GPS: `NO_GPS`); retried in the background |
| `FAULT` | detected but failing / lost; reconnect with backoff |
| `DISABLED` | turned off in `config.json` |

GPS: plug a USB/UART NMEA receiver into `/dev/ttyACM*`, `/dev/ttyUSB*` or `/dev/serial0` while the program runs; baud is auto-detected (9600/38400/115200).
Models: add an entry under `ai.models` in `config/config.json` and set `ai.active_model` (extra `.onnx` files go in `models/`, git-ignored).

## V3 runtime
Design and test criteria: [`ARCHITECTURE_V3.md`](ARCHITECTURE_V3.md). The defaults keep the V2 behaviour: policy `MANUAL`, ROI zoom off, CSV and video off.
Extra options for both apps: `--policy MANUAL|SAFETY_STOP`, `--no-pin` (no core pinning), `--roi` (ROI zoom, camera 640x480), `--csv`, `--record`, `--no-pfc` (no perception/control loop at all).

| Policy | What it does |
|---|---|
| `MANUAL` | V2 driving. Tracks, distance and TTC are shown; the control loop never writes to the motors. |
| `SAFETY_STOP` | Manual driving with emergency braking: forward is blocked while a person is inside the stopping distance (reverse stays available). It releases 1 s after the corridor is clear, once the forward key was let go. |
| `PERSON_FOLLOW` | Follows the locked person at 1.5 m, stops at 0.8 m, at most 35 % duty, **only while F / HOLD TO FOLLOW is held**. Any manual drive or steer input returns to `MANUAL`. |

Keys (Qt and terminal): `1/2/3` policy, `F` follow (hold), `T` lock the nearest person, `U` unlock, `R` ROI zoom, `G` CSV, `V` video. Qt only: `N` radar view, click a person to lock. In the terminal there is no key-up event: every `F` key repeat renews a 0.4 s lease, so the car stops within about 0.4 s of release (the start may stutter until key repeat begins).
PERSON_FOLLOW refuses to start until the car is calibrated (`control.steer.wheelbase_m` and `fusion.speed_model.mps_per_pct`, both 0 = not calibrated), the camera mount is centred, the car is stopped and a person is locked. Check `imu.forward_axis` and `imu.yaw_rate_sign` on a stand first.
Threads: `rc-pfc` (50 Hz) on CPU0, `rc-ai` on CPU1, ONNX Runtime workers on CPU2-3 (`runtime` in `config.json`). Logs go to `~/rc_logs` (`telemetry`).
Tests: `ctest --test-dir build -LE "stress|pi"` is the quick run (the 7 V2 tests have no label, so `-L unit` would skip them; `pi` = `test_model_contract`, loads every model); `-DRC_SANITIZE=thread` (or `address`, `undefined`) builds everything with a sanitizer.

## Layout
`src/core` (health, json, log) · `src/hal` (I2C, GPIO, Robot HAT, BNO055) · `src/gps` (NMEA, hot-plug service) · `src/devices` (IMU, drive+vehicle safety, camera, frame hub) · `src/ai` (letterbox, ORT engine, decoders, AI service, ground projection, model cards, ROI) · `src/rt` (core pinning, lock-free rings, frame pool) · `src/perception` (tracker, ground EKF) · `src/fusion` (ego speed, world state) · `src/control` (policy, AEB, follow controllers) · `src/telemetry` (profiler, CSV, video) · `src/app` (config, AppCore, PfcLoop) · `apps/headless` · `tools/bench.cpp` · `tests/`
