# rc_car_v2

Hardware-independent RC car runtime (Raspberry Pi 4). Design: [`../SPEC.md`](../SPEC.md).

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
Keys (terminal; the Qt UI uses the same keys, hold W/S): `W/S` or arrows drive (hold), `A/D` steer, `X` centre, `Space` stop, `+/-` speed, `M` next model, `Q` quit.

## Device states
| Status | Meaning |
|---|---|
| `OK` | working |
| `ABSENT` | not detected (GPS: `NO_GPS`); retried in the background |
| `FAULT` | detected but failing / lost; reconnect with backoff |
| `DISABLED` | turned off in `config.json` |

GPS: plug a USB/UART NMEA receiver into `/dev/ttyACM*`, `/dev/ttyUSB*` or `/dev/serial0` while the program runs; baud is auto-detected (9600/38400/115200).
Models: add an entry under `ai.models` in `config/config.json` and set `ai.active_model` (extra `.onnx` files go in `models/`, git-ignored).

## Layout
`src/core` (health, json, log) · `src/hal` (I2C, GPIO, Robot HAT, BNO055) · `src/gps` (NMEA, hot-plug service) · `src/devices` (IMU, drive+vehicle safety, camera, frame hub) · `src/ai` (letterbox, ORT engine, decoders, AI service, ground projection) · `src/app` (config, AppCore) · `apps/headless` · `tools/bench.cpp` · `tests/`
