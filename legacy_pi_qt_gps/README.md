# legacy_pi_qt_gps

Snapshot of source code found on the Raspberry Pi (`H2Au1`, aarch64) on 2026-12-06. Originals on the Pi were left untouched.

| Local folder | Pi source path | Notes |
|---|---|---|
| `current_2026-11-25/` | `~/26_11_14/rc-car-project/` | Version deployed most recently (`robot_app` built 2026-11-25). Working tree includes an uncommitted `rc_car_cpp/main.cpp` change on top of GGulBe/rc-car-project `6ab1a8c`. |
| `opt_v2_2026-11-09/` | `~/rc_work/opt/` | Refactor attempt (Makefile, Config, GpsSource/Nmea, Vehicle, AiWorker, Ui, tests, tools). |
| `misc/` | `~/UART_GPS.cpp`, `~/setup_opt.sh`, `~/apply_v2.sh` | UART GPS test and the opt_v2 setup scripts. |

Excluded: `.git`, `.DS_Store`, `onnxruntime/` (prebuilt ORT 1.29.0 aarch64) and its `.tgz` files, `*.onnx`, build outputs (`robot_app`, `rc_app`, `bench`, `gps_check`, `test_logic`, `build/`), and `ai-model/` (421 MB, duplicate of `rc-car-person-detection/`).
See `_excluded_binaries.txt` for SHA-256 of the excluded ONNX models.
