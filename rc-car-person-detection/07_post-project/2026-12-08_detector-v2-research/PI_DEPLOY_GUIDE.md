# Pi 4 / Pi 5 최종 검증과 배포 가이드 (detector v2)

*2026-12-10 · 대상: Phase 3 최종 후보. Pi 4는 KPI 판정용(필수, p50 ≤ 70 ms)이고, Pi 5는 참고 비교용(추가)입니다. 도구는 `tools/pi_bench.sh`와 `rc_car_v2`의 `rc_bench`입니다.*

> **진행 상태 (2026-12-24):** Pi 4 측정(§3)과 모델 등록(§5의 1~3)은 2026-12-13에 마쳤습니다. 이후 집에서 차에 올려 화면으로 동작을 확인했습니다(수치 기록 없음). 전환(§5-5)과 Pi 5 측정은 하지 않았습니다.

## 1. 원칙

- **속도는 Pi에서, 정확도는 PC에서 잽니다.** 같은 ONNX를 같은 ORT CPU EP로 돌리면 출력이 사실상 같습니다. 그래서 정확도(E1, E2, E3, CI)는 PC의 `tools/eval_runs.py`로 냅니다. Pi에서는 E1-640 점추정만 다시 재서 PC 값과 같은지(±0.002) 확인합니다.
- **측정 조건은 LATENCY_MAP.md와 같게 맞춥니다.** `rc_bench --threads 3 --iters 40 --warmup 5`를 2회차 돌려 p50 평균을 씁니다. ±는 두 회차 차이의 절반입니다. 측정 중 새 스로틀링이 없어야 합니다(`summary.csv`의 `throttle_ok` = yes). 스크립트는 시작할 때의 `get_throttled` 값을 기준으로, 측정 중 새로 켜진 비트만 셉니다. 한 번 생긴 기록은 재부팅 전까지 남으므로 그 뒤 행도 모두 NO가 됩니다. 이때는 냉각과 전원을 고치고 재부팅한 뒤 다시 잽니다.
- **기준 모델을 같이 잽니다.** 매 측정에 S1_HN2(차 배포 모델, Pi 4 75.3 ms)를 넣습니다. 기기나 날씨 차이를 이 기준값으로 확인합니다.

## 2. 준비 (Pi 4와 Pi 5 공통)

1. Raspberry Pi OS 64-bit, ONNX Runtime 1.29.0(aarch64). Zoo 측정과 같은 버전입니다.
2. 저장소를 `git pull`하고 `rc_car_v2`를 빌드합니다.
   ```
   cd rc_car_v2 && cmake -S . -B build -G Ninja -DONNXRUNTIME_ROOT=$HOME/rc_work/opt/rc_car_cpp/onnxruntime && cmake --build build -j4
   ```
3. 성능 governor와 냉각을 확인합니다. Pi 5는 액티브 쿨러가 필요합니다.
   ```
   echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
   vcgencmd measure_temp; vcgencmd get_throttled      # 0x0이 아니면 전원·냉각을 확인하고 재부팅
   ```
4. 모델을 복사합니다. 연구 폴더의 `*.onnx`는 git에서 제외되므로(.gitignore) PC에서 scp로 보냅니다.
   ```
   # PC (runs/는 Colab에서 내려받은 폴더)
   scp runs/p3_kd_B/model.onnx pi@<pi-ip>:~/rc_models/p3_kd_B_320x240_fp32.onnx
   # Pi: 기준 모델도 같은 폴더에 둠 (zoo 모델은 git에 있음)
   cp rc-car-person-detection/07_post-project/2026-12-06_pi4-model-zoo/models/s1_hn2_320x240_fp32.onnx ~/rc_models/
   ```
5. (선택) 기기 위 정확도 확인을 하려면 `rc_v2_data/`(640 패키지 valid + `groups.csv`)를 Pi에 복사하고 평가용 venv를 만듭니다. `eval_v2.py`가 `rc_detector_v2` 패키지를 불러오므로 torch(CPU)도 필요합니다.
   ```
   python3 -m venv ~/rc_eval && ~/rc_eval/bin/pip install torch onnxruntime opencv-python-headless numpy
   ```
   측정할 때 `PYTHON=~/rc_eval/bin/python`을 앞에 붙입니다. 스크립트는 벤치를 시작하기 전에 이 패키지와 데이터 폴더를 확인하고, 없으면 바로 멈춥니다.

## 3. 측정

```
cd rc_car_v2
../rc-car-person-detection/07_post-project/2026-12-08_detector-v2-research/tools/pi_bench.sh ~/rc_models
# 정확도 포함 (§2-5의 venv)
PYTHON=~/rc_eval/bin/python ../rc-car-person-detection/07_post-project/2026-12-08_detector-v2-research/tools/pi_bench.sh ~/rc_models ~/rc_v2_data
```

- 결과는 연구 폴더의 `results/pi/<pi4|pi5>_<날짜>/`에 남습니다.
  - `device.txt`: 기기, 커널, governor, ORT 버전, 시작·끝 온도, 스로틀링
  - `bench.csv`: 회차·모델별 rc_bench 원본 행입니다. 각 run 직후의 온도, `get_throttled` 값, `new_throttle`(1 = 측정 중 새 스로틀링)이 붙습니다.
  - `summary.csv`: 모델별 회차 수, p50 평균 ± 반폭, p95, FPS, `throttle_ok`(yes / NO / unknown)
  - `failed.txt`: 실패가 있을 때만 생깁니다. rc_bench가 실패한 모델은 건너뛰고 나머지 모델은 계속 잽니다.
  - `accuracy_e1_640.jsonl`: DATA_DIR를 준 경우에만 생깁니다. PC 값(`results/eval/phase2a_e1_640.jsonl` 등)과 ±0.002 안에서 같아야 합니다.
- 설정은 환경변수로 바꿉니다: `THREADS=4`, `PASSES=3`, `COOLDOWN=30`, `RC_BENCH=...`.
- Pi 4와 Pi 5에서 각각 한 번씩 돌린 뒤 `results/pi/`를 PC로 가져와 커밋합니다(작은 텍스트 파일만 있습니다).

## 4. 판정

| 항목 | 기준 | 근거 |
|---|---|---|
| Pi 4 p50 | ≤ 70 ms (앱 전체 ≤ 80 ms) | RESEARCH_SPEC §9 |
| Pi 4 스로틀링 | 측정 중 새 스로틀링 없음 (`throttle_ok` = yes) | LATENCY_MAP 측정 조건 |
| 기기 위 정확도 | PC E1-640과 ±0.002 | 같은 ONNX·같은 EP |
| Pi 5 | 기록만 (판정 기준 아님) | 추가 비교 |

정확도 KPI(E1, E2final, E3, seed 2개 평균)는 FINAL_REPORT.md §2의 표로 판정합니다.

## 5. 배포 (rc_car_v2 등록)

1. **모델 보관**: 최종 ONNX를 git에서 추적하는 zoo 폴더에 넣습니다. 이름 규칙은 `rc_v2_<후보>_<W>x<H>_fp32.onnx`이고, 위치는 `07_post-project/2026-12-06_pi4-model-zoo/models/`입니다. 같은 폴더의 `manifest.json`에도 항목을 추가합니다. 연구 폴더의 `*.onnx`는 .gitignore 대상이라 여기에 두면 저장소에 올라가지 않습니다.
2. **해시**: `sha256sum rc_v2_B_320x240_fp32.onnx`
3. **`rc_car_v2/config/config.json`의 `ai.models`에 추가**합니다. 입출력(`images` → `boxes` [1,N,4] xyxy, `scores` [1,N])은 zoo 모델과 같은 `boxes_scores_xyxy` 형식입니다.
   ```json
   "rc_v2_B_320": {
     "// note": "detector v2 (Phase 3 KD, seed 2 평균): Pi4 __ ms, E1 0.___, E3 0.___. 07_post-project/2026-12-08_detector-v2-research/FINAL_REPORT.md",
     "path": "../../rc-car-person-detection/07_post-project/2026-12-06_pi4-model-zoo/models/rc_v2_B_320x240_fp32.onnx",
     "sha256": "<sha256sum 값>",
     "input": { "width": 320, "height": 240, "from_model": true },
     "preprocess": { "letterbox": true, "pad": 114, "color": "rgb", "interpolation": "linear" },
     "postprocess": { "format": "boxes_scores_xyxy", "conf": 0.__, "nms": 0.5, "max_det": 100 },
     "runtime": { "provider": "cpu", "intra_threads": 3, "inter_threads": 1, "spin": false }
   }
   ```
   `conf`는 Phase 3 5단계(EVAL_THR)에서 정한 운영 임계값입니다. 참고로 `results/eval/*.jsonl`의 `op_thr`(best-F1 운영점)는 p2a_B_adamw 기준 E1에서 0.27입니다.
4. **앱 확인**: `./build/rc_headless --camera synthetic --gps-off --model rc_v2_B_320`으로 먼저 확인하고, 이어서 실제 카메라로 확인합니다. 마지막으로 `./build/rc_bench --models rc_v2_B_320,s1_hn2_320 --iters 50`을 돌립니다. 이 명령은 설정 경로 전체(전처리 + 후처리)를 포함해서 잽니다.
5. **전환과 롤백**: 최종 승인 뒤 `"active_model": "rc_v2_B_320"`으로 바꿉니다. `s1_hn2_320` 항목은 지우지 않고 롤백용으로 남깁니다.
6. FINAL_REPORT.md §8(Pi 표)과 §9(최종 결정)를 채우고 커밋합니다.
