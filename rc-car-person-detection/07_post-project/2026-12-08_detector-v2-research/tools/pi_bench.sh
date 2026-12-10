#!/usr/bin/env bash
# Pi 4 / Pi 5 benchmark of detector-v2 candidates (PI_DEPLOY_GUIDE.md): latency with rc_bench (PASSES passes, same
# protocol as LATENCY_MAP.md) + device state, and optionally on-device accuracy with tools/eval_v2.py.
#
# usage (on the Pi, from the repo's rc_car_v2/ after `cmake --build build`):
#   ../rc-car-person-detection/07_post-project/2026-12-08_detector-v2-research/tools/pi_bench.sh MODELS_DIR [DATA_DIR]
#     MODELS_DIR  folder with the *.onnx to compare (put s1_hn2_320x240_fp32.onnx in it as the reference)
#     DATA_DIR    optional rc_v2_data/ (640-px packaged valid + groups.csv): adds E1-640 accuracy measured on the device;
#                 needs torch, opencv, onnxruntime, numpy in $PYTHON (checked before the benchmark starts)
# env: THREADS=3 ITERS=40 WARMUP=5 PASSES=2 COOLDOWN=20 RC_BENCH=./build/rc_bench PYTHON=python3
# output: <research>/results/pi/<device>_<YYYYmmdd_HHMM>/{device.txt, bench.csv, summary.csv[, accuracy_e1_640.jsonl, failed.txt]}
set -euo pipefail

MODELS_DIR=${1:?usage: pi_bench.sh MODELS_DIR [DATA_DIR]}
DATA_DIR=${2:-}
THREADS=${THREADS:-3}; ITERS=${ITERS:-40}; WARMUP=${WARMUP:-5}; PASSES=${PASSES:-2}; COOLDOWN=${COOLDOWN:-20}
RC_BENCH=${RC_BENCH:-./build/rc_bench}; PYTHON=${PYTHON:-python3}
RESEARCH=$(cd "$(dirname "$0")/.." && pwd)

[ -x "$RC_BENCH" ] || { echo "rc_bench not found at $RC_BENCH (build rc_car_v2 first, or set RC_BENCH=)"; exit 1; }
MODELS_DIR=$(cd "$MODELS_DIR" && pwd)                       # absolute paths: the accuracy step runs eval_v2 by absolute path
mapfile -t MODELS < <(ls "$MODELS_DIR"/*.onnx 2>/dev/null | sort)
[ ${#MODELS[@]} -gt 0 ] || { echo "no .onnx in $MODELS_DIR"; exit 1; }
if [ -n "$DATA_DIR" ]; then                                 # fail now, not after the whole benchmark
  DATA_DIR=$(cd "$DATA_DIR" && pwd)
  [ -d "$DATA_DIR/v1_grouped/valid/images" ] && [ -f "$DATA_DIR/groups.csv" ] \
    || { echo "DATA_DIR must be rc_v2_data/ (v1_grouped/valid/images + groups.csv)"; exit 1; }
  "$PYTHON" -c 'import torch, cv2, onnxruntime, numpy' 2>/dev/null \
    || { echo "accuracy step needs torch, opencv, onnxruntime, numpy in $PYTHON (PI_DEPLOY_GUIDE.md §2-5)"; exit 1; }
fi

MODEL_STR=$({ tr -d '\0' < /proc/device-tree/model; } 2>/dev/null || echo unknown)
case "$MODEL_STR" in
  *"Pi 5"*) DEV=pi5 ;;
  *"Pi 4"*) DEV=pi4 ;;
  *) DEV=$(hostname) ;;
esac
OUT="$RESEARCH/results/pi/${DEV}_$(date +%Y%m%d_%H%M)"
mkdir -p "$OUT"

temp_c() { vcgencmd measure_temp 2>/dev/null | sed -E 's/[^0-9.]//g' || echo na; }
throttled() { vcgencmd get_throttled 2>/dev/null | cut -d= -f2 || echo na; }
T0=$(throttled)
# 1 = throttling / under-voltage active now (bits 0-3) or recorded since the start (sticky bits 16-19 not in T0); na = unknown
new_throttle() {
  local t=$1
  [[ $t == 0x* && $T0 == 0x* ]] || { echo na; return; }
  echo $(( ((t & ~T0) | (t & 0xF)) != 0 ))
}

{
  echo "device: $MODEL_STR"
  echo "kernel: $(uname -srm)"
  echo "os: $(. /etc/os-release 2>/dev/null && echo "$PRETTY_NAME" || echo unknown)"
  echo "governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo na)"
  echo "max_freq_khz: $(cat /sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq 2>/dev/null || echo na)"
  echo "onnxruntime(python): $("$PYTHON" -c 'import onnxruntime as o; print(o.__version__)' 2>/dev/null || echo na)"
  echo "protocol: rc_bench --threads $THREADS --iters $ITERS --warmup $WARMUP, $PASSES passes, cooldown ${COOLDOWN}s"
  echo "start: $(date -Is) temp $(temp_c) C throttled $T0 (baseline; reboot first if it is not 0x0)"
} | tee "$OUT/device.txt"

# temp_c / throttled are sampled right after each model's run
echo "device,pass,temp_c,throttled,new_throttle,model,input,provider,threads,infer_ms,p50_ms,p95_ms,fps,dets,ref_tp,ref_fp,ref_fn" > "$OUT/bench.csv"
first=1
for pass in $(seq 1 "$PASSES"); do
  for m in "${MODELS[@]}"; do
    [ "$first" = 1 ] || sleep "$COOLDOWN"
    first=0
    if ! row=$("$RC_BENCH" --onnx "$m" --threads "$THREADS" --iters "$ITERS" --warmup "$WARMUP" --csv | tail -n 1) \
       || [[ -z $row || $row == model,* ]]; then
      echo "pass $pass: rc_bench failed on $m" | tee -a "$OUT/failed.txt" >&2
      continue
    fi
    th=$(throttled)
    echo "$DEV,$pass,$(temp_c),$th,$(new_throttle "$th"),$row" | tee -a "$OUT/bench.csv"
  done
done
echo "end: $(date -Is) temp $(temp_c) C throttled $(throttled)" | tee -a "$OUT/device.txt"

# summary: mean p50 over passes, +/- half the pass spread (LATENCY_MAP convention); throttle_ok needs new_throttle 0 in every pass
awk -F, 'NR > 1 && $11 + 0 > 0 {
           k = $6; n[k]++; s[k] += $11; s95[k] += $12; inp[k] = $7
           if (!(k in lo) || $11 + 0 < lo[k]) lo[k] = $11 + 0
           if (!(k in hi) || $11 + 0 > hi[k]) hi[k] = $11 + 0
           if ($5 == "1") bad[k] = 1; else if ($5 != "0") unk[k] = 1 }
         END { print "model,input,passes,p50_ms,p50_pm,p95_ms,fps,throttle_ok"
               for (k in n) { m = s[k] / n[k]
                 printf "%s,%s,%d,%.1f,%.1f,%.1f,%.1f,%s\n", k, inp[k], n[k], m, (hi[k] - lo[k]) / 2, s95[k] / n[k],
                        (m > 0 ? 1000 / m : 0), (k in bad) ? "NO" : ((k in unk) ? "unknown" : "yes") } }' \
    "$OUT/bench.csv" | { IFS= read -r header; echo "$header"; sort; } > "$OUT/summary.csv"
column -s, -t < "$OUT/summary.csv" || cat "$OUT/summary.csv"

if [ -n "$DATA_DIR" ]; then
  # same ONNX + same ORT CPU EP => must equal the PC E1-640 point estimates (results/eval/phase2a_e1_640.jsonl) within +-0.002
  "$PYTHON" "$RESEARCH/tools/eval_v2.py" "${MODELS[@]}" --set "dir:$DATA_DIR/v1_grouped/valid/images" \
      --groups "$DATA_DIR/groups.csv" --boot 0 --threads "$THREADS" --out "$OUT/accuracy_e1_640.jsonl" \
    || echo "accuracy step failed (latency results are complete)" | tee -a "$OUT/failed.txt" >&2
fi
[ -f "$OUT/failed.txt" ] && echo "WARNING: some steps failed, see $OUT/failed.txt" >&2
echo "results: $OUT"
