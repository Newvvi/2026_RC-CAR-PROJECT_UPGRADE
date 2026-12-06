#!/bin/bash
# 사용법: ./run_bench.sh 영상.mp4 [측정초=30] [모델=S1_HN2_U8_E7_320_Q3Q4_INT8.onnx]
# 카메라·GPS·차체 없이 Detector 단독 성능을 비교 측정한다. (-O0 = 방학 때 빌드 옵션, ORT 스핀 켜짐 = 원본 설정)
set -e
cd "$(dirname "$0")"
VIDEO="${1:?영상 파일 경로를 넣어주세요}"
SECS="${2:-30}"
MODEL="${3:-S1_HN2_U8_E7_320_Q3Q4_INT8.onnx}"
[ -f "$MODEL" ] || { echo "모델 없음: $MODEL"; exit 1; }
[ -f "$VIDEO" ] || { echo "영상 없음: $VIDEO"; exit 1; }

echo ">> 빌드: bench_O0(방학 때와 같은 최적화 없음), bench_O2(-O2)"
make -s -B bench OPT=-O0 && mv bench bench_O0
make -s -B bench OPT=-O2 && mv bench bench_O2

cooldown() {  # 앞 측정의 열이 다음 측정에 영향을 주지 않게 50도 아래로 식힌다(최대 5분)
  command -v vcgencmd >/dev/null || return 0
  for i in $(seq 1 60); do
    t=$(vcgencmd measure_temp | tr -dc '0-9.')
    if awk "BEGIN{exit !($t < 50)}"; then return; fi
    sleep 5
  done
}

OUT=bench_results.csv
echo "label,ort_threads,spin,cv_threads,frames,fps,mean_ms,p50_ms,p95_ms,max_ms,cpu_cores,temp_start,temp_max,throttled" > "$OUT"
run() {  # run 라벨 실행파일 ORT스레드 ORT스핀 [CV스레드]
  cooldown
  envs=(ORT_THREADS=$3 ORT_SPIN=$4)
  [ -n "$5" ] && envs+=(CV_THREADS=$5)
  env "${envs[@]}" ./$2 "$MODEL" "$VIDEO" "$SECS" "$1" | tee -a bench_log.txt | grep '^CSV,' | sed 's/^CSV,//' >> "$OUT"
}
run base_O0_t2_spin1_cvdefault bench_O0 2 1          # 방학 때와 같은 조건
run O2_t2_spin1_cvdefault      bench_O2 2 1          # 최적화 옵션만 바꿈
run O2_t2_spin0_cv1            bench_O2 2 0 1        # + 유휴 스핀 끄기, OpenCV 스레드 1
run O2_t3_spin0_cv1            bench_O2 3 0 1
run O2_t4_spin0_cv1            bench_O2 4 0 1

echo; echo "===== 결과 ($OUT) ====="
column -s, -t "$OUT"
