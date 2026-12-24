#!/bin/bash
# setup_opt.sh — 최적화 작업용 복사본을 만들고, 성능 측정 도구를 넣는다.
# 원본(~/0819_test 등)은 건드리지 않고, ~/rc_work/0819_test(이미 복사본)를 다시 복사해서 쓴다.
set -e

SRC="$HOME/rc_work/0819_test"
DST="$HOME/rc_work/opt"

[ -d "$SRC/rc_car_cpp" ] || { echo "복사본이 없음: $SRC"; exit 1; }
[ -e "$DST" ] && { echo "이미 있음: $DST (지우고 다시 하려면 직접 삭제하세요)"; exit 1; }

cp -a "$SRC" "$DST"
cd "$DST"
git checkout -q -b optimize
cd rc_car_cpp

# 1) Detector 스레드 수를 환경변수(ORT_THREADS)로 바꿀 수 있게 한다. 값이 없으면 기존과 같은 2.
sed -i 's|session_options.SetIntraOpNumThreads(2);|{ const char* t = std::getenv("ORT_THREADS"); session_options.SetIntraOpNumThreads(t ? std::atoi(t) : 2); }|' Detector.cpp
sed -i '1i #include <cstdlib>' Detector.cpp
grep -q ORT_THREADS Detector.cpp || { echo "패치 실패: Detector.cpp"; exit 1; }

# 2) 벤치마크 프로그램
cat > bench.cpp <<'EOF_BENCH'
// bench.cpp — 카메라·GPS·차체 없이 Detector 단독 성능을 재는 도구
// 사용: ./bench 모델.onnx 영상.mp4 [측정초=30] [라벨=run]
#include "Detector.h"
#include <opencv2/opencv.hpp>
#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

static double readTempC() {
    FILE* f = std::fopen("/sys/class/thermal/thermal_zone0/temp", "r");
    if (!f) return -1.0;
    int milli = -1000;
    if (std::fscanf(f, "%d", &milli) != 1) milli = -1000;
    std::fclose(f);
    return milli / 1000.0;
}

static std::string readThrottled() {
    FILE* p = popen("vcgencmd get_throttled 2>/dev/null", "r");
    if (!p) return "n/a";
    char buf[128] = {0};
    std::string out;
    if (std::fgets(buf, sizeof(buf), p)) out = buf;
    pclose(p);
    const auto pos = out.find('=');
    if (pos != std::string::npos) out = out.substr(pos + 1);
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
    return out.empty() ? "n/a" : out;
}

static double cpuSeconds() {
    rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_utime.tv_sec + ru.ru_utime.tv_usec / 1e6 +
           ru.ru_stime.tv_sec + ru.ru_stime.tv_usec / 1e6;
}

static double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[static_cast<size_t>(p * (v.size() - 1))];
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: " << argv[0] << " model.onnx video.mp4 [seconds=30] [label=run]\n";
        return 1;
    }
    const std::string model = argv[1];
    const std::string video = argv[2];
    const double seconds = (argc > 3) ? std::atof(argv[3]) : 30.0;
    const std::string label = (argc > 4) ? argv[4] : "run";
    const char* thEnv = std::getenv("ORT_THREADS");
    const int threads = thEnv ? std::atoi(thEnv) : 2;

    if (!std::ifstream(model).good()) {
        std::cerr << "모델 파일을 열 수 없음: " << model << "\n";
        return 2;
    }

    // 차량 파이프라인과 같은 프레임 크기. 영상은 미리 메모리에 올려서
    // 디스크 읽기·디코딩 시간이 측정에 섞이지 않게 한다.
    constexpr int W = 448, H = 336;
    constexpr size_t MAX_FRAMES = 300;

    cv::VideoCapture cap(video);
    if (!cap.isOpened()) {
        std::cerr << "영상을 열 수 없음: " << video << "\n";
        return 3;
    }
    std::vector<cv::Mat> frames;
    {
        cv::Mat src;
        while (frames.size() < MAX_FRAMES && cap.read(src)) {
            cv::Mat r;
            cv::resize(src, r, cv::Size(W, H));
            frames.push_back(r);
        }
    }
    if (frames.empty()) {
        std::cerr << "영상에서 프레임을 읽지 못함\n";
        return 4;
    }

    Detector detector(model, 0.25f, 0.50f);
    std::vector<cv::Point2f> centers;
    std::vector<cv::Rect> boxes;
    std::vector<float> confs;

    for (int i = 0; i < 10; ++i)  // 워밍업(측정 제외)
        detector.detectMultiplePersons(frames[i % frames.size()], centers, boxes, confs);

    std::vector<double> lat;
    lat.reserve(8192);
    size_t detTotal = 0, idx = 0;

    const double tempStart = readTempC();
    double tempMax = tempStart;
    const auto wall0 = Clock::now();
    const double cpu0 = cpuSeconds();
    auto lastTemp = wall0;

    while (true) {
        const auto t0 = Clock::now();
        detector.detectMultiplePersons(frames[idx], centers, boxes, confs);
        const auto t1 = Clock::now();
        lat.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        detTotal += boxes.size();
        idx = (idx + 1) % frames.size();

        if (std::chrono::duration<double>(t1 - lastTemp).count() >= 2.0) {
            tempMax = std::max(tempMax, readTempC());
            lastTemp = t1;
        }
        if (std::chrono::duration<double>(t1 - wall0).count() >= seconds) break;
    }

    const double wall = std::chrono::duration<double>(Clock::now() - wall0).count();
    const double cpuCores = (cpuSeconds() - cpu0) / wall;
    tempMax = std::max(tempMax, readTempC());
    const std::string thr = readThrottled();

    double sum = 0;
    for (double x : lat) sum += x;
    const double mean = sum / lat.size();
    const double fps = lat.size() / wall;
    const double p50 = percentile(lat, 0.50), p95 = percentile(lat, 0.95);
    const double mx = *std::max_element(lat.begin(), lat.end());

    std::printf("\n== %s | threads=%d | %zu frames in %.1fs ==\n", label.c_str(), threads, lat.size(), wall);
    std::printf("FPS %.2f | latency mean %.1f / p50 %.1f / p95 %.1f / max %.1f ms\n", fps, mean, p50, p95, mx);
    std::printf("CPU %.2f cores | temp %.1f -> max %.1f C | throttled %s | avg detections/frame %.2f\n",
                cpuCores, tempStart, tempMax, thr.c_str(), static_cast<double>(detTotal) / lat.size());
    std::printf("CSV,%s,%d,%zu,%.2f,%.1f,%.1f,%.1f,%.1f,%.2f,%.1f,%.1f,%s\n", label.c_str(), threads,
                lat.size(), fps, mean, p50, p95, mx, cpuCores, tempStart, tempMax, thr.c_str());
    return 0;
}
EOF_BENCH

# 3) 실행 스크립트: 빌드(O0=방학 때와 같은 옵션 / O2) 후 스레드 수별로 측정
cat > run_bench.sh <<'EOF_RUN'
#!/bin/bash
# 사용법: ./run_bench.sh 영상.mp4 [측정초=30] [모델=S1_HN2_U8_E7_320_Q3Q4_INT8.onnx]
set -e
cd "$(dirname "$0")"
VIDEO="${1:?영상 파일 경로를 넣어주세요}"
SECS="${2:-30}"
MODEL="${3:-S1_HN2_U8_E7_320_Q3Q4_INT8.onnx}"
[ -f "$MODEL" ] || { echo "모델 없음: $MODEL"; exit 1; }
[ -f "$VIDEO" ] || { echo "영상 없음: $VIDEO"; exit 1; }
export LD_LIBRARY_PATH="$PWD/onnxruntime/lib:$LD_LIBRARY_PATH"

LIBS="$(pkg-config --cflags --libs opencv4) -I./onnxruntime/include -I./onnxruntime/include/onnxruntime/core/session -L./onnxruntime/lib -lonnxruntime -lpthread"
echo ">> 빌드: bench_O0(방학 때와 같은 옵션), bench_O2(-O2)"
g++ -std=c++17 bench.cpp Detector.cpp -o bench_O0 $LIBS
g++ -std=c++17 -O2 bench.cpp Detector.cpp -o bench_O2 $LIBS

cooldown() {  # 앞 측정의 열이 다음 측정에 영향을 주지 않게 50도 아래로 식힌다(최대 5분)
  for i in $(seq 1 60); do
    t=$(vcgencmd measure_temp | tr -dc '0-9.')
    if awk "BEGIN{exit !($t < 50)}"; then return; fi
    sleep 5
  done
}

OUT=bench_results.csv
echo "label,threads,frames,fps,mean_ms,p50_ms,p95_ms,max_ms,cpu_cores,temp_start,temp_max,throttled" > "$OUT"
run() {  # run 라벨 실행파일 스레드수
  cooldown
  ORT_THREADS=$3 ./$2 "$MODEL" "$VIDEO" "$SECS" "$1" | tee -a bench_log.txt | grep '^CSV,' | sed 's/^CSV,//' >> "$OUT"
}
run base_O0_t2 bench_O0 2
run O2_t2 bench_O2 2
run O2_t3 bench_O2 3
run O2_t4 bench_O2 4

echo; echo "===== 결과 ($OUT) ====="
column -s, -t "$OUT"
EOF_RUN
chmod +x run_bench.sh

git add Detector.cpp bench.cpp run_bench.sh
git commit -q -m "bench tools + ORT_THREADS env (optimize branch start)" || true

echo
echo "완료: $DST/rc_car_cpp"
echo "다음: 영상을 $DST/rc_car_cpp 에 넣고  ./run_bench.sh 영상.mp4 30"
