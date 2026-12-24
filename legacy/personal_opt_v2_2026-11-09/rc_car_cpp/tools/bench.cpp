// bench — 카메라·GPS·차체 없이 Detector 단독 성능을 재는 도구
// 사용: ./bench 모델.onnx 영상.mp4 [측정초=30] [라벨=run]
// 환경변수: ORT_THREADS(기본 2)  ORT_SPIN(0/1, 기본 0)  CV_THREADS(지정하지 않으면 OpenCV 기본값)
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
    return ru.ru_utime.tv_sec + ru.ru_utime.tv_usec / 1e6 + ru.ru_stime.tv_sec + ru.ru_stime.tv_usec / 1e6;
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
    const std::string model = argv[1], video = argv[2];
    const double seconds = (argc > 3) ? std::atof(argv[3]) : 30.0;
    const std::string label = (argc > 4) ? argv[4] : "run";
    const char* thEnv = std::getenv("ORT_THREADS");
    const char* spinEnv = std::getenv("ORT_SPIN");
    const char* cvEnv = std::getenv("CV_THREADS");
    const int threads = thEnv ? std::atoi(thEnv) : 2;
    const bool spin = spinEnv ? (std::atoi(spinEnv) != 0) : false;
    if (cvEnv) cv::setNumThreads(std::atoi(cvEnv));

    if (!std::ifstream(model).good()) { std::cerr << "모델 파일을 열 수 없음: " << model << "\n"; return 2; }

    constexpr int W = 448, H = 336;           // 차량 파이프라인과 같은 프레임 크기
    constexpr size_t MAX_FRAMES = 300;
    cv::VideoCapture cap(video);
    if (!cap.isOpened()) { std::cerr << "영상을 열 수 없음: " << video << "\n"; return 3; }
    std::vector<cv::Mat> frames;
    {
        cv::Mat src;
        while (frames.size() < MAX_FRAMES && cap.read(src)) {
            cv::Mat r;
            cv::resize(src, r, cv::Size(W, H));
            frames.push_back(r);
        }
    }
    if (frames.empty()) { std::cerr << "영상에서 프레임을 읽지 못함\n"; return 4; }

    Detector detector(model, 0.25f, 0.50f, threads, spin);
    if (!detector.ready()) { std::cerr << "모델 로드 실패\n"; return 5; }
    std::vector<cv::Point2f> centers;
    std::vector<cv::Rect> boxes;
    std::vector<float> confs;
    for (int i = 0; i < 10; ++i) detector.detectMultiplePersons(frames[i % frames.size()], centers, boxes, confs);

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
        if (std::chrono::duration<double>(t1 - lastTemp).count() >= 2.0) { tempMax = std::max(tempMax, readTempC()); lastTemp = t1; }
        if (std::chrono::duration<double>(t1 - wall0).count() >= seconds) break;
    }

    const double wall = std::chrono::duration<double>(Clock::now() - wall0).count();
    const double cpuCores = (cpuSeconds() - cpu0) / wall;
    tempMax = std::max(tempMax, readTempC());
    const std::string thr = readThrottled();
    double sum = 0;
    for (double x : lat) sum += x;
    const double mean = sum / lat.size(), fps = lat.size() / wall;
    const double p50 = percentile(lat, 0.5), p95 = percentile(lat, 0.95), mx = *std::max_element(lat.begin(), lat.end());

    std::printf("\n== %s | ort_threads=%d spin=%d cv_threads=%s | %zu frames in %.1fs ==\n", label.c_str(), threads, spin ? 1 : 0,
                cvEnv ? cvEnv : "default", lat.size(), wall);
    std::printf("FPS %.2f | latency mean %.1f / p50 %.1f / p95 %.1f / max %.1f ms\n", fps, mean, p50, p95, mx);
    std::printf("CPU %.2f cores | temp %.1f -> max %.1f C | throttled %s | avg detections/frame %.2f\n", cpuCores, tempStart,
                tempMax, thr.c_str(), static_cast<double>(detTotal) / lat.size());
    std::printf("CSV,%s,%d,%d,%s,%zu,%.2f,%.1f,%.1f,%.1f,%.1f,%.2f,%.1f,%.1f,%s\n", label.c_str(), threads, spin ? 1 : 0,
                cvEnv ? cvEnv : "default", lat.size(), fps, mean, p50, p95, mx, cpuCores, tempStart, tempMax, thr.c_str());
    return 0;
}
