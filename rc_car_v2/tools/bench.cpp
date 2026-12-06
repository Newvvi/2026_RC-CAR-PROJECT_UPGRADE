// rc_bench: latency of each configured model on the same input (A/B model comparison).
//   rc_bench [--config PATH] [--models a,b] [--iters N] [--warmup N] [--image PATH]
// Without --image a synthetic 448x336 frame is used (timing only; detections meaningless).
#include "ai/InferenceEngine.h"
#include "ai/PersonDetector.h"
#include "app/AppConfig.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <opencv2/imgcodecs.hpp>
#include <sstream>

int main(int argc, char** argv) {
    std::string configPath, modelList, imagePath;
    int iters = 100, warmup = 10;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--config") configPath = argv[i + 1];
        else if (a == "--models") modelList = argv[i + 1];
        else if (a == "--iters") iters = std::atoi(argv[i + 1]);
        else if (a == "--warmup") warmup = std::atoi(argv[i + 1]);
        else if (a == "--image") imagePath = argv[i + 1];
    }
    if (!rc::ai::ortAvailable()) {
        std::fprintf(stderr, "built without ONNX Runtime\n");
        return 1;
    }
    rc::AppConfig cfg;
    std::string err;
    if (configPath.empty()) configPath = rc::findDefaultConfig(argv[0]);
    if (!rc::loadAppConfig(configPath, cfg, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    std::vector<std::string> names;
    if (modelList.empty()) {
        for (const auto& kv : cfg.models) names.push_back(kv.first);
    } else {
        std::stringstream ss(modelList);
        for (std::string n; std::getline(ss, n, ',');) names.push_back(n);
    }
    cv::Mat frame = imagePath.empty() ? cv::Mat(336, 448, CV_8UC3, cv::Scalar(90, 120, 150)) : cv::imread(imagePath);
    if (frame.empty()) {
        std::fprintf(stderr, "cannot read %s\n", imagePath.c_str());
        return 1;
    }
    std::printf("%-22s %-10s %8s %8s %8s %8s %8s %6s\n", "model", "input", "pre", "infer", "post", "p50", "p95", "dets");
    for (const auto& name : names) {
        const auto it = cfg.models.find(name);
        if (it == cfg.models.end()) {
            std::printf("%-22s unknown model\n", name.c_str());
            continue;
        }
        rc::ai::PersonDetector det(rc::ai::makeOrtEngine(), it->second);
        if (!det.load(err)) {
            std::printf("%-22s load failed: %s\n", name.c_str(), err.c_str());
            continue;
        }
        std::vector<rc::ai::Detection> out;
        rc::ai::Timing t;
        for (int i = 0; i < warmup; ++i) det.detect(frame, out, t, err);
        std::vector<double> total;
        double pre = 0, inf = 0, post = 0;
        for (int i = 0; i < iters; ++i) {
            if (!det.detect(frame, out, t, err)) {
                std::printf("%-22s inference failed: %s\n", name.c_str(), err.c_str());
                break;
            }
            pre += t.preMs;
            inf += t.inferMs;
            post += t.postMs;
            total.push_back(t.totalMs());
        }
        if (total.empty()) continue;
        std::sort(total.begin(), total.end());
        const double n = static_cast<double>(total.size());
        const auto in = det.inputSize();
        std::printf("%-22s %4dx%-5d %8.2f %8.2f %8.2f %8.2f %8.2f %6zu\n", name.c_str(), in.width, in.height, pre / n,
                    inf / n, post / n, total[total.size() / 2], total[std::min(total.size() - 1, total.size() * 95 / 100)],
                    out.size());
    }
    return 0;
}
