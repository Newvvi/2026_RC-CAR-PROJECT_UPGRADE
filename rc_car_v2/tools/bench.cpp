// rc_bench: latency (and optional agreement vs a reference model) for configured or ad-hoc models.
//   rc_bench [--config PATH] [--models a,b | --onnx f1.onnx,f2.onnx] [--template NAME]
//            [--provider cpu|xnnpack] [--threads N] [--iters N] [--warmup N]
//            [--image PATH | --images DIR] [--ref MODEL_OR_ONNX] [--csv]
// --onnx entries use the pre/postprocess of --template (default: first configured model).
// Without an image a synthetic 448x336 frame is used (timing only).
// With --images + --ref, per candidate: detections matched to the reference's (IoU >= 0.5) over all images.
#include "ai/InferenceEngine.h"
#include "ai/PersonDetector.h"
#include "app/AppConfig.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <opencv2/imgcodecs.hpp>
#include <sstream>

namespace {
std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> v;
    std::stringstream ss(s);
    for (std::string n; std::getline(ss, n, ',');) if (!n.empty()) v.push_back(n);
    return v;
}
float iou(const cv::Rect2f& a, const cv::Rect2f& b) {
    const float i = (a & b).area();
    const float u = a.area() + b.area() - i;
    return u > 0 ? i / u : 0.f;
}
}  // namespace

int main(int argc, char** argv) {
    std::string configPath, modelList, onnxList, tmpl, imagePath, imageDir, ref, provider;
    int iters = 100, warmup = 10, threads = 0;
    bool csv = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--csv") { csv = true; continue; }
        if (i + 1 >= argc) break;
        const std::string v = argv[++i];
        if (a == "--config") configPath = v;
        else if (a == "--models") modelList = v;
        else if (a == "--onnx") onnxList = v;
        else if (a == "--template") tmpl = v;
        else if (a == "--provider") provider = v;
        else if (a == "--threads") threads = std::atoi(v.c_str());
        else if (a == "--iters") iters = std::atoi(v.c_str());
        else if (a == "--warmup") warmup = std::atoi(v.c_str());
        else if (a == "--image") imagePath = v;
        else if (a == "--images") imageDir = v;
        else if (a == "--ref") ref = v;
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
    auto specFor = [&](const std::string& key, rc::ai::ModelSpec& out) {
        if (key.size() > 5 && key.substr(key.size() - 5) == ".onnx") {
            const auto t = cfg.models.find(tmpl.empty() ? cfg.models.begin()->first : tmpl);
            if (t == cfg.models.end()) return false;
            out = t->second;
            out.name = std::filesystem::path(key).stem().string();
            out.path = key;
            out.sha256.clear();
            out.inputFromModel = true;
            return true;
        }
        const auto it = cfg.models.find(key);
        if (it == cfg.models.end()) return false;
        out = it->second;
        return true;
    };
    std::vector<std::string> names = split(onnxList.empty() ? modelList : onnxList);
    if (names.empty()) for (const auto& kv : cfg.models) names.push_back(kv.first);

    std::vector<cv::Mat> frames;
    if (!imageDir.empty()) {
        std::vector<std::string> files;
        for (const auto& e : std::filesystem::directory_iterator(imageDir)) files.push_back(e.path().string());
        std::sort(files.begin(), files.end());
        for (const auto& f : files) { cv::Mat m = cv::imread(f); if (!m.empty()) frames.push_back(m); }
    } else if (!imagePath.empty()) {
        cv::Mat m = cv::imread(imagePath);
        if (!m.empty()) frames.push_back(m);
    } else {
        frames.emplace_back(336, 448, CV_8UC3, cv::Scalar(90, 120, 150));
    }
    if (frames.empty()) {
        std::fprintf(stderr, "no readable image\n");
        return 1;
    }
    auto build = [&](const std::string& key, rc::ai::PersonDetector*& det, std::unique_ptr<rc::ai::PersonDetector>& holder) {
        rc::ai::ModelSpec s;
        if (!specFor(key, s)) return std::string("unknown model");
        if (!provider.empty()) s.provider = provider;
        if (threads > 0) s.intraThreads = threads;
        holder = std::make_unique<rc::ai::PersonDetector>(rc::ai::makeOrtEngine(), s);
        std::string e;
        if (!holder->load(e)) return "load failed: " + e;
        det = holder.get();
        return std::string();
    };

    // Reference detections per frame (reference always runs with the config/template runtime, CPU).
    std::vector<std::vector<rc::ai::Detection>> refDets;
    if (!ref.empty() && frames.size() > 0) {
        rc::ai::ModelSpec s;
        if (!specFor(ref, s)) { std::fprintf(stderr, "unknown --ref\n"); return 1; }
        rc::ai::PersonDetector rd(rc::ai::makeOrtEngine(), s);
        if (!rd.load(err)) { std::fprintf(stderr, "ref: %s\n", err.c_str()); return 1; }
        rc::ai::Timing t;
        for (const auto& f : frames) { std::vector<rc::ai::Detection> o; rd.detect(f, o, t, err); refDets.push_back(o); }
    }

    if (csv) std::printf("model,input,provider,threads,infer_ms,p50_ms,p95_ms,fps,dets,ref_tp,ref_fp,ref_fn\n");
    else std::printf("%-34s %-9s %-8s %2s %8s %8s %8s %6s %6s %s\n", "model", "input", "provider", "T", "infer", "p50", "p95", "fps", "dets", "agreement");
    for (const auto& name : names) {
        std::unique_ptr<rc::ai::PersonDetector> holder;
        rc::ai::PersonDetector* det = nullptr;
        const std::string bad = build(name, det, holder);
        if (!bad.empty()) { std::printf("%-34s %s\n", name.c_str(), bad.c_str()); continue; }
        std::vector<rc::ai::Detection> out;
        rc::ai::Timing t;
        for (int i = 0; i < warmup; ++i) det->detect(frames[0], out, t, err);
        std::vector<double> total;
        double inf = 0;
        std::size_t dets = 0;
        for (int i = 0; i < iters; ++i) {
            if (!det->detect(frames[i % frames.size()], out, t, err)) {
                std::printf("%-34s inference failed: %s\n", name.c_str(), err.c_str());
                break;
            }
            inf += t.inferMs;
            total.push_back(t.totalMs());
            dets += out.size();
        }
        if (total.empty()) continue;
        std::sort(total.begin(), total.end());
        const double n = static_cast<double>(total.size());
        const double p50 = total[total.size() / 2], p95 = total[std::min(total.size() - 1, total.size() * 95 / 100)];
        int tp = 0, fp = 0, fn = 0;
        for (std::size_t k = 0; k < refDets.size(); ++k) {
            std::vector<rc::ai::Detection> c;
            det->detect(frames[k], c, t, err);
            std::vector<bool> used(refDets[k].size(), false);
            for (const auto& d : c) {
                int best = -1;
                float bi = 0.5f;
                for (std::size_t r = 0; r < refDets[k].size(); ++r)
                    if (!used[r] && iou(d.box, refDets[k][r].box) >= bi) { bi = iou(d.box, refDets[k][r].box); best = static_cast<int>(r); }
                if (best >= 0) { used[best] = true; ++tp; } else ++fp;
            }
            for (bool u : used) if (!u) ++fn;
        }
        const auto in = det->inputSize();
        const std::string d = det->describe();
        const std::string prov = d.find("XNNPACK") != std::string::npos ? "xnnpack" : "cpu";
        if (csv)
            std::printf("%s,%dx%d,%s,%d,%.2f,%.2f,%.2f,%.2f,%.2f,%d,%d,%d\n", name.c_str(), in.width, in.height, prov.c_str(),
                        det->spec().intraThreads, inf / n, p50, p95, 1000.0 / p50, dets / n, tp, fp, fn);
        else
            std::printf("%-34s %4dx%-4d %-8s %2d %8.2f %8.2f %8.2f %6.2f %6.2f %s\n", name.c_str(), in.width, in.height, prov.c_str(),
                        det->spec().intraThreads, inf / n, p50, p95, 1000.0 / p50, dets / n,
                        refDets.empty() ? "" : ("TP" + std::to_string(tp) + " FP" + std::to_string(fp) + " FN" + std::to_string(fn)).c_str());
    }
    return 0;
}
