#include "PersonDetector.h"

#include "core/Clock.h"

#include <cmath>

namespace rc::ai {
namespace {

const Tensor* findOutput(const std::vector<Tensor>& outs, const std::string& name, std::size_t fallbackIndex) {
    for (const auto& t : outs)
        if (t.name == name) return &t;
    return fallbackIndex < outs.size() ? &outs[fallbackIndex] : nullptr;
}

// TAIL004 / R46 / S1 family: boxes [1,N,4] x1y1x2y2 in input pixels, scores [1,N] already sigmoid'ed.
bool decodeBoxesScoresXyxy(const std::vector<Tensor>& outs, const ModelSpec& spec, std::vector<Detection>& cands,
                           std::string& error) {
    const Tensor* boxes = findOutput(outs, spec.boxesOutput, 0);
    const Tensor* scores = findOutput(outs, spec.scoresOutput, 1);
    if (!boxes || !scores || boxes == scores) {
        error = "model must have distinct boxes and scores outputs";
        return false;
    }
    if (boxes->shape.empty() || boxes->shape.back() != 4) {
        error = "boxes output must be [..., N, 4]";
        return false;
    }
    const std::size_t n = scores->data.size();
    if (boxes->data.size() != n * 4) {
        error = "boxes/scores size mismatch (" + std::to_string(boxes->data.size()) + " vs 4x" + std::to_string(n) + ")";
        return false;
    }
    cands.clear();
    for (std::size_t i = 0; i < n; ++i) {
        const float s = scores->data[i];
        if (!(s >= spec.confThreshold)) continue;   // also rejects NaN
        const float* b = &boxes->data[i * 4];
        if (!std::isfinite(b[0] + b[1] + b[2] + b[3])) continue;
        const float w = b[2] - b[0], h = b[3] - b[1];
        if (w <= 1.f || h <= 1.f) continue;
        cands.push_back({cv::Rect2f(b[0], b[1], w, h), s});
    }
    return true;
}

}  // namespace

const std::map<std::string, Decoder>& decoders() {
    static const std::map<std::string, Decoder> table = {
        {"boxes_scores_xyxy", decodeBoxesScoresXyxy},
    };
    return table;
}

PersonDetector::PersonDetector(std::unique_ptr<InferenceEngine> engine, ModelSpec spec)
    : engine_(std::move(engine)), spec_(std::move(spec)) {}

bool PersonDetector::load(std::string& error) {
    if (!engine_) {
        error = "inference runtime not built (rebuild with ONNX Runtime)";
        return false;
    }
    const auto it = decoders().find(spec_.outputFormat);
    if (it == decoders().end()) {
        error = "unknown output_format '" + spec_.outputFormat + "'";
        return false;
    }
    decoder_ = it->second;
    return engine_->load(spec_, error);
}

bool PersonDetector::detect(const cv::Mat& bgr, std::vector<Detection>& out, Timing& timing, std::string& error) {
    out.clear();
    timing = {};
    if (bgr.empty() || bgr.type() != CV_8UC3) {
        error = "expected non-empty CV_8UC3 frame";
        return false;
    }
    auto t0 = Clock::now();
    LetterboxInfo info;
    makeInputTensor(bgr, spec_, engine_->inputSize(), input_, info);
    auto t1 = Clock::now();
    if (!engine_->run(input_, outputs_, error)) return false;
    auto t2 = Clock::now();
    std::vector<Detection> cands;
    if (!decoder_(outputs_, spec_, cands, error)) return false;
    out = nms(std::move(cands), spec_.nmsIou, spec_.maxDetections);
    for (auto& d : out) d.box = unletterbox(d.box, info);
    auto t3 = Clock::now();
    auto ms = [](Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    timing = {ms(t0, t1), ms(t1, t2), ms(t2, t3)};
    return true;
}

}  // namespace rc::ai
