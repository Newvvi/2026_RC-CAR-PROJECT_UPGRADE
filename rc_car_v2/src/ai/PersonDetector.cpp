#include "PersonDetector.h"

#include "core/Clock.h"

#include <algorithm>
#include <chrono>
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
    if (!engine_->load(spec_, error)) return false;

    // V3: model card, thresholds and the fused preprocessor (all cheap; runs on the loader thread).
    const cv::Size in = engine_->inputSize();
    card_ = resolveModelCard(spec_);
    if (card_.origin != "config" && (card_.inputW != in.width || card_.inputH != in.height)) {
        error = "model card (" + card_.origin + ") input " + std::to_string(card_.inputW) + "x" +
                std::to_string(card_.inputH) + " != model input " + std::to_string(in.width) + "x" + std::to_string(in.height);
        return false;
    }
    if (card_.inputW != in.width || card_.inputH != in.height) {   // config values, overridden by the ONNX shape
        card_.inputW = in.width;
        card_.inputH = in.height;
        if (spec_.expectedN <= 0) card_.expectedN = expectedOutputs(in.width, in.height, card_.strides);
    }
    thr_ = effectiveThresholds(spec_, card_, kDefaultFootErr);
    decodeSpec_ = spec_;
    decodeSpec_.confThreshold = std::min(thr_.low, thr_.op);
    pre_.configure(spec_);
    cands_.reserve(512);
    removed_.reserve(512);
    keep_.reserve(static_cast<std::size_t>(std::max(1, spec_.maxDetections)));
    outputCount_ = 0;
    prepared_ = false;
    return true;
}

LetterboxPlan PersonDetector::plan(cv::Size frame, cv::Rect roi) const {
    return makeLetterboxPlan(frame, inputSize(), spec_.letterbox, roi);
}

bool PersonDetector::preprocess(const cv::Mat& frame, const LetterboxPlan& p, std::string& error) {
    prepared_ = false;
    if (!engine_) {
        error = "inference runtime not built";
        return false;
    }
    if (p.dst != engine_->inputSize()) {
        error = "letterbox plan does not match the model input";
        return false;
    }
    float* in = engine_->inputBuffer();
    if (!in) {
        error = "engine has no input buffer (model not loaded)";
        return false;
    }
    const auto t0 = Clock::now();
    if (!pre_.run(frame, p, in)) {
        error = "frame does not match the letterbox plan";
        return false;
    }
    lastPreMs_ = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    prepared_ = true;
    return true;
}

bool PersonDetector::inferAndDecode(const LetterboxPlan& p, DetBatch& out, std::string& error) {
    out.count = 0;
    if (!prepared_) {
        error = "preprocess() must run before inferAndDecode()";
        return false;
    }
    prepared_ = false;
    const auto t1 = Clock::now();
    if (!engine_->runInPlace(error)) return false;
    const auto t2 = Clock::now();
    if (!decoder_(engine_->outputs(), decodeSpec_, cands_, error)) return false;
    nmsInto(cands_, spec_.nmsIou, std::min(spec_.maxDetections, DetBatch::kMaxDets), keep_, removed_);
    const std::uint8_t roiFlag = p.fullFrame() ? 0 : kDetFromRoi;
    std::uint16_t n = 0;
    for (const auto& d : keep_) {
        std::uint8_t edges = 0;
        const cv::Rect2f r = planToFrame(d.box, p, &edges);
        Det& o = out.dets[n++];
        o.x1 = r.x;
        o.y1 = r.y;
        o.x2 = r.x + r.width;
        o.y2 = r.y + r.height;
        o.score = d.score;
        o.flags = static_cast<std::uint8_t>(edges | roiFlag);
    }
    out.count = n;
    out.opThr = thr_.op;
    out.thrLow = thr_.low;
    out.footErr = thr_.footErr;
    out.frameW = static_cast<std::uint16_t>(p.frame.width);
    out.frameH = static_cast<std::uint16_t>(p.frame.height);
    out.roiMode = p.fullFrame() ? 0 : 1;
    const auto t3 = Clock::now();
    out.preMs = static_cast<float>(lastPreMs_);
    out.inferMs = static_cast<float>(std::chrono::duration<double, std::milli>(t2 - t1).count());
    out.postMs = static_cast<float>(std::chrono::duration<double, std::milli>(t3 - t2).count());
    return true;
}

bool PersonDetector::fillPad() {
    float* in = engine_ ? engine_->inputBuffer() : nullptr;
    if (!in) return false;
    const cv::Size s = engine_->inputSize();
    // Grey pad-valued image: the same value the letterbox border gets.
    cv::Mat grey(s, CV_8UC3, cv::Scalar::all(std::clamp(spec_.padValue, 0, 255)));
    return pre_.run(grey, makeLetterboxPlan(s, s, spec_.letterbox), in);
}

bool PersonDetector::warmup(int runs, std::string& error) {
    if (!fillPad()) {
        error = "model not loaded";
        return false;
    }
    for (int i = 0; i < runs; ++i)
        if (!engine_->runInPlace(error)) return false;
    return true;
}

bool PersonDetector::validateContract(std::string& error, std::string* note) {
    if (!fillPad()) {
        error = "model not loaded";
        return false;
    }
    if (!engine_->runInPlace(error)) {
        error = "dry run failed: " + error;
        return false;
    }
    if (!decoder_(engine_->outputs(), decodeSpec_, cands_, error)) return false;   // names, [N,4], sizes
    const Tensor* scores = findOutput(engine_->outputs(), spec_.scoresOutput, 1);
    outputCount_ = scores ? static_cast<int>(scores->data.size()) : 0;
    std::string info;
    const bool plausible = plausibleOutputs(outputCount_, card_.inputW, card_.inputH, info);
    if (card_.expectedN > 0 && outputCount_ != card_.expectedN) {
        error = "output count N=" + std::to_string(outputCount_) + " != expected " + std::to_string(card_.expectedN) +
                " (" + card_.origin + ")";
        return false;
    }
    if (note) *note = info + (plausible ? "" : " [unknown head layout]") + (engine_->zeroCopy() ? ", zero-copy" : "");
    return true;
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
