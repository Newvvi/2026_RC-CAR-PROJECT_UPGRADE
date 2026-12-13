#pragma once
// preprocess -> engine -> decoder(outputFormat) -> NMS -> unletterbox
#include "DetBatch.h"
#include "InferenceEngine.h"
#include "ModelCard.h"
#include "Preprocess.h"

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace rc::ai {

struct Timing {
    double preMs = 0, inferMs = 0, postMs = 0;
    double totalMs() const { return preMs + inferMs + postMs; }
};

// Turns raw outputs into candidates in model-input pixel coordinates (before NMS).
using Decoder = std::function<bool(const std::vector<Tensor>&, const ModelSpec&, std::vector<Detection>&, std::string&)>;

// Registry keyed by ModelSpec::outputFormat. Add new model families here.
const std::map<std::string, Decoder>& decoders();

class PersonDetector {
public:
    PersonDetector(std::unique_ptr<InferenceEngine> engine, ModelSpec spec);
    bool load(std::string& error);
    // V2 reference path (bench, tests): letterbox + makeInputTensor + run + NMS at spec.confThreshold.
    bool detect(const cv::Mat& bgr, std::vector<Detection>& out, Timing& timing, std::string& error);
    const ModelSpec& spec() const { return spec_; }
    std::string describe() const { return engine_ ? engine_->describe() : "none"; }
    cv::Size inputSize() const { return engine_ ? engine_->inputSize() : cv::Size(); }

    // ---- V3 split path (ARCHITECTURE_V3 §6.3): preprocess while the frame slot is referenced, release the slot,
    // then infer. Decodes at min(low, op) and runs NMS over that union; out.dets keep frame coordinates.
    LetterboxPlan plan(cv::Size frame, cv::Rect roi = {}) const;
    bool preprocess(const cv::Mat& frame, const LetterboxPlan& plan, std::string& error);
    bool inferAndDecode(const LetterboxPlan& plan, DetBatch& out, std::string& error);
    // Dry run on a pad-valued input: checks boxes/scores and N against the card (or the known head layouts).
    bool validateContract(std::string& error, std::string* note = nullptr);
    bool warmup(int runs, std::string& error);
    const ModelCard& card() const { return card_; }
    const Thresholds& thresholds() const { return thr_; }
    int outputCount() const { return outputCount_; }   // N, known after validateContract()
    bool zeroCopy() const { return engine_ && engine_->zeroCopy(); }
    FusedPreprocessor& preprocessor() { return pre_; }

private:
    bool fillPad();

    std::unique_ptr<InferenceEngine> engine_;
    ModelSpec spec_;
    ModelSpec decodeSpec_;   // spec_ with confThreshold = min(low, op)
    Decoder decoder_;
    std::vector<float> input_;
    std::vector<Tensor> outputs_;
    // V3 state, reused across frames (no per-frame allocation once warmed up)
    ModelCard card_;
    Thresholds thr_;
    FusedPreprocessor pre_;
    std::vector<Detection> cands_, keep_;
    std::vector<std::uint8_t> removed_;
    int outputCount_ = 0;
    double lastPreMs_ = 0;
    bool prepared_ = false;
};

}  // namespace rc::ai
