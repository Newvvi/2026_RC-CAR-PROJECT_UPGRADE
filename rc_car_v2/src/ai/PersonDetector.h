#pragma once
// preprocess -> engine -> decoder(outputFormat) -> NMS -> unletterbox
#include "InferenceEngine.h"
#include "Preprocess.h"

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
    bool detect(const cv::Mat& bgr, std::vector<Detection>& out, Timing& timing, std::string& error);
    const ModelSpec& spec() const { return spec_; }
    std::string describe() const { return engine_ ? engine_->describe() : "none"; }
    cv::Size inputSize() const { return engine_ ? engine_->inputSize() : cv::Size(); }

private:
    std::unique_ptr<InferenceEngine> engine_;
    ModelSpec spec_;
    Decoder decoder_;
    std::vector<float> input_;
    std::vector<Tensor> outputs_;
};

}  // namespace rc::ai
