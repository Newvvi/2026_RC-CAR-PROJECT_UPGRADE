#pragma once
// Runtime-agnostic inference interface. ONNX Runtime is one implementation (OrtEngine.cpp);
// other backends (e.g. TFLite, NCNN, Hailo) can be added without touching the pipeline.
#include "ModelSpec.h"

#include <cstdint>
#include <memory>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace rc::ai {

struct Tensor {
    std::string name;
    std::vector<std::int64_t> shape;
    std::vector<float> data;
};

class InferenceEngine {
public:
    virtual ~InferenceEngine() = default;
    // Never throws; returns false with a message.
    virtual bool load(const ModelSpec& spec, std::string& error) = 0;
    virtual cv::Size inputSize() const = 0;   // resolved (model shape or spec)
    virtual bool run(const std::vector<float>& input, std::vector<Tensor>& outputs, std::string& error) = 0;
    virtual std::string describe() const = 0;
};

// nullptr when the binary was built without ONNX Runtime.
std::unique_ptr<InferenceEngine> makeOrtEngine();
bool ortAvailable();

}  // namespace rc::ai
