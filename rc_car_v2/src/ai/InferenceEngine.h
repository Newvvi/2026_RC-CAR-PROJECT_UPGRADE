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

    // ---- V3 in-place path (ARCHITECTURE_V3 §6.3). The defaults adapt run(), so every backend supports it.
    // Engine-owned NCHW input buffer of 3 * inputSize().area() floats, valid after load(): fill it, then runInPlace().
    virtual float* inputBuffer();
    // Runs on inputBuffer(); results stay in outputs() until the next run. Never throws.
    virtual bool runInPlace(std::string& error);
    virtual const std::vector<Tensor>& outputs() const { return fallbackOut_; }
    // true: inputs and outputs are bound once (no per-run allocation or copy).
    virtual bool zeroCopy() const { return false; }

protected:
    std::vector<float> fallbackIn_;
    std::vector<Tensor> fallbackOut_;
};

// nullptr when the binary was built without ONNX Runtime.
std::unique_ptr<InferenceEngine> makeOrtEngine();
bool ortAvailable();

// Process-wide ONNX Runtime threading (ARCHITECTURE_V3 §4). Without this call every session keeps its own
// pool (V2 behaviour; bench and tests). With globalPool, one pool of intraThreads (the calling thread included)
// is shared by all sessions, its workers pinned round-robin to workerCores and named "ort-w<core>".
struct OrtRuntimeOptions {
    bool globalPool = true;
    int intraThreads = 3;
    std::vector<int> workerCores{2, 3};
    bool spin = false;
};
// Must run before the first engine loads. false (info says why) when ORT is not built or already initialised.
bool configureOrtRuntime(const OrtRuntimeOptions& options, std::string& info);
std::string ortRuntimeInfo();   // "per-session pools" | "global pool x3 workers on 2,3 (spin off)" | "not built"
// true once configureOrtRuntime() created the shared pool. Only then may models load on a background thread:
// per-session pools would inherit that thread's idle class and CPU0 affinity.
bool ortSharedPool();

}  // namespace rc::ai
