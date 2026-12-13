// Default (copying) implementation of the V3 in-place API for backends that only implement run().
#include "InferenceEngine.h"

namespace rc::ai {

float* InferenceEngine::inputBuffer() {
    const cv::Size s = inputSize();
    fallbackIn_.resize(static_cast<std::size_t>(3) * static_cast<std::size_t>(s.area()));
    return fallbackIn_.data();
}

bool InferenceEngine::runInPlace(std::string& error) {
    const cv::Size s = inputSize();
    if (fallbackIn_.size() != static_cast<std::size_t>(3) * static_cast<std::size_t>(s.area()) || fallbackIn_.empty()) {
        error = "input buffer not prepared (call inputBuffer() first)";
        return false;
    }
    return run(fallbackIn_, fallbackOut_, error);
}

}  // namespace rc::ai
