// Used when the build has no ONNX Runtime: AI reports ABSENT ("runtime not built"), everything else runs.
#include "InferenceEngine.h"

namespace rc::ai {

std::unique_ptr<InferenceEngine> makeOrtEngine() { return nullptr; }
bool ortAvailable() { return false; }

bool configureOrtRuntime(const OrtRuntimeOptions&, std::string& info) {
    info = "onnxruntime not built";
    return false;
}

std::string ortRuntimeInfo() { return "not built"; }
bool ortSharedPool() { return false; }

}  // namespace rc::ai
