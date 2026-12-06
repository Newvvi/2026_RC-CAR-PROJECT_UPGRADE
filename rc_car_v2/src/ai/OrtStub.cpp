// Used when the build has no ONNX Runtime: AI reports ABSENT ("runtime not built"), everything else runs.
#include "InferenceEngine.h"

namespace rc::ai {

std::unique_ptr<InferenceEngine> makeOrtEngine() { return nullptr; }
bool ortAvailable() { return false; }

}  // namespace rc::ai
