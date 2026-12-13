#pragma once
// Model card: per-model runtime facts that are not in the ONNX graph (ARCHITECTURE_V3 §6.4).
// Resolution order: "<model>.card.json" next to the model -> model zoo manifest.json entry -> config values.
#include "ModelSpec.h"

#include <string>
#include <vector>

namespace rc {
class Json;
}

namespace rc::ai {

struct ModelCard {
    std::string name, source;
    std::string origin = "config";   // card | manifest | config
    int inputW = 0, inputH = 0;
    std::vector<int> strides;        // empty = unknown
    int expectedN = 0;               // 0 = unknown
    float opThr = -1.f;              // < 0 = not given
    float thrLow = -1.f;
    float footErrMedian = -1.f;      // median |foot error| / box height (RESEARCH_SPEC §8)
    std::string sha256;
    double pi4P50Ms = 0.0;
};

// N = sum over strides of ceil-chain(W) * ceil-chain(H) (one ceil per stride-2 stage). 0 if invalid.
// 320x240 p3-p5 = 1580, 384x288 p3-p5 = 2268, 384x288 p2-p5 = 9180, 448x336 p3-p5 = 3094, 320x240 p2-p5 = 6380.
int expectedOutputs(int w, int h, const std::vector<int>& strides);

// N agrees with a known head layout (p3-p5 or p2-p5) for this input size. `note` describes the match.
bool plausibleOutputs(int n, int w, int h, std::string& note);

std::string cardPathFor(const std::string& modelPath);   // foo.onnx -> foo.card.json
bool parseModelCard(const Json& j, ModelCard& out);
ModelCard resolveModelCard(const ModelSpec& spec);

inline constexpr float kDefaultFootErr = 0.03f;   // used when the card has no foot_err_median

struct Thresholds {
    float op = 0.25f, low = 0.10f, footErr = kDefaultFootErr;
};
// op: config op_thr > card op_thr > confThreshold (V2). low: card > config, clamped to (0, op]. footErr: card > default.
Thresholds effectiveThresholds(const ModelSpec& spec, const ModelCard& card, float defaultFootErr);

}  // namespace rc::ai
