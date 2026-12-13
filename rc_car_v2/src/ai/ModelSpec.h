#pragma once
// Everything needed to run a detection model, loaded from config.json ("ai.models.<name>").
// Swapping models = editing config; no rebuild.
#include <string>
#include <vector>

namespace rc::ai {

struct ModelSpec {
    std::string name;
    std::string path;                 // absolute (resolved against the config file directory)
    std::string sha256;               // optional, verified in Phase 3

    // Input
    int inputWidth = 448, inputHeight = 336;
    bool inputFromModel = true;       // prefer the static shape stored in the ONNX file
    bool letterbox = true;            // keep aspect ratio + pad; false = stretch resize
    int padValue = 114;
    bool rgb = true;                  // model expects RGB (camera gives BGR)
    double scale = 1.0 / 255.0;
    std::string interpolation = "linear";   // linear | area | nearest | cubic

    // Output
    std::string outputFormat = "boxes_scores_xyxy";   // boxes [1,N,4] (input px, x1y1x2y2) + scores [1,N]
    std::string boxesOutput = "boxes", scoresOutput = "scores";   // names; falls back to output index 0/1
    float confThreshold = 0.25f;
    float nmsIou = 0.50f;
    int maxDetections = 100;

    // Runtime
    int intraThreads = 2, interThreads = 1;
    bool allowSpinning = false;       // false: idle ORT threads do not burn CPU
    std::string provider = "cpu";     // cpu | xnnpack (falls back to cpu if the EP cannot be registered)

    // V3 (ARCHITECTURE_V3 §6.4). Defaults keep the V2 behaviour (one threshold = confThreshold).
    float opThr = -1.f;               // high-confidence threshold; < 0: model card op_thr, else confThreshold
    float thrLow = 0.10f;             // ByteTrack second-stage threshold (detections between thrLow and opThr)
    std::string cardPath;             // explicit "<model>.card.json" (default: next to the .onnx file)
    int expectedN = 0;                // expected output count N; 0 = from the card / strides
    std::vector<int> strides;         // head strides, e.g. {8, 16, 32}; empty = unknown
};

}  // namespace rc::ai
