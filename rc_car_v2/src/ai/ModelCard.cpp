#include "ModelCard.h"

#include "core/Json.h"

#include <algorithm>
#include <filesystem>

namespace rc::ai {
namespace fs = std::filesystem;

int expectedOutputs(int w, int h, const std::vector<int>& strides) {
    if (w <= 0 || h <= 0 || strides.empty()) return 0;
    long n = 0;
    for (const int s : strides) {
        if (s < 2 || (s & (s - 1)) != 0) return 0;
        int cw = w, ch = h;
        for (int k = s; k > 1; k >>= 1) {   // every stride-2 stage rounds up
            cw = (cw + 1) / 2;
            ch = (ch + 1) / 2;
        }
        n += static_cast<long>(cw) * ch;
    }
    return static_cast<int>(n);
}

bool plausibleOutputs(int n, int w, int h, std::string& note) {
    const int p3 = expectedOutputs(w, h, {8, 16, 32});
    const int p2 = expectedOutputs(w, h, {4, 8, 16, 32});
    if (n == p3) {
        note = "N=" + std::to_string(n) + " (p3-p5)";
        return true;
    }
    if (n == p2) {
        note = "N=" + std::to_string(n) + " (p2-p5)";
        return true;
    }
    note = "N=" + std::to_string(n) + " matches neither p3-p5 (" + std::to_string(p3) + ") nor p2-p5 (" +
           std::to_string(p2) + ") for " + std::to_string(w) + "x" + std::to_string(h);
    return false;
}

std::string cardPathFor(const std::string& modelPath) {
    if (modelPath.empty()) return {};
    fs::path p(modelPath);
    p.replace_extension(".card.json");
    return p.string();
}

bool parseModelCard(const Json& j, ModelCard& c) {
    if (!j.isObject()) return false;
    c.name = j["name"].str(c.name);
    c.source = j["source"].str(c.source);
    if (j["input"].size() == 2) {
        c.inputW = j["input"].at(0).integer(c.inputW);
        c.inputH = j["input"].at(1).integer(c.inputH);
    }
    if (j["strides"].isArray()) {
        c.strides.clear();
        for (const auto& s : j["strides"].items()) c.strides.push_back(s.integer(0));
    }
    c.expectedN = j["expected_n"].integer(c.expectedN);
    c.opThr = static_cast<float>(j["op_thr"].num(c.opThr));
    c.thrLow = static_cast<float>(j["thr_low"].num(c.thrLow));
    c.footErrMedian = static_cast<float>(j["foot_err_median"].num(c.footErrMedian));
    c.sha256 = j["sha256"].str(c.sha256);
    c.pi4P50Ms = j["pi4_p50_ms"].num(c.pi4P50Ms);
    return true;
}

ModelCard resolveModelCard(const ModelSpec& spec) {
    ModelCard card;
    std::error_code ec;
    std::string err;
    const std::string cardPath = spec.cardPath.empty() ? cardPathFor(spec.path) : spec.cardPath;
    Json j;
    if (!cardPath.empty() && fs::exists(cardPath, ec) && Json::parseFile(cardPath, j, err) && parseModelCard(j, card)) {
        card.origin = "card";
    } else if (!spec.path.empty()) {
        // Model zoo layout: <zoo>/models/<file>.onnx with <zoo>/manifest.json listing "file": "models/<file>.onnx".
        const fs::path model(spec.path);
        const fs::path manifest = model.parent_path().parent_path() / "manifest.json";
        Json m;
        if (fs::exists(manifest, ec) && Json::parseFile(manifest.string(), m, err)) {
            for (const auto& e : m["models"].items()) {
                if (fs::path(e["file"].str()).filename() != model.filename()) continue;
                parseModelCard(e, card);   // same keys where present (input, sha256, pi4_p50_ms, op_thr ...)
                card.origin = "manifest";
                card.source = "manifest " + e["role"].str("entry");
                break;
            }
        }
    }
    if (card.name.empty()) card.name = spec.name;
    if (card.inputW <= 0 || card.inputH <= 0) {
        card.inputW = spec.inputWidth;
        card.inputH = spec.inputHeight;
    }
    if (card.sha256.empty()) card.sha256 = spec.sha256;
    if (card.strides.empty()) card.strides = spec.strides;
    if (spec.expectedN > 0) card.expectedN = spec.expectedN;
    if (card.expectedN <= 0 && !card.strides.empty()) card.expectedN = expectedOutputs(card.inputW, card.inputH, card.strides);
    return card;
}

Thresholds effectiveThresholds(const ModelSpec& spec, const ModelCard& card, float defaultFootErr) {
    Thresholds t;
    t.op = spec.opThr >= 0.f ? spec.opThr : (card.opThr >= 0.f ? card.opThr : spec.confThreshold);
    t.low = card.thrLow >= 0.f ? card.thrLow : spec.thrLow;
    t.low = std::clamp(t.low, 0.01f, std::max(0.01f, t.op));
    t.footErr = card.footErrMedian > 0.f ? card.footErrMedian : defaultFootErr;
    return t;
}

}  // namespace rc::ai
