// Model contract (ARCHITECTURE_V3 §10): output count formula, model card parsing and the card -> manifest -> config
// fallback, effective thresholds, the boxes/scores decoder on NaN/inf/degenerate rows and the two-threshold split.
// With ONNX Runtime and the configured model files (on the Pi): every model's real I/O shapes match its card.
// Exit 77 (SKIP) when that part cannot run; the unit part must pass either way.
#include "TestUtil.h"
#include "ai/InferenceEngine.h"
#include "ai/ModelCard.h"
#include "ai/PersonDetector.h"
#include "app/AppConfig.h"
#include "core/Json.h"

#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <unistd.h>

namespace fs = std::filesystem;
using namespace rc::ai;

namespace {

void writeFile(const fs::path& p, const std::string& text) {
    fs::create_directories(p.parent_path());
    std::ofstream(p) << text;
}

const Tensor* byName(const std::vector<Tensor>& outs, const std::string& name, std::size_t fallback) {
    for (const Tensor& t : outs)
        if (t.name == name) return &t;
    return fallback < outs.size() ? &outs[fallback] : nullptr;
}

void unitPart() {
    // N formula (ARCHITECTURE_V3 §6.4)
    CHECK(expectedOutputs(320, 240, {8, 16, 32}) == 1580);
    CHECK(expectedOutputs(384, 288, {8, 16, 32}) == 2268);
    CHECK(expectedOutputs(384, 288, {4, 8, 16, 32}) == 9180);
    CHECK(expectedOutputs(448, 336, {8, 16, 32}) == 3094);
    CHECK(expectedOutputs(320, 240, {4, 8, 16, 32}) == 6380);
    CHECK(expectedOutputs(0, 240, {8, 16, 32}) == 0);
    CHECK(expectedOutputs(320, 240, {}) == 0);
    std::string note;
    CHECK(plausibleOutputs(1580, 320, 240, note));
    CHECK(plausibleOutputs(6380, 320, 240, note));
    CHECK(!plausibleOutputs(1581, 320, 240, note));
    CHECK_EQ_STR(cardPathFor("/a/b/model.onnx"), "/a/b/model.card.json");

    // card parsing: present fields override, missing ones keep defaults
    {
        rc::Json j;
        std::string err;
        CHECK(rc::Json::parse(R"({"name":"m","input":[320,240],"strides":[8,16,32],"expected_n":1580,
                                  "op_thr":0.3,"thr_low":0.12,"foot_err_median":0.05,"sha256":"ab","pi4_p50_ms":58.0})",
                              j, err));
        ModelCard c;
        CHECK(parseModelCard(j, c));
        CHECK(c.inputW == 320 && c.inputH == 240 && c.expectedN == 1580 && c.strides.size() == 3);
        CHECK_NEAR(c.opThr, 0.3, 1e-6);
        CHECK_NEAR(c.thrLow, 0.12, 1e-6);
        CHECK_NEAR(c.footErrMedian, 0.05, 1e-6);
        CHECK_NEAR(c.pi4P50Ms, 58.0, 1e-9);
        rc::Json e;
        CHECK(rc::Json::parse(R"({"name":"bare"})", e, err));
        ModelCard d;
        CHECK(parseModelCard(e, d));
        CHECK(d.opThr < 0.f && d.thrLow < 0.f && d.expectedN == 0 && d.strides.empty());
    }

    // card -> manifest -> config fallback
    const fs::path root = fs::temp_directory_path() / ("rc_model_contract_" + std::to_string(::getpid()));
    fs::remove_all(root);
    {
        writeFile(root / "zoo/models/withcard.onnx", "x");
        writeFile(root / "zoo/models/withcard.card.json", R"({"input":[320,240],"strides":[8,16,32],"op_thr":0.31})");
        writeFile(root / "zoo/models/inmanifest.onnx", "x");
        writeFile(root / "zoo/manifest.json",
                  R"({"models":[{"file":"models/inmanifest.onnx","role":"rank-6","input":[384,288],"op_thr":0.27}]})");
        writeFile(root / "loose/bare.onnx", "x");
        ModelSpec s;
        s.inputWidth = 448;
        s.inputHeight = 336;
        s.path = (root / "zoo/models/withcard.onnx").string();
        ModelCard c = resolveModelCard(s);
        CHECK_EQ_STR(c.origin, "card");
        CHECK(c.inputW == 320 && c.expectedN == 1580);
        CHECK_NEAR(c.opThr, 0.31, 1e-6);
        s.path = (root / "zoo/models/inmanifest.onnx").string();
        c = resolveModelCard(s);
        CHECK_EQ_STR(c.origin, "manifest");
        CHECK(c.inputW == 384 && c.inputH == 288);
        CHECK_NEAR(c.opThr, 0.27, 1e-6);
        s.path = (root / "loose/bare.onnx").string();
        s.strides = {8, 16, 32};
        c = resolveModelCard(s);
        CHECK_EQ_STR(c.origin, "config");
        CHECK(c.inputW == 448 && c.inputH == 336 && c.expectedN == 3094);
        s.expectedN = 1234;   // explicit config value wins
        CHECK(resolveModelCard(s).expectedN == 1234);
    }
    fs::remove_all(root);

    // effective thresholds: config op_thr > card op_thr > confThreshold; low from the card, clamped to (0, op]
    {
        ModelSpec s;
        s.confThreshold = 0.25f;
        s.thrLow = 0.10f;
        ModelCard c;
        Thresholds t = effectiveThresholds(s, c, kDefaultFootErr);
        CHECK_NEAR(t.op, 0.25, 1e-6);
        CHECK_NEAR(t.low, 0.10, 1e-6);
        CHECK_NEAR(t.footErr, kDefaultFootErr, 1e-6);
        c.opThr = 0.30f;
        c.thrLow = 0.12f;
        c.footErrMedian = 0.05f;
        t = effectiveThresholds(s, c, kDefaultFootErr);
        CHECK_NEAR(t.op, 0.30, 1e-6);
        CHECK_NEAR(t.low, 0.12, 1e-6);
        CHECK_NEAR(t.footErr, 0.05, 1e-6);
        s.opThr = 0.40f;
        CHECK_NEAR(effectiveThresholds(s, c, kDefaultFootErr).op, 0.40, 1e-6);
        c.thrLow = 0.9f;   // above op: clamped
        t = effectiveThresholds(s, c, kDefaultFootErr);
        CHECK(t.low > 0.f && t.low <= t.op);
    }

    // decoder: NaN / inf / degenerate rows are dropped; decoding at the low threshold keeps the second stage
    {
        const auto it = decoders().find("boxes_scores_xyxy");
        CHECK(it != decoders().end());
        if (it == decoders().end()) return;
        const float qnan = std::numeric_limits<float>::quiet_NaN(), pinf = std::numeric_limits<float>::infinity();
        const std::vector<std::array<float, 5>> rows = {
            {10, 10, 60, 150, 0.90f},    // kept (high)
            {10, 10, 60, 150, qnan},     // NaN score
            {pinf, 10, 60, 150, 0.90f},  // inf box
            {10, 10, qnan, 150, 0.90f},  // NaN box
            {10, 10, 11, 150, 0.90f},    // w <= 1
            {10, 10, 60, 10.5f, 0.90f},  // h <= 1
            {100, 20, 140, 120, 0.15f},  // low stage only
            {200, 20, 240, 120, 0.05f},  // below low
        };
        Tensor boxes{"boxes", {1, static_cast<std::int64_t>(rows.size()), 4}, {}};
        Tensor scores{"scores", {1, static_cast<std::int64_t>(rows.size())}, {}};
        for (const auto& r : rows) {
            boxes.data.insert(boxes.data.end(), {r[0], r[1], r[2], r[3]});
            scores.data.push_back(r[4]);
        }
        ModelSpec s;
        s.confThreshold = 0.10f;   // = min(low, op): what PersonDetector decodes at
        std::vector<Detection> cands;
        std::string err;
        CHECK(it->second({scores, boxes}, s, cands, err));   // found by name, not by position
        CHECK(cands.size() == 2);
        int high = 0, low = 0;
        for (const Detection& d : cands) (d.score >= 0.25f ? high : low)++;
        CHECK(high == 1 && low == 1);
        s.confThreshold = 0.25f;   // V2 single threshold: the low row disappears
        CHECK(it->second({boxes, scores}, s, cands, err));
        CHECK(cands.size() == 1);
        Tensor shortScores = scores;
        shortScores.data.pop_back();
        CHECK(!it->second({boxes, shortScores}, s, cands, err));   // size mismatch is an error, not a crash
        CHECK(!err.empty());
        CHECK(!it->second({boxes}, s, cands, err));                // one output only
    }
}

// Real models (Pi): input size from the model, boxes [1, N, 4] and scores [1, N] with N matching the card.
int ortPart() {
    if (!ortAvailable()) {
        std::printf("  SKIP real-model part: ONNX Runtime not built\n");
        return 77;
    }
    rc::AppConfig cfg;
    std::string err;
    if (!rc::loadAppConfig(std::string(RC_SOURCE_DIR) + "/config/config.json", cfg, err)) {
        std::printf("  SKIP real-model part: %s\n", err.c_str());
        return 77;
    }
    int tested = 0;
    for (const auto& [name, spec] : cfg.models) {
        std::error_code ec;
        if (!fs::exists(spec.path, ec)) {
            std::printf("  - %s: file missing (%s)\n", name.c_str(), spec.path.c_str());
            continue;
        }
        auto engine = makeOrtEngine();
        CHECK(engine != nullptr);
        if (!engine) break;
        if (!engine->load(spec, err)) {
            std::printf("  - %s: load failed: %s\n", name.c_str(), err.c_str());
            CHECK(false);
            continue;
        }
        const ModelCard card = resolveModelCard(spec);
        const cv::Size in = engine->inputSize();
        std::vector<float> input(static_cast<std::size_t>(3) * static_cast<std::size_t>(in.area()), 0.5f);
        std::vector<Tensor> outs;
        const bool ran = engine->run(input, outs, err);
        CHECK(ran);
        if (!ran) continue;
        const Tensor* b = byName(outs, spec.boxesOutput, 0);
        const Tensor* s = byName(outs, spec.scoresOutput, 1);
        CHECK(b && s && b != s);
        if (!b || !s || b == s) continue;
        const std::int64_t n = static_cast<std::int64_t>(s->data.size());
        CHECK(b->shape.size() == 3 && b->shape.back() == 4 && b->shape[1] == n);
        CHECK(static_cast<std::int64_t>(b->data.size()) == 4 * n);
        std::string note;
        const bool nOk = card.expectedN > 0 ? n == card.expectedN : plausibleOutputs(static_cast<int>(n), in.width, in.height, note);
        CHECK(nOk);
        if (card.inputW > 0 && card.origin != "config") CHECK(in.width == card.inputW && in.height == card.inputH);
        std::printf("  - %s: input %dx%d, N=%lld (card %s, expected %d) %s\n", name.c_str(), in.width, in.height,
                    static_cast<long long>(n), card.origin.c_str(), card.expectedN, nOk ? "OK" : "MISMATCH");
        ++tested;
    }
    if (tested == 0) {
        std::printf("  SKIP real-model part: no configured model file found\n");
        return 77;
    }
    return 0;
}

}  // namespace

int main() {
    unitPart();
    if (test::failures() != 0) return test::finish("test_model_contract");
    const int ort = ortPart();
    if (ort == 77 && test::failures() == 0) {
        std::printf("[SKIP] test_model_contract (unit part passed)\n");
        return 77;
    }
    return test::finish("test_model_contract");
}
