#pragma once
// AI worker (thread "rc-ai", CPU1 when pinned): latest frame -> PersonDetector -> result board + DetBatch ring.
//  ABSENT: model file missing or runtime not built (retries every retryMs, so copying the model in later works)
//  FAULT:  model failed to load, or repeated inference errors
//  OK:     running
// reload(spec) hot-swaps the model (ModelManager): the running model keeps serving until the new one is warm,
// and a model that fails to load, validate or warm up never replaces it.
#include "DetBatch.h"
#include "GroundProjector.h"
#include "ModelManager.h"
#include "ModelSpec.h"
#include "Preprocess.h"
#include "RoiPlanner.h"
#include "core/DeviceHealth.h"
#include "devices/FrameHub.h"
#include "rt/SpscRing.h"

#include <atomic>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace rc::telemetry {
class Profiler;
}

namespace rc::ai {

struct AiConfig {
    bool enabled = true;
    ModelSpec model;
    int retryMs = 5000;
    int errorLimit = 10;
    // V3 (ARCHITECTURE_V3 §6.3)
    bool fastPath = true;     // fused preprocess + IoBinding + early slot release; false = V2 detect() per frame
    bool asyncLoad = true;    // load models on "rc-load" (needs the shared ORT pool, see ModelManager)
    int warmupRuns = 2;
    RoiConfig roi;
};

struct AiResult {
    std::uint64_t frameId = 0;
    Clock::time_point capturedAt{}, finishedAt{};
    cv::Size frameSize;
    std::vector<Detection> detections;       // score >= operating threshold (V2 semantics)
    std::vector<cv::Point2f> groundMeters;   // per detection (bottom-centre), empty if no projector
    double preMs = 0, inferMs = 0, postMs = 0;
    std::uint32_t modelEpoch = 0;
    bool roi = false;                        // came from an ROI pass
};

struct AiSnapshot {
    DeviceHealth health;
    std::string modelName, backend;
    cv::Size inputSize;
    double fps = 0.0, avgTotalMs = 0.0, avgInferMs = 0.0, latencyMs = 0.0;   // latency = capture -> result
    std::uint64_t processed = 0, errors = 0;
    AiResult last;
    // V3
    SwapStatus swap;
    std::string runtime;             // ORT threading ("global pool x3 (workers on 2,3, spin off)")
    bool fastPath = false, zeroCopy = false, neon = false, roiEnabled = false;
    double avgPreMs = 0.0, avgPostMs = 0.0;
    float opThr = 0.f, thrLow = 0.f;
    int outputCount = 0;             // model N
    std::string cardOrigin;          // card | manifest | config
    std::uint64_t ringDrops = 0, poolStarved = 0;
};

class AiService {
public:
    AiService(AiConfig config, std::shared_ptr<FrameHub> hub, GroundProjector projector = {});
    ~AiService();
    AiService(const AiService&) = delete;
    AiService& operator=(const AiService&) = delete;

    void setProfiler(std::shared_ptr<telemetry::Profiler> p) { profiler_ = std::move(p); }   // before start()
    void start();
    void stop();
    void reload(const ModelSpec& spec);
    AiSnapshot snapshot() const;

    // V3, single consumer (rc-pfc): batches in frame order. When the ring is full the newest batch is dropped
    // (counted in ringDrops); a consumer that runs at control rate never lets it fill.
    bool popBatch(DetBatch& out) { return ring_.tryPop(out); }
    RoiPlanner& roi() { return roi_; }

private:
    enum class Step { NoFrame, Done, Failed };
    void run();
    Step processFast(PersonDetector& det, std::uint64_t& lastId, std::string& err);
    Step processLegacy(PersonDetector& det, std::uint64_t& lastId, std::string& err);
    void pushBatch();
    void publish(AiResult&& r);

    AiConfig cfg_;
    std::shared_ptr<FrameHub> hub_;
    GroundProjector projector_;
    HealthCell health_{"AI"};
    std::thread thread_;
    std::atomic<bool> stop_{false};
    std::shared_ptr<telemetry::Profiler> profiler_;
    std::unique_ptr<ModelManager> models_;
    RoiPlanner roi_;
    rt::SpscRing<DetBatch, 8> ring_;
    std::atomic<std::uint64_t> ringDrops_{0};

    // AI thread only
    LetterboxPlan plan_;
    cv::Size planFrame_;
    cv::Rect planRoi_;
    std::uint32_t planEpoch_ = 0;
    DetBatch batch_;
    int fpsCount_ = 0;
    Clock::time_point fpsStart_{};

    mutable std::mutex mutex_;
    ModelSpec wanted_;                     // last requested model (retried after failures)
    std::optional<ModelSpec> pending_;     // reload() before start()
    std::string modelName_, backend_;
    cv::Size inputSize_;
    double fps_ = 0, avgTotalMs_ = 0, avgInferMs_ = 0, avgPreMs_ = 0, avgPostMs_ = 0, latencyMs_ = 0;
    std::uint64_t processed_ = 0, errors_ = 0;
    bool zeroCopy_ = false, neon_ = false;
    float opThr_ = 0.f, thrLow_ = 0.f;
    int outputCount_ = 0;
    std::string cardOrigin_;
    AiResult last_;
};

}  // namespace rc::ai
