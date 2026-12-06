#pragma once
// AI worker: latest frame from FrameHub -> PersonDetector -> result board.
//  ABSENT: model file missing or runtime not built (retries every retryMs, so copying the model in later works)
//  FAULT:  model failed to load, or repeated inference errors
//  OK:     running
// reload(spec) swaps the model at runtime (no restart).
#include "GroundProjector.h"
#include "ModelSpec.h"
#include "Preprocess.h"
#include "core/DeviceHealth.h"
#include "devices/FrameHub.h"

#include <atomic>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace rc::ai {

struct AiConfig {
    bool enabled = true;
    ModelSpec model;
    int retryMs = 5000;
    int errorLimit = 10;
};

struct AiResult {
    std::uint64_t frameId = 0;
    Clock::time_point capturedAt{}, finishedAt{};
    cv::Size frameSize;
    std::vector<Detection> detections;
    std::vector<cv::Point2f> groundMeters;   // per detection (bottom-centre), empty if no projector
    double preMs = 0, inferMs = 0, postMs = 0;
};

struct AiSnapshot {
    DeviceHealth health;
    std::string modelName, backend;
    cv::Size inputSize;
    double fps = 0.0, avgTotalMs = 0.0, avgInferMs = 0.0, latencyMs = 0.0;   // latency = capture -> result
    std::uint64_t processed = 0, errors = 0;
    AiResult last;
};

class AiService {
public:
    AiService(AiConfig config, std::shared_ptr<FrameHub> hub, GroundProjector projector = {});
    ~AiService();
    AiService(const AiService&) = delete;
    AiService& operator=(const AiService&) = delete;

    void start();
    void stop();
    void reload(const ModelSpec& spec);
    AiSnapshot snapshot() const;

private:
    void run();

    AiConfig cfg_;
    std::shared_ptr<FrameHub> hub_;
    GroundProjector projector_;
    HealthCell health_{"AI"};
    std::thread thread_;
    std::atomic<bool> stop_{false};

    mutable std::mutex mutex_;
    std::optional<ModelSpec> pending_;
    std::string modelName_, backend_;
    cv::Size inputSize_;
    double fps_ = 0, avgTotalMs_ = 0, avgInferMs_ = 0, latencyMs_ = 0;
    std::uint64_t processed_ = 0, errors_ = 0;
    AiResult last_;
};

}  // namespace rc::ai
