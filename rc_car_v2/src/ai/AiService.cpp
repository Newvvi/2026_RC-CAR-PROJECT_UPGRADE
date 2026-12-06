#include "AiService.h"

#include "PersonDetector.h"
#include "core/Log.h"

#include <filesystem>

namespace rc::ai {

AiService::AiService(AiConfig config, std::shared_ptr<FrameHub> hub, GroundProjector projector)
    : cfg_(std::move(config)), hub_(std::move(hub)), projector_(std::move(projector)) {
    modelName_ = cfg_.model.name;
    if (!cfg_.enabled) health_.set(DeviceStatus::Disabled, "disabled in config");
}

AiService::~AiService() { stop(); }

void AiService::start() {
    if (!cfg_.enabled || thread_.joinable()) return;
    stop_ = false;
    thread_ = std::thread([this] {
        while (!stop_.load()) {
            try {
                run();
                return;
            } catch (const std::exception& e) {
                health_.set(DeviceStatus::Fault, std::string("AI thread error: ") + e.what());
                std::this_thread::sleep_for(std::chrono::milliseconds(1000));
            }
        }
    });
}

void AiService::stop() {
    stop_ = true;
    if (thread_.joinable()) thread_.join();
}

void AiService::reload(const ModelSpec& spec) {
    std::lock_guard<std::mutex> lock(mutex_);
    pending_ = spec;
}

AiSnapshot AiService::snapshot() const {
    AiSnapshot s;
    s.health = health_.get();
    std::lock_guard<std::mutex> lock(mutex_);
    s.modelName = modelName_;
    s.backend = backend_;
    s.inputSize = inputSize_;
    s.fps = fps_;
    s.avgTotalMs = avgTotalMs_;
    s.avgInferMs = avgInferMs_;
    s.latencyMs = latencyMs_;
    s.processed = processed_;
    s.errors = errors_;
    s.last = last_;
    return s;
}

void AiService::run() {
    ModelSpec spec = cfg_.model;
    std::unique_ptr<PersonDetector> det;
    Clock::time_point nextTry{};
    std::uint64_t lastId = 0;
    int consecutiveErrors = 0;
    int fpsCount = 0;
    Clock::time_point fpsStart = Clock::now();

    while (!stop_.load()) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (pending_) {
                spec = *pending_;
                pending_.reset();
                det.reset();
                nextTry = {};
                modelName_ = spec.name;
            }
        }
        if (!det) {
            if (Clock::now() < nextTry) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                continue;
            }
            nextTry = Clock::now() + std::chrono::milliseconds(cfg_.retryMs);
            std::error_code ec;
            if (!ortAvailable()) {
                health_.set(DeviceStatus::Absent, "inference runtime not built", spec.name);
                continue;
            }
            if (spec.path.empty() || !std::filesystem::exists(spec.path, ec)) {
                health_.set(DeviceStatus::Absent, "model file not found: " + spec.path, spec.name);
                continue;
            }
            auto candidate = std::make_unique<PersonDetector>(makeOrtEngine(), spec);
            std::string err;
            if (!candidate->load(err)) {
                health_.set(DeviceStatus::Fault, "load failed: " + err, spec.name);
                continue;
            }
            {
                std::lock_guard<std::mutex> lock(mutex_);
                backend_ = candidate->describe();
                inputSize_ = candidate->inputSize();
                modelName_ = spec.name;
                avgTotalMs_ = avgInferMs_ = 0;
            }
            det = std::move(candidate);
            consecutiveErrors = 0;
            health_.set(DeviceStatus::Ok, "running", spec.name);
        }

        FramePacket pkt;
        if (!hub_->waitNext(pkt, lastId, 200)) {
            if (hub_->closed()) std::this_thread::sleep_for(std::chrono::milliseconds(50));
            continue;
        }
        lastId = pkt.id;
        if (!pkt.image || pkt.image->empty()) continue;

        AiResult r;
        Timing t;
        std::string err;
        bool ok = false;
        try {
            ok = det->detect(*pkt.image, r.detections, t, err);
        } catch (const std::exception& e) {
            err = e.what();
        }
        if (!ok) {
            std::lock_guard<std::mutex> lock(mutex_);
            ++errors_;
            if (++consecutiveErrors >= cfg_.errorLimit) {
                det.reset();
                health_.set(DeviceStatus::Fault, "inference errors: " + err, spec.name);
            }
            continue;
        }
        consecutiveErrors = 0;
        r.frameId = pkt.id;
        r.capturedAt = pkt.capturedAt;
        r.finishedAt = Clock::now();
        r.frameSize = pkt.image->size();
        r.preMs = t.preMs;
        r.inferMs = t.inferMs;
        r.postMs = t.postMs;
        if (projector_.ready()) {
            for (const auto& d : r.detections)
                r.groundMeters.push_back(projector_.toMeters({d.box.x + d.box.width * 0.5f, d.box.y + d.box.height}, r.frameSize));
        }

        ++fpsCount;
        const double el = secondsSince(fpsStart);
        std::lock_guard<std::mutex> lock(mutex_);
        if (el >= 1.0) {
            fps_ = fpsCount / el;
            fpsCount = 0;
            fpsStart = Clock::now();
        }
        constexpr double a = 0.1;   // EMA
        avgTotalMs_ = processed_ == 0 ? t.totalMs() : (1 - a) * avgTotalMs_ + a * t.totalMs();
        avgInferMs_ = processed_ == 0 ? t.inferMs : (1 - a) * avgInferMs_ + a * t.inferMs;
        latencyMs_ = std::chrono::duration<double, std::milli>(r.finishedAt - r.capturedAt).count();
        ++processed_;
        last_ = std::move(r);
    }
}

}  // namespace rc::ai
