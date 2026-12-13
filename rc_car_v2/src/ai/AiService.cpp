#include "AiService.h"

#include "PersonDetector.h"
#include "core/Log.h"
#include "rt/CpuAffinity.h"
#include "rt/StageClock.h"
#include "telemetry/Profiler.h"

#include <chrono>

namespace rc::ai {
namespace {
using telemetry::Stage;
double msBetweenTp(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}
}  // namespace

AiService::AiService(AiConfig config, std::shared_ptr<FrameHub> hub, GroundProjector projector)
    : cfg_(std::move(config)), hub_(std::move(hub)), projector_(std::move(projector)), roi_(cfg_.roi) {
    modelName_ = cfg_.model.name;
    wanted_ = cfg_.model;
    if (!cfg_.enabled) health_.set(DeviceStatus::Disabled, "disabled in config");
}

AiService::~AiService() { stop(); }

void AiService::start() {
    if (!cfg_.enabled || thread_.joinable()) return;
    stop_ = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (pending_) {
            wanted_ = *pending_;
            pending_.reset();
        }
        ModelManagerOptions mo;
        mo.asyncLoad = cfg_.asyncLoad;
        mo.loaderCore = rt::runtimeConfig().ioCore;
        mo.warmupRuns = cfg_.warmupRuns;
        models_ = std::make_unique<ModelManager>(std::move(mo));
    }
    thread_ = std::thread([this] {
        rt::enterThread("rc-ai", rt::runtimeConfig().aiCore, rt::Sched::Other);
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
    std::lock_guard<std::mutex> lock(mutex_);
    if (models_) models_->stop();   // joins the loader; the object stays for snapshot()
}

void AiService::reload(const ModelSpec& spec) {
    std::lock_guard<std::mutex> lock(mutex_);
    wanted_ = spec;
    if (models_) models_->request(spec);
    else pending_ = spec;
}

AiSnapshot AiService::snapshot() const {
    AiSnapshot s;
    s.health = health_.get();
    s.runtime = ortRuntimeInfo();
    s.fastPath = cfg_.fastPath;
    s.roiEnabled = roi_.enabled();
    s.ringDrops = ringDrops_.load(std::memory_order_relaxed);
    s.poolStarved = hub_ ? hub_->pool()->starved() : 0;
    std::lock_guard<std::mutex> lock(mutex_);
    if (models_) s.swap = models_->status();
    s.modelName = modelName_;
    s.backend = backend_;
    s.inputSize = inputSize_;
    s.fps = fps_;
    s.avgTotalMs = avgTotalMs_;
    s.avgInferMs = avgInferMs_;
    s.avgPreMs = avgPreMs_;
    s.avgPostMs = avgPostMs_;
    s.latencyMs = latencyMs_;
    s.processed = processed_;
    s.errors = errors_;
    s.zeroCopy = zeroCopy_;
    s.neon = neon_;
    s.opThr = opThr_;
    s.thrLow = thrLow_;
    s.outputCount = outputCount_;
    s.cardOrigin = cardOrigin_;
    s.last = last_;
    return s;
}

void AiService::run() {
    ModelManager& models = *models_;
    const auto retry = std::chrono::milliseconds(cfg_.retryMs);
    std::uint64_t lastId = 0;
    int consecutiveErrors = 0;
    fpsCount_ = 0;
    fpsStart_ = Clock::now();
    planEpoch_ = ~0u;   // forces a new plan for the first frame
    Clock::time_point nextTry = Clock::now() + retry;
    if (!models.active() && !models.busy()) {
        std::lock_guard<std::mutex> lock(mutex_);
        models.request(wanted_);
    }

    while (!stop_.load()) {
        const ModelEvent ev = models.poll();
        if (ev.kind == ModelEvent::Swapped) {
            PersonDetector* d = models.active();
            std::lock_guard<std::mutex> lock(mutex_);
            backend_ = d->describe();
            inputSize_ = d->inputSize();
            modelName_ = ev.model;
            avgTotalMs_ = avgInferMs_ = avgPreMs_ = avgPostMs_ = 0;
            zeroCopy_ = d->zeroCopy();
            neon_ = d->preprocessor().neonActive();
            opThr_ = d->thresholds().op;
            thrLow_ = d->thresholds().low;
            outputCount_ = d->outputCount();
            cardOrigin_ = d->card().origin;
            consecutiveErrors = 0;
            health_.set(DeviceStatus::Ok, "running", ev.model);
        } else if (ev.kind == ModelEvent::Failed) {
            if (!models.active()) {
                health_.set(ev.failStatus, ev.message, ev.model);
                nextTry = Clock::now() + retry;
            } else {   // rollback: the running model stays; do not retry the rejected one
                logWarn("ai", "model " + ev.model + " rejected (" + ev.message + "), keeping " + models.activeSpec().name);
                std::lock_guard<std::mutex> lock(mutex_);
                wanted_ = models.activeSpec();
            }
        }

        PersonDetector* det = models.active();
        if (!det) {
            if (!models.busy() && Clock::now() >= nextTry) {
                std::lock_guard<std::mutex> lock(mutex_);
                models.request(wanted_);
                nextTry = Clock::now() + retry;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            continue;
        }

        std::string err;
        Step step = Step::Failed;
        try {
            step = cfg_.fastPath ? processFast(*det, lastId, err) : processLegacy(*det, lastId, err);
        } catch (const std::exception& e) {
            err = e.what();
        }
        if (step == Step::NoFrame) continue;
        if (step == Step::Done) {
            consecutiveErrors = 0;
            continue;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        ++errors_;
        if (++consecutiveErrors >= cfg_.errorLimit) {
            models.dropActive("inference errors: " + err);
            health_.set(DeviceStatus::Fault, "inference errors: " + err, modelName_);
            nextTry = Clock::now() + retry;
            consecutiveErrors = 0;
        }
    }
}

AiService::Step AiService::processFast(PersonDetector& det, std::uint64_t& lastId, std::string& err) {
    rt::FramePool& pool = *hub_->pool();
    rt::FrameRef ref = pool.waitNewer(lastId, 200);
    if (!ref) {
        if (pool.closed()) std::this_thread::sleep_for(std::chrono::milliseconds(50));
        return Step::NoFrame;
    }
    const rt::FrameMeta meta = ref.meta();
    lastId = meta.id;
    const cv::Mat& img = ref.mat();
    if (img.empty() || img.type() != CV_8UC3) return Step::NoFrame;
    const std::int64_t tStart = rt::nowNs();
    const cv::Size frameSize = img.size();
    const cv::Rect roi = roi_.next(frameSize, det.inputSize(), tStart);
    const std::uint32_t epoch = models_->epoch();
    if (epoch != planEpoch_ || frameSize != planFrame_ || roi != planRoi_) {
        plan_ = det.plan(frameSize, roi);
        planEpoch_ = epoch;
        planFrame_ = frameSize;
        planRoi_ = roi;
    }
    if (!det.preprocess(img, plan_, err)) return Step::Failed;
    ref.reset();   // the slot goes back to the camera before the long part (ARCHITECTURE_V3 §6.3)
    if (!det.inferAndDecode(plan_, batch_, err)) return Step::Failed;
    const std::int64_t tDone = rt::nowNs();
    batch_.frameId = meta.id;
    batch_.tCaptureNs = meta.tCaptureNs;
    batch_.tCommitNs = meta.tCommitNs;
    batch_.tDoneNs = tDone;
    batch_.modelEpoch = epoch;
    pushBatch();
    if (profiler_) {
        profiler_->record(Stage::Cap, static_cast<float>(rt::msBetween(meta.tCaptureNs, meta.tCommitNs)));
        profiler_->record(Stage::Age, static_cast<float>(rt::msBetween(meta.tCaptureNs, tStart)));
        profiler_->record(Stage::Pre, batch_.preMs);
        profiler_->record(Stage::Infer, batch_.inferMs);
        profiler_->record(Stage::Post, batch_.postMs);
    }

    AiResult r;
    r.frameId = meta.id;
    r.capturedAt = rt::fromNs(meta.tCaptureNs);
    r.finishedAt = rt::fromNs(tDone);
    r.frameSize = frameSize;
    r.preMs = batch_.preMs;
    r.inferMs = batch_.inferMs;
    r.postMs = batch_.postMs;
    r.modelEpoch = epoch;
    r.roi = batch_.roiMode != 0;
    for (int i = 0; i < batch_.count; ++i) {   // legacy board: the operating threshold only (V2 semantics)
        const Det& d = batch_.dets[static_cast<std::size_t>(i)];
        if (d.score >= batch_.opThr) r.detections.push_back({cv::Rect2f(d.x1, d.y1, d.x2 - d.x1, d.y2 - d.y1), d.score});
    }
    publish(std::move(r));
    return Step::Done;
}

AiService::Step AiService::processLegacy(PersonDetector& det, std::uint64_t& lastId, std::string& err) {
    FramePacket pkt;
    if (!hub_->waitNext(pkt, lastId, 200)) {
        if (hub_->closed()) std::this_thread::sleep_for(std::chrono::milliseconds(50));
        return Step::NoFrame;
    }
    lastId = pkt.id;
    if (!pkt.image || pkt.image->empty()) return Step::NoFrame;
    AiResult r;
    Timing t;
    if (!det.detect(*pkt.image, r.detections, t, err)) return Step::Failed;
    r.frameId = pkt.id;
    r.capturedAt = pkt.capturedAt;
    r.finishedAt = Clock::now();
    r.frameSize = pkt.image->size();
    r.preMs = t.preMs;
    r.inferMs = t.inferMs;
    r.postMs = t.postMs;
    r.modelEpoch = models_->epoch();
    // Same detections for the controller (V2 has one threshold: confThreshold).
    batch_.count = 0;
    for (const auto& d : r.detections) {
        if (batch_.count >= DetBatch::kMaxDets) break;
        Det& o = batch_.dets[batch_.count++];
        o = Det{d.box.x, d.box.y, d.box.x + d.box.width, d.box.y + d.box.height, d.score, 0};
    }
    batch_.frameId = pkt.id;
    batch_.tCaptureNs = batch_.tCommitNs = rt::toNs(pkt.capturedAt);
    batch_.tDoneNs = rt::toNs(r.finishedAt);
    batch_.modelEpoch = r.modelEpoch;
    batch_.opThr = batch_.thrLow = det.spec().confThreshold;
    batch_.footErr = det.thresholds().footErr;
    batch_.frameW = static_cast<std::uint16_t>(r.frameSize.width);
    batch_.frameH = static_cast<std::uint16_t>(r.frameSize.height);
    batch_.roiMode = 0;
    batch_.preMs = static_cast<float>(t.preMs);
    batch_.inferMs = static_cast<float>(t.inferMs);
    batch_.postMs = static_cast<float>(t.postMs);
    pushBatch();
    publish(std::move(r));
    return Step::Done;
}

void AiService::pushBatch() {
    if (!ring_.tryPush(batch_)) ringDrops_.fetch_add(1, std::memory_order_relaxed);
}

void AiService::publish(AiResult&& r) {
    if (projector_.ready()) {
        for (const auto& d : r.detections)
            r.groundMeters.push_back(projector_.toMeters({d.box.x + d.box.width * 0.5f, d.box.y + d.box.height}, r.frameSize));
    }
    ++fpsCount_;
    const double el = secondsSince(fpsStart_);
    const double total = r.preMs + r.inferMs + r.postMs;
    std::lock_guard<std::mutex> lock(mutex_);
    if (el >= 1.0) {
        fps_ = fpsCount_ / el;
        fpsCount_ = 0;
        fpsStart_ = Clock::now();
    }
    constexpr double a = 0.1;   // EMA
    const bool first = processed_ == 0;
    auto ema = [&](double& acc, double v) { acc = first ? v : (1 - a) * acc + a * v; };
    ema(avgTotalMs_, total);
    ema(avgInferMs_, r.inferMs);
    ema(avgPreMs_, r.preMs);
    ema(avgPostMs_, r.postMs);
    latencyMs_ = msBetweenTp(r.capturedAt, r.finishedAt);
    ++processed_;
    last_ = std::move(r);
}

}  // namespace rc::ai
