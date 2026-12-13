#include "AppCore.h"

#include "ai/InferenceEngine.h"
#include "core/Log.h"
#include "rt/CpuAffinity.h"
#include "rt/StageClock.h"

#include <cstdio>
#include <fstream>
#include <sstream>

#ifndef RC_GIT_HASH
#define RC_GIT_HASH "unknown"
#endif

namespace rc {
namespace {

std::string jsonQuote(const std::string& s) {
    std::string o = "\"";
    for (const char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char b[8];
                    std::snprintf(b, sizeof(b), "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
                    o += b;
                } else {
                    o += c;
                }
        }
    }
    return o + "\"";
}

}  // namespace

AppCore::AppCore(AppConfig config) : cfg_(std::move(config)), profiler_(std::make_shared<telemetry::Profiler>()) {
    for (const auto& w : sanitizeConfig(cfg_)) logWarn("Config", w);
    frames_ = std::make_shared<FrameHub>(
        std::make_shared<rt::FramePool>(cfg_.poolSlots, cv::Size(cfg_.camera.width, cfg_.camera.height)));
    if (!projector_.calibrate(cfg_.calibration.groundPixels, cfg_.calibration.groundMeters, cfg_.calibration.base))
        logWarn("Core", "ground calibration invalid; AI distances disabled");
    gps_ = std::make_unique<gps::GpsService>(cfg_.gps);
    imu_ = std::make_unique<ImuService>(cfg_.imu);
    drive_ = std::make_unique<DriveService>(cfg_.drive);
    camera_ = std::make_unique<CameraService>(cfg_.camera, frames_);
    if (ai::ortAvailable()) {
        // One ORT pool for every model, created here before any model loads (ARCHITECTURE_V3 §4): rc-ai runs
        // inference as the calling thread, ort_worker_cores get one pinned worker each. Without it every
        // session makes its own pool whose threads inherit rc-ai's single core, and inference runs ~2x slower.
        ai::OrtRuntimeOptions o;
        o.workerCores = cfg_.runtime.ortWorkerCores;
        o.intraThreads = 1 + static_cast<int>(o.workerCores.empty() ? 2 : o.workerCores.size());
        o.spin = false;
        std::string info;
        if (ai::configureOrtRuntime(o, info) || ai::ortSharedPool()) logInfo("ai", "ORT " + info);
        else logWarn("ai", "ORT " + info + "; models use per-session pools");
    }
    ai_ = std::make_unique<ai::AiService>(cfg_.ai, frames_, projector_);
    ai_->setProfiler(profiler_);
    activeModel_ = cfg_.activeModel;

    if (cfg_.pfc.enabled) {
        PfcSources src;
        src.popBatch = [this](ai::DetBatch& b) { return ai_->popBatch(b); };
        src.aiOk = [this] { return aiOk_.load(std::memory_order_relaxed); };
        src.cameraOk = [this] { return cameraOk_.load(std::memory_order_relaxed); };
        src.mountCentred = [this] {   // I3: distances only with the mount untouched or centred
            const MountState m = drive_->mount();
            return !m.armed || m.atCenter();
        };
        src.imu = [this](fusion::ImuHistory& h) {
            h = imu_->history();
            const fusion::ImuMotionSample* n = h.newest();
            return n && rt::nowNs() - n->tNs < 200'000'000;
        };
        src.gpsSpeed = [this](double& mps, std::int64_t& stampNs) {
            const GpsSpeed g = gpsSpeed_.load();
            mps = g.mps;
            stampNs = g.stampNs;
            return g.valid;
        };
        src.focus = [this](const fusion::TrackOut* t, std::int64_t tNs) {
            if (t) ai_->roi().setFocus(cv::Rect2f(t->x1, t->y1, t->x2 - t->x1, t->y2 - t->y1), tNs);
            else ai_->roi().clearFocus();
        };
        pfc_ = std::make_unique<PfcLoop>(cfg_.pfc, drive_->vehicle(), projector_, std::move(src));
        pfc_->setProfiler(profiler_);
    }

    telemetry::TelemetrySources ts;
    ts.world = [this](fusion::WorldState& w) {
        if (!pfc_) return false;
        w = pfc_->world();
        return true;
    };
    ts.inputs = [this](telemetry::TelemetryInputs& in) {
        const gps::GpsSnapshot g = gps_->snapshot();
        in.gpsLabel = g.label();
        if (g.fixFresh) {
            in.lat = g.fix.lat;
            in.lon = g.fix.lon;
            if (g.fix.hasSpeed) in.gpsSpeed = g.fix.speedMps;
        }
        const ImuSnapshot im = imu_->snapshot();
        if (im.health.ok() && im.sample.valid) {
            in.headingDeg = im.sample.headingDeg;
            in.yawRateDps = im.sample.yawRateCwDps;
            in.liaX = im.sample.accelFwd;
        }
        const VehicleController::State v = drive_->vehicle().state();
        in.drivePct = v.driveCommand;
        in.steerDeg = v.steering;
        const ai::AiSnapshot a = ai_->snapshot();
        in.model = a.modelName.empty() ? activeModelName() : a.modelName;
        in.aiHz = a.fps;
    };
    ts.meta = [this] { return metaJson(); };
    ts.frames = [this](std::uint64_t lastId, int timeoutMs, cv::Mat& out, std::uint64_t& id, std::int64_t& tNs) {
        FramePacket p;
        if (!frames_->waitNext(p, lastId, timeoutMs) || !p.image || p.image->empty()) return false;
        p.image->copyTo(out);   // the one copy; the pool slot is released when p goes out of scope
        id = p.id;
        tNs = rt::toNs(p.capturedAt);
        return true;
    };
    telemetry_ = std::make_unique<telemetry::TelemetryWriter>(cfg_.telemetry, profiler_, std::move(ts));
}

AppCore::~AppCore() { stop(); }

void AppCore::start() {
    if (started_) return;
    started_ = true;
    drive_->start();   // first: motors forced to 0 as early as possible
    camera_->start();
    imu_->start();
    gps_->start();
    ai_->start();
    if (pfc_) pfc_->start();
    telemetry_->start();
    policy_ = std::thread([this] { policyLoop(); });
    logInfo("Core", "started (config " + cfg_.configPath + ")");
}

void AppCore::stop() {
    if (stopped_) return;
    stopped_ = true;
    stop_ = true;
    drive_->vehicle().setInhibit("shutdown", true, "shutdown");   // refuses every drive command, rc-pfc's included
    drive_->vehicle().emergencyStop("shutdown");
    if (pfc_) pfc_->stop();
    telemetry_->stop();
    if (policy_.joinable()) policy_.join();
    drive_->stop();
    frames_->close();
    ai_->stop();
    gps_->stop();
    imu_->stop();
    camera_->stop();
    logInfo("Core", "stopped");
}

void AppCore::policyLoop() {
    rt::enterThread("rc-policy", rt::runtimeConfig().ioCore);
    while (!stop_.load()) {
        try {
            policyStep();
        } catch (const std::exception& e) {
            logError("Core", std::string("policy: ") + e.what());
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
}

void AppCore::policyStep() {
    const auto cam = camera_->snapshot();
    if (cfg_.inhibitOnCameraStall) {
        // Only a camera that was streaming and stalled blocks driving; "no camera at all" does not.
        const bool stalled = cam.health.status == DeviceStatus::Fault;
        drive_->vehicle().setInhibit("camera", stalled, "camera stalled");
    }
    // V3: slow-changing inputs of rc-pfc, refreshed here so that the 50 Hz loop never takes these locks
    cameraOk_.store(cam.health.ok(), std::memory_order_relaxed);
    aiOk_.store(ai_->snapshot().health.ok(), std::memory_order_relaxed);
    const gps::GpsSnapshot g = gps_->snapshot();
    GpsSpeed gs;
    gs.valid = g.fixFresh && g.fix.hasSpeed;
    gs.mps = g.fix.speedMps;
    gs.stampNs = rt::toNs(g.fix.stamp);
    gpsSpeed_.store(gs);
}

std::string AppCore::activeModelName() const {
    std::lock_guard<std::mutex> lock(modelMutex_);
    return activeModel_;
}

SystemSnapshot AppCore::snapshot() const {
    SystemSnapshot s;
    s.gps = gps_->snapshot();
    s.imu = imu_->snapshot();
    s.drive = drive_->snapshot();
    s.camera = camera_->snapshot();
    s.ai = ai_->snapshot();
    // The AI service reports the model it is actually running (reload is asynchronous).
    s.activeModel = !s.ai.modelName.empty() ? s.ai.modelName : activeModelName();
    if (pfc_) {
        s.pfc = true;
        s.world = pfc_->world();
    }
    s.sys = telemetry_->sys();
    s.stages = profiler_->all();
    s.telemetry = telemetry_->status();
    s.csv = telemetry_->csvOn();
    s.recording = telemetry_->recordingOn();
    s.roi = ai_->roi().enabled();
    return s;
}

std::vector<std::string> AppCore::modelNames() const {
    std::vector<std::string> names;
    for (const auto& kv : cfg_.models) names.push_back(kv.first);
    return names;
}

bool AppCore::switchModel(const std::string& name, std::string& error) {
    const auto it = cfg_.models.find(name);
    if (it == cfg_.models.end()) {
        error = "unknown model '" + name + "'";
        return false;
    }
    ai_->reload(it->second);
    std::lock_guard<std::mutex> lock(modelMutex_);
    activeModel_ = name;
    logInfo("Core", "AI model -> " + name);
    return true;
}

void AppCore::setRoi(bool on) {
    ai_->roi().setEnabled(on);
    logInfo("Core", std::string("ROI ") + (on ? "on" : "off"));
}

bool AppCore::roiEnabled() const { return ai_->roi().enabled(); }

std::string AppCore::metaJson() const {
    std::string config;
    {
        std::ifstream f(cfg_.configPath);
        std::ostringstream ss;
        if (f) ss << f.rdbuf();
        config = ss.str();
    }
    while (!config.empty() && (config.back() == '\n' || config.back() == '\r' || config.back() == ' ')) config.pop_back();
    const SystemSnapshot s = snapshot();
    std::ostringstream o;
    o << "{\n  \"app\": \"rc_car_v2\",\n  \"version\": \"V3\",\n  \"git\": " << jsonQuote(RC_GIT_HASH)
      << ",\n  \"config_path\": " << jsonQuote(cfg_.configPath) << ",\n  \"active_model\": " << jsonQuote(s.activeModel)
      << ",\n  \"model_card\": " << jsonQuote(s.ai.cardOrigin) << ",\n  \"op_thr\": " << s.ai.opThr
      << ",\n  \"thr_low\": " << s.ai.thrLow << ",\n  \"camera\": [" << cfg_.camera.width << ", " << cfg_.camera.height << ", " << cfg_.camera.fps << "],\n  \"drive_mode\": " << jsonQuote(cfg_.drive.mode)
      << ",\n  \"start_policy\": " << jsonQuote(fusion::toString(cfg_.pfc.startPolicy))
      << ",\n  \"config\": " << (config.empty() ? std::string("null") : jsonQuote(config)) << "\n}";   // raw text (has // comments)
    return o.str();
}

}  // namespace rc
