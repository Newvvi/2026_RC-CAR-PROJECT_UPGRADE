#include "AppCore.h"

#include "core/Log.h"

namespace rc {

AppCore::AppCore(AppConfig config) : cfg_(std::move(config)), frames_(std::make_shared<FrameHub>()) {
    for (const auto& w : sanitizeConfig(cfg_)) logWarn("Config", w);
    ai::GroundProjector projector;
    if (!projector.calibrate(cfg_.calibration.groundPixels, cfg_.calibration.groundMeters, cfg_.calibration.base))
        logWarn("Core", "ground calibration invalid; AI distances disabled");
    gps_ = std::make_unique<gps::GpsService>(cfg_.gps);
    imu_ = std::make_unique<ImuService>(cfg_.imu);
    drive_ = std::make_unique<DriveService>(cfg_.drive);
    camera_ = std::make_unique<CameraService>(cfg_.camera, frames_);
    ai_ = std::make_unique<ai::AiService>(cfg_.ai, frames_, projector);
    activeModel_ = cfg_.activeModel;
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
    policy_ = std::thread([this] { policyLoop(); });
    logInfo("Core", "started (config " + cfg_.configPath + ")");
}

void AppCore::stop() {
    if (stopped_) return;
    stopped_ = true;
    stop_ = true;
    drive_->vehicle().emergencyStop("shutdown");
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
    {
        if (cfg_.inhibitOnCameraStall) {
            const auto cam = camera_->snapshot();
            // Only a camera that was streaming and stalled blocks driving; "no camera at all" does not.
            const bool stalled = cam.health.status == DeviceStatus::Fault;
            drive_->vehicle().setInhibit("camera", stalled, "camera stalled");
        }
    }
}

SystemSnapshot AppCore::snapshot() const {
    SystemSnapshot s;
    s.gps = gps_->snapshot();
    s.imu = imu_->snapshot();
    s.drive = drive_->snapshot();
    s.camera = camera_->snapshot();
    s.ai = ai_->snapshot();
    // The AI service reports the model it is actually running (reload is asynchronous).
    if (!s.ai.modelName.empty()) {
        s.activeModel = s.ai.modelName;
    } else {
        std::lock_guard<std::mutex> lock(modelMutex_);
        s.activeModel = activeModel_;
    }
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

}  // namespace rc
