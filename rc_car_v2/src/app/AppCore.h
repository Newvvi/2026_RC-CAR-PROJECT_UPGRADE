#pragma once
// Owns every service and exposes one snapshot + command API for any front-end (headless CLI, Qt UI).
// Construction and start() never throw because of missing hardware.
#include "AppConfig.h"

#include <atomic>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace rc {

struct SystemSnapshot {
    gps::GpsSnapshot gps;
    ImuSnapshot imu;
    DriveSnapshot drive;
    CameraSnapshot camera;
    ai::AiSnapshot ai;
    std::string activeModel;
};

class AppCore {
public:
    explicit AppCore(AppConfig config);
    ~AppCore();
    AppCore(const AppCore&) = delete;
    AppCore& operator=(const AppCore&) = delete;

    void start();
    void stop();   // idempotent; motors stopped first

    SystemSnapshot snapshot() const;
    std::shared_ptr<FrameHub> frames() const { return frames_; }
    VehicleController& vehicle() { return drive_->vehicle(); }
    DriveService& drive() { return *drive_; }
    const AppConfig& config() const { return cfg_; }

    std::vector<std::string> modelNames() const;
    bool switchModel(const std::string& name, std::string& error);

private:
    void policyLoop();
    void policyStep();

    AppConfig cfg_;
    std::shared_ptr<FrameHub> frames_;
    std::unique_ptr<gps::GpsService> gps_;
    std::unique_ptr<ImuService> imu_;
    std::unique_ptr<DriveService> drive_;
    std::unique_ptr<CameraService> camera_;
    std::unique_ptr<ai::AiService> ai_;
    mutable std::mutex modelMutex_;
    std::string activeModel_;
    std::thread policy_;
    std::atomic<bool> stop_{false};
    bool started_ = false, stopped_ = false;
};

}  // namespace rc
