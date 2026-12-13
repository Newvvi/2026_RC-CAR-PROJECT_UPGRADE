#pragma once
// Owns every service and exposes one snapshot + command API for any front-end (headless CLI, Qt UI).
// Construction and start() never throw because of missing hardware.
// V3 (ARCHITECTURE_V3 §5): + stage Profiler, rc-pfc (PfcLoop: tracker, ego speed, policy, AEB, person follow) and
// rc-tlm (SysMonitor, telemetry CSV, recorder). Start order: drive, camera, IMU, GPS, AI, PFC, telemetry;
// stop: emergency stop first, then PFC (hands the vehicle back), telemetry, and the V2 order.
#include "AppConfig.h"
#include "PfcLoop.h"
#include "rt/Seqlock.h"
#include "telemetry/Profiler.h"
#include "telemetry/TelemetryWriter.h"

#include <array>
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
    // V3
    bool pfc = false;                        // rc-pfc exists (world is meaningful)
    fusion::WorldState world;
    telemetry::SysSnapshot sys;
    std::array<telemetry::StageStat, telemetry::kStages> stages{};
    std::string telemetry;                   // "CSV <session> 1.2 MB | REC h264 532 fr" or ""
    bool csv = false, recording = false, roi = false;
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

    // ---- V3
    PfcLoop* pfc() { return pfc_.get(); }   // null with --no-pfc / control.enabled = false
    telemetry::TelemetryWriter& telemetry() { return *telemetry_; }
    const std::shared_ptr<telemetry::Profiler>& profiler() const { return profiler_; }
    const ai::GroundProjector& projector() const { return projector_; }
    void setRoi(bool on);
    bool roiEnabled() const;
    std::string metaJson() const;            // session meta.json: config snapshot, model, git hash

private:
    struct GpsSpeed {
        bool valid = false;
        double mps = 0.0;
        std::int64_t stampNs = 0;
    };
    void policyLoop();
    void policyStep();
    std::string activeModelName() const;

    AppConfig cfg_;
    std::shared_ptr<telemetry::Profiler> profiler_;
    ai::GroundProjector projector_;
    std::shared_ptr<FrameHub> frames_;
    std::unique_ptr<gps::GpsService> gps_;
    std::unique_ptr<ImuService> imu_;
    std::unique_ptr<DriveService> drive_;
    std::unique_ptr<CameraService> camera_;
    std::unique_ptr<ai::AiService> ai_;
    // declared after the services they use: destroyed first
    std::unique_ptr<PfcLoop> pfc_;
    std::unique_ptr<telemetry::TelemetryWriter> telemetry_;
    mutable std::mutex modelMutex_;
    std::string activeModel_;
    std::thread policy_;
    std::atomic<bool> stop_{false};
    std::atomic<bool> cameraOk_{false}, aiOk_{false};   // refreshed by the policy loop (5 Hz) for rc-pfc
    rt::Seqlock<GpsSpeed> gpsSpeed_;
    bool started_ = false, stopped_ = false;
};

}  // namespace rc
