#pragma once
// rc-pfc: perception -> fusion -> control loop (ARCHITECTURE_V3 §5.4, §6.3), 50 Hz on the I/O core (SCHED_FIFO
// when RLIMIT_RTPRIO allows). One cycle:
//   1. ego speed (EgoEstimator: command model, IMU, ZUPT, GPS)
//   2. drain the DetBatch ring in frame order: tracker with gyro camera-motion compensation, ground EKF per track
//   3. WorldState (tracks predicted to now), target lock, policy, AEB, follow control
//   4. vehicle: nothing at all in MANUAL; forward inhibits/caps in SAFETY_STOP; owner + driveAt/steerAt in
//      PERSON_FOLLOW, with the "pfc" heartbeat required so that a stalled loop stops the car
// Every input comes through PfcSources callbacks, so tests run step() without devices or threads.
#include "ai/DetBatch.h"
#include "ai/GroundProjector.h"
#include "control/AebSupervisor.h"
#include "control/CommandShaper.h"
#include "control/GapController.h"
#include "control/PolicyEngine.h"
#include "control/PurePursuit.h"
#include "fusion/EgoEstimator.h"
#include "fusion/MotionTypes.h"
#include "fusion/WorldState.h"
#include "perception/CameraMotion.h"
#include "perception/Tracker.h"
#include "rt/Seqlock.h"
#include "rt/StageClock.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <thread>

namespace rc {

class VehicleController;
namespace telemetry {
class Profiler;
}

struct PfcConfig {
    bool enabled = true;
    int rateHz = 50;
    perception::TrackerConfig tracker;
    perception::GroundEkfConfig ekf;
    fusion::EgoConfig ego;
    control::PolicyConfig policy;
    control::AebConfig aeb;
    control::GapConfig gap;
    control::PurePursuitConfig pursuit;
    control::ShaperConfig shaper;
    float fxAt448 = 227.5f;                     // camera focal length (px) at 448 px width, for yaw compensation
    double footSigmaK = 1.4826;                 // foot pixel sigma = k * median relative foot error * box height
    float lockHalfWidth = 1.0f, lockMaxRange = 8.0f;   // T: nearest CONFIRMED person inside this corridor
    double waitDecelPctPerS = 60.0;             // gentle stop while WAITING
    double stoppedSpeed = 0.15;                 // m/s
    int heartbeatTimeoutMs = 250;               // "pfc" beat, required outside MANUAL
    int deadmanLeaseMs = 400;                   // setDeadman/setForwardHeld must be refreshed within this
    fusion::PolicyMode startPolicy = fusion::PolicyMode::Manual;   // PERSON_FOLLOW is never a start mode
};

struct PfcSources {
    std::function<bool(ai::DetBatch&)> popBatch;
    std::function<bool()> aiOk, cameraOk, mountCentred;
    std::function<bool(fusion::ImuHistory&)> imu;                        // false: IMU not OK
    std::function<bool(double& mps, std::int64_t& stampNs)> gpsSpeed;   // false: no fresh fix with speed
    // ROI hint for rc-ai: the locked target (box at its last measurement, tNs = that time) or nullptr to clear.
    std::function<void(const fusion::TrackOut*, std::int64_t tNs)> focus;
};

class PfcLoop {
public:
    PfcLoop(PfcConfig cfg, VehicleController& vehicle, ai::GroundProjector projector, PfcSources sources);
    ~PfcLoop();
    PfcLoop(const PfcLoop&) = delete;
    PfcLoop& operator=(const PfcLoop&) = delete;

    void setProfiler(std::shared_ptr<telemetry::Profiler> p) { profiler_ = std::move(p); }   // before start()
    void start();
    void stop();                       // idempotent; hands the vehicle back (owner Manual, "pfc" beat and inhibits off)
    void step(std::int64_t nowNs);     // one cycle (the loop thread, or a test without start())

    // UI side, any thread. Applied at the next cycle.
    void requestPolicy(fusion::PolicyMode m) { reqPolicy_.store(static_cast<int>(m)); }
    // Deadman and forward intent are leases: the UI refreshes them every tick, so a stalled or vanished caller reads as
    // released after deadmanLeaseMs (the car never keeps following on a frozen UI).
    void setDeadman(bool held, std::int64_t nowNs = rt::nowNs()) { deadmanUntil_.store(held ? nowNs + leaseNs() : 0); }
    void setForwardHeld(bool held, std::int64_t nowNs = rt::nowNs()) { forwardUntil_.store(held ? nowNs + leaseNs() : 0); }
    void notifyManualInput() { intervention_.store(true); }
    void lockNearest() { lockReq_.store(kLockNearest); }
    void lockTrack(std::uint32_t id) {
        if (id != 0 && id < kUnlock) lockReq_.store(id);
    }
    void unlock() { lockReq_.store(kUnlock); }
    fusion::WorldState world() const { return world_.load(); }
    bool running() const { return thread_.joinable(); }
    const PfcConfig& config() const { return cfg_; }

private:
    static constexpr std::uint32_t kNoReq = 0, kUnlock = 0xFFFFFFFEu, kLockNearest = 0xFFFFFFFFu;
    void run();
    void onBatch(const ai::DetBatch& b);
    void advanceGround(perception::Track& t, std::int64_t tNs);
    double yawCw(std::int64_t t0Ns, std::int64_t t1Ns) const;   // 0 without IMU
    void buildWorld(std::int64_t now, const fusion::EgoState& ego, fusion::WorldState& w);
    void handleLock(std::int64_t now, fusion::WorldState& w);
    void applyVehicle(const control::PolicyDecision& dec, const control::AebDecision& ad, const fusion::WorldState& w,
                      double dt, float& cmdPct, float& cmdSteer);
    void setForwardInhibit(const char* src, bool on, const char* why, bool& applied);
    void release(const std::string& why);
    void note(std::int64_t now, const std::string& text);

    PfcConfig cfg_;
    VehicleController& vehicle_;
    ai::GroundProjector projector_;
    PfcSources src_;
    std::shared_ptr<telemetry::Profiler> profiler_;
    perception::Tracker tracker_;
    perception::CameraMotion cmc_;
    fusion::EgoEstimator ego_;
    control::PolicyEngine policy_;
    control::AebSupervisor aeb_;
    control::GapController gap_;
    control::PurePursuit pursuit_;
    control::CommandShaper shaper_;
    rt::Seqlock<fusion::WorldState> world_;
    std::thread thread_;
    std::atomic<bool> stop_{false};
    std::atomic<int> reqPolicy_{-1};
    std::int64_t leaseNs() const { return static_cast<std::int64_t>(cfg_.deadmanLeaseMs) * 1'000'000; }
    std::atomic<std::int64_t> deadmanUntil_{0}, forwardUntil_{0};
    std::atomic<bool> intervention_{false};
    std::atomic<std::uint32_t> lockReq_{kNoReq};

    // loop thread only
    fusion::ImuHistory imuHist_;
    ai::DetBatch batch_, latest_;
    bool haveLatest_ = false;
    fusion::WorldState work_;
    std::int64_t lastStepNs_ = 0, lastBatchNs_ = 0, noteUntilNs_ = 0;
    std::uint64_t cycle_ = 0;
    std::uint16_t frameW_ = 0, frameH_ = 0;
    std::uint32_t lockedId_ = 0;
    bool calibValid_ = false, imuOk_ = false, focusSet_ = false;
    bool ownsVehicle_ = false, beatRequired_ = false, appliedAeb_ = false, appliedPerc_ = false;
    double appliedCap_ = -1.0, lastDuty_ = 0.0, vehSteer_ = -75.0;
    const char* lastReason_ = "";
    fusion::AebState lastAeb_ = fusion::AebState::Off;
    std::string note_;
};

}  // namespace rc
