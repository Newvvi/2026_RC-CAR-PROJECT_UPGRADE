#pragma once
// Safe drive layer (ported from opt_v2 Vehicle.h):
//  - lease: each drive() extends permission by leaseMs; releasing the key stops the car.
//  - heartbeat watchdog: if the UI/control loop stalls, the motors stop.
//  - inhibits: any module can block driving (motor board absent, camera stalled, ...).
//  - output errors never escape; stop is retried on the next tick.
#include "core/Clock.h"

#include <condition_variable>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace rc {

class DriveOutput {
public:
    virtual ~DriveOutput() = default;
    virtual void setSpeed(double percent) = 0;   // -100..100; may throw
    virtual void setSteering(double angle) = 0;  // may throw
};

struct VehicleConfig {
    int leaseMs = 600;                 // 0 = toggle mode (original behaviour)
    double accelPctPerSec = 0.0;       // 0 = immediate
    int heartbeatTimeoutMs = 700;
    double steerCenter = -75.0, steerMin = -90.0, steerMax = -50.0, steerStep = 1.0;
    double speedSetting = 30.0, speedMin = 10.0, speedMax = 100.0, speedStep = 5.0;
};

class VehicleController {
public:
    struct State {
        double speedSetting = 0, driveCommand = 0, target = 0, steering = 0;
        int leaseRemainingMs = -1;
        bool outputError = false;
        bool blocked = false;
        std::string blockReason, lastEvent;
        double lastEventAgeS = -1.0;
    };

    VehicleController(DriveOutput& output, VehicleConfig config);
    ~VehicleController();
    VehicleController(const VehicleController&) = delete;
    VehicleController& operator=(const VehicleController&) = delete;

    void start();
    void shutdown();                    // stop thread, motors off, steering centred
    void heartbeat();

    bool drive(int direction);          // +1 forward, -1 reverse; false when blocked
    void stop();
    void emergencyStop(const std::string& reason);
    void setInhibit(const std::string& source, bool on, const std::string& reason = {});
    void steerBy(double delta);
    void steerTo(double angle);
    void steerCenter();
    void changeSpeedSetting(double delta);
    void setSpeedSetting(double value);

    State state() const;
    const VehicleConfig& config() const { return cfg_; }

private:
    void watchdog();
    void tickLocked(Clock::time_point now);
    void applyLocked(double dtSec);
    void recordEventLocked(const std::string& text);
    void setSteeringLocked(double angle);

    DriveOutput& out_;
    VehicleConfig cfg_;
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::thread thread_;
    bool quit_ = false;

    double speedSetting_;
    double target_ = 0.0, current_ = 0.0;
    double steering_;
    Clock::time_point leaseUntil_{}, lastTick_{};
    bool outputError_ = false;
    std::map<std::string, std::string> inhibits_;
    std::string lastEvent_;
    Clock::time_point lastEventTime_{};
    bool hasEvent_ = false;
    bool beatEnabled_ = false;
    Clock::time_point lastBeat_{};
};

}  // namespace rc
