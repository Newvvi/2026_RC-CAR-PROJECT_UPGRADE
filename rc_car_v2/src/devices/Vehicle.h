#pragma once
// Safe drive layer (ported from opt_v2 Vehicle.h):
//  - lease: each drive() extends permission by leaseMs; releasing the key stops the car.
//  - heartbeat watchdog: if the UI/control loop stalls, the motors stop.
//  - inhibits: any module can block driving (motor board absent, camera stalled, ...).
//  - output errors never escape; stop is retried on the next tick.
// V3 (ARCHITECTURE_V3 §6.8):
//  - one command owner at a time (Manual = keys/UI, Autonomy = rc-pfc); switching owner stops the car, and
//    stop()/emergencyStop() are always accepted from anyone.
//  - Autonomy commands forward duty only (>= 0) and must keep refreshing its lease (driveAt at control rate).
//  - named heartbeats that must stay fresh while registered (rc-pfc "pfc"): a stalled supervisor stops the car.
//  - forward-only inhibits (AEB) and forward caps (speed limits) that still allow reversing away.
#include "core/Clock.h"
#include "rt/PiMutex.h"

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>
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

enum class CmdOwner : std::uint8_t { Manual, Autonomy };
const char* toString(CmdOwner o);

class VehicleController {
public:
    struct State {
        double speedSetting = 0, driveCommand = 0, target = 0, steering = 0;
        int leaseRemainingMs = -1;
        bool outputError = false;
        bool blocked = false;
        std::string blockReason, lastEvent;
        double lastEventAgeS = -1.0;
        // V3
        CmdOwner owner = CmdOwner::Manual;
        bool forwardBlocked = false;
        std::string forwardReason;
        double forwardCap = -1.0;      // < 0 = none
        std::string staleBeat;         // a required heartbeat that is overdue ("" = all fresh)
    };

    VehicleController(DriveOutput& output, VehicleConfig config);
    ~VehicleController();
    VehicleController(const VehicleController&) = delete;
    VehicleController& operator=(const VehicleController&) = delete;

    void start();
    void shutdown();                    // stop thread, motors off, steering centred
    void heartbeat();

    bool drive(int direction);          // +1 forward, -1 reverse; false when blocked (Manual owner only)
    void stop();
    void emergencyStop(const std::string& reason);
    void setInhibit(const std::string& source, bool on, const std::string& reason = {});
    void steerBy(double delta);         // Manual owner only
    void steerTo(double angle);         // Manual owner only
    void steerCenter();                 // Manual owner only
    void changeSpeedSetting(double delta);
    void setSpeedSetting(double value);

    // ---- V3 (ARCHITECTURE_V3 §6.3)
    bool setOwner(CmdOwner owner, const std::string& why = {});   // true if it changed (the car was stopped)
    CmdOwner owner() const;
    // Duty command from `owner` (must be the current owner). Autonomy: pct >= 0 only. Extends the lease.
    // false (and target 0) when blocked, forward-inhibited, not the owner, or a required heartbeat is stale.
    bool driveAt(double signedPct, CmdOwner owner);
    bool steerAt(double angle, CmdOwner owner);   // clamped; false if not the owner
    // Named heartbeats. "ui" is the V2 heartbeat(); others ("pfc") stop the car while required and overdue.
    void heartbeat(std::string_view source);
    void requireHeartbeat(std::string_view source, bool on, int timeoutMs = 0);   // 0 = heartbeatTimeoutMs
    void setForwardInhibit(const std::string& source, bool on, const std::string& reason = {});
    void setForwardCap(const std::string& source, double pct);   // pct < 0 removes the cap

    State state() const;
    const VehicleConfig& config() const { return cfg_; }

private:
    struct NamedBeat {
        Clock::time_point last{};
        int timeoutMs = 0;
        bool required = false;
    };
    void watchdog();
    void tickLocked(Clock::time_point now);
    void applyLocked(double dtSec);
    void recordEventLocked(const std::string& text);
    void setSteeringLocked(double angle);
    double limitForwardLocked(double pct) const;
    const std::string* staleBeatLocked(Clock::time_point now) const;

    DriveOutput& out_;
    VehicleConfig cfg_;
    mutable rt::PiMutex mutex_;   // priority inheritance: rc-pfc / UI / watchdog share it
    std::condition_variable_any cv_;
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
    // V3
    CmdOwner owner_ = CmdOwner::Manual;
    std::map<std::string, NamedBeat, std::less<>> beats_;
    std::map<std::string, std::string> forwardInhibits_;
    std::map<std::string, double> forwardCaps_;
};

}  // namespace rc
