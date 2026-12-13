#include "Vehicle.h"

#include "core/Log.h"
#include "rt/CpuAffinity.h"

#include <algorithm>
#include <cmath>
#include <mutex>

namespace rc {

using Lock = std::lock_guard<rt::PiMutex>;

const char* toString(CmdOwner o) { return o == CmdOwner::Autonomy ? "AUTONOMY" : "MANUAL"; }

VehicleController::VehicleController(DriveOutput& output, VehicleConfig config)
    : out_(output), cfg_(config), speedSetting_(config.speedSetting), steering_(config.steerCenter) {
    lastTick_ = Clock::now();
    lastBeat_ = lastTick_;
    Lock lock(mutex_);
    try {
        out_.setSpeed(0.0);
        out_.setSteering(steering_);
    } catch (const std::exception& e) {
        outputError_ = true;
        recordEventLocked(std::string("init: ") + e.what());
    }
}

VehicleController::~VehicleController() { shutdown(); }

void VehicleController::start() {
    Lock lock(mutex_);
    if (thread_.joinable() || quit_) return;
    thread_ = std::thread([this] {
        const rt::RuntimeConfig rcfg = rt::runtimeConfig();
        rt::enterThread("rc-veh-wd", rcfg.ioCore, rt::Sched::Fifo, rcfg.rt.watchdog);   // FIFO only where allowed
        watchdog();
    });
}

void VehicleController::shutdown() {
    {
        Lock lock(mutex_);
        quit_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
    Lock lock(mutex_);
    target_ = 0.0;
    try {
        out_.setSpeed(0.0);
        current_ = 0.0;
        out_.setSteering(cfg_.steerCenter);
    } catch (...) {
    }
}

void VehicleController::heartbeat() {
    Lock lock(mutex_);
    lastBeat_ = Clock::now();
    beatEnabled_ = true;
}

bool VehicleController::drive(int direction) {
    Lock lock(mutex_);
    if (!inhibits_.empty() || quit_ || owner_ != CmdOwner::Manual) return false;
    if (direction >= 0 && !forwardInhibits_.empty()) {
        target_ = 0.0;
        applyLocked(0.0);
        return false;
    }
    if (staleBeatLocked(Clock::now())) return false;
    target_ = limitForwardLocked((direction >= 0 ? 1.0 : -1.0) * speedSetting_);
    if (cfg_.leaseMs > 0) leaseUntil_ = Clock::now() + std::chrono::milliseconds(cfg_.leaseMs);
    applyLocked(0.0);
    return true;
}

void VehicleController::stop() {
    Lock lock(mutex_);
    target_ = 0.0;
    applyLocked(0.0);
}

void VehicleController::emergencyStop(const std::string& reason) {
    Lock lock(mutex_);
    target_ = 0.0;
    applyLocked(0.0);
    recordEventLocked(reason);
}

void VehicleController::setInhibit(const std::string& source, bool on, const std::string& reason) {
    Lock lock(mutex_);
    const auto it = inhibits_.find(source);
    if (on) {
        if (it != inhibits_.end() && it->second == reason) return;
        inhibits_[source] = reason;
        target_ = 0.0;
        applyLocked(0.0);
        recordEventLocked("drive blocked: " + reason);
    } else if (it != inhibits_.end()) {
        inhibits_.erase(it);
        recordEventLocked("drive unblocked (" + source + ")");
    }
}

void VehicleController::steerBy(double delta) {
    Lock lock(mutex_);
    if (owner_ != CmdOwner::Manual) return;
    setSteeringLocked(std::clamp(steering_ + delta, cfg_.steerMin, cfg_.steerMax));
}

void VehicleController::steerTo(double angle) {
    Lock lock(mutex_);
    if (owner_ != CmdOwner::Manual) return;
    setSteeringLocked(std::clamp(angle, cfg_.steerMin, cfg_.steerMax));
}

void VehicleController::steerCenter() {
    Lock lock(mutex_);
    if (owner_ != CmdOwner::Manual) return;
    setSteeringLocked(cfg_.steerCenter);
}

void VehicleController::changeSpeedSetting(double delta) {
    Lock lock(mutex_);
    speedSetting_ = std::clamp(speedSetting_ + delta, cfg_.speedMin, cfg_.speedMax);
    if (target_ != 0.0 && owner_ == CmdOwner::Manual) {
        target_ = limitForwardLocked(target_ > 0.0 ? speedSetting_ : -speedSetting_);
        applyLocked(0.0);
    }
}

void VehicleController::setSpeedSetting(double value) {
    Lock lock(mutex_);
    speedSetting_ = std::clamp(value, cfg_.speedMin, cfg_.speedMax);
    if (target_ != 0.0 && owner_ == CmdOwner::Manual) {
        target_ = limitForwardLocked(target_ > 0.0 ? speedSetting_ : -speedSetting_);
        applyLocked(0.0);
    }
}

// ---------------------------------------------------------------- V3
bool VehicleController::setOwner(CmdOwner owner, const std::string& why) {
    Lock lock(mutex_);
    if (owner == owner_) return false;
    owner_ = owner;
    target_ = 0.0;   // never carry a command across owners
    applyLocked(0.0);
    recordEventLocked(std::string("owner -> ") + toString(owner) + (why.empty() ? "" : " (" + why + ")"));
    return true;
}

CmdOwner VehicleController::owner() const {
    Lock lock(mutex_);
    return owner_;
}

bool VehicleController::driveAt(double pct, CmdOwner owner) {
    Lock lock(mutex_);
    if (quit_ || owner != owner_) return false;
    const auto now = Clock::now();
    bool ok = std::isfinite(pct) && inhibits_.empty() && !staleBeatLocked(now);
    if (ok && owner == CmdOwner::Autonomy && pct < 0.0) ok = false;   // autonomy never reverses
    if (ok && pct > 0.0 && !forwardInhibits_.empty()) ok = false;
    if (!ok) {
        target_ = 0.0;
        applyLocked(0.0);
        return false;
    }
    target_ = limitForwardLocked(std::clamp(pct, -cfg_.speedMax, cfg_.speedMax));
    if (cfg_.leaseMs > 0) leaseUntil_ = now + std::chrono::milliseconds(cfg_.leaseMs);
    applyLocked(0.0);
    return true;
}

bool VehicleController::steerAt(double angle, CmdOwner owner) {
    Lock lock(mutex_);
    if (quit_ || owner != owner_ || !std::isfinite(angle)) return false;   // after shutdown the servo stays centred
    const double a = std::clamp(angle, cfg_.steerMin, cfg_.steerMax);
    if (a != steering_) setSteeringLocked(a);
    return true;
}

void VehicleController::heartbeat(std::string_view source) {
    if (source == "ui") {   // the V2 heartbeat
        heartbeat();
        return;
    }
    Lock lock(mutex_);
    auto it = beats_.find(source);
    if (it == beats_.end()) it = beats_.emplace(std::string(source), NamedBeat{}).first;
    it->second.last = Clock::now();
}

void VehicleController::requireHeartbeat(std::string_view source, bool on, int timeoutMs) {
    Lock lock(mutex_);
    auto it = beats_.find(source);
    if (!on) {
        if (it != beats_.end()) it->second.required = false;
        return;
    }
    if (it == beats_.end()) it = beats_.emplace(std::string(source), NamedBeat{}).first;
    it->second.required = true;
    it->second.timeoutMs = timeoutMs > 0 ? timeoutMs : cfg_.heartbeatTimeoutMs;
    it->second.last = Clock::now();   // the grace period starts now
}

void VehicleController::setForwardInhibit(const std::string& source, bool on, const std::string& reason) {
    Lock lock(mutex_);
    const auto it = forwardInhibits_.find(source);
    if (on) {
        if (it != forwardInhibits_.end() && it->second == reason) return;
        forwardInhibits_[source] = reason;
        if (target_ > 0.0) {
            target_ = 0.0;
            applyLocked(0.0);
        }
        recordEventLocked("forward blocked: " + reason);
    } else if (it != forwardInhibits_.end()) {
        forwardInhibits_.erase(it);
        recordEventLocked("forward unblocked (" + source + ")");
    }
}

void VehicleController::setForwardCap(const std::string& source, double pct) {
    Lock lock(mutex_);
    if (pct < 0.0 || !std::isfinite(pct)) {
        forwardCaps_.erase(source);
        return;
    }
    forwardCaps_[source] = pct;
    if (target_ > pct) {
        target_ = limitForwardLocked(target_);
        applyLocked(0.0);
    }
}

double VehicleController::limitForwardLocked(double pct) const {
    if (pct <= 0.0) return pct;
    if (!forwardInhibits_.empty()) return 0.0;
    for (const auto& kv : forwardCaps_) pct = std::min(pct, kv.second);
    return pct;
}

const std::string* VehicleController::staleBeatLocked(Clock::time_point now) const {
    for (const auto& kv : beats_)
        if (kv.second.required && now - kv.second.last > std::chrono::milliseconds(kv.second.timeoutMs)) return &kv.first;
    return nullptr;
}

VehicleController::State VehicleController::state() const {
    Lock lock(mutex_);
    State s;
    s.speedSetting = speedSetting_;
    s.driveCommand = current_;
    s.target = target_;
    s.steering = steering_;
    if (target_ != 0.0 && cfg_.leaseMs > 0)
        s.leaseRemainingMs = static_cast<int>(std::max<long long>(0, msUntil(leaseUntil_)));
    s.outputError = outputError_;
    s.blocked = !inhibits_.empty();
    for (const auto& kv : inhibits_) s.blockReason += (s.blockReason.empty() ? "" : "; ") + kv.second;
    s.lastEvent = lastEvent_;
    s.lastEventAgeS = hasEvent_ ? secondsSince(lastEventTime_) : -1.0;
    s.owner = owner_;
    s.forwardBlocked = !forwardInhibits_.empty();
    for (const auto& kv : forwardInhibits_) s.forwardReason += (s.forwardReason.empty() ? "" : "; ") + kv.second;
    for (const auto& kv : forwardCaps_) s.forwardCap = s.forwardCap < 0.0 ? kv.second : std::min(s.forwardCap, kv.second);
    if (const std::string* stale = staleBeatLocked(Clock::now())) s.staleBeat = *stale;
    return s;
}

void VehicleController::watchdog() {
    std::unique_lock<rt::PiMutex> lock(mutex_);
    while (!quit_) {
        cv_.wait_for(lock, std::chrono::milliseconds(20), [this] { return quit_; });
        if (quit_) break;
        tickLocked(Clock::now());
    }
}

void VehicleController::tickLocked(Clock::time_point now) {
    const double dt = std::chrono::duration<double>(now - lastTick_).count();
    lastTick_ = now;
    if (target_ != 0.0) {
        if (cfg_.leaseMs > 0 && now > leaseUntil_) {
            target_ = 0.0;
        } else if (beatEnabled_ && now - lastBeat_ > std::chrono::milliseconds(cfg_.heartbeatTimeoutMs)) {
            target_ = 0.0;
            recordEventLocked("control loop stalled -> stop");
        } else if (const std::string* stale = staleBeatLocked(now)) {
            target_ = 0.0;
            recordEventLocked("heartbeat '" + *stale + "' lost -> stop");
        } else if (target_ > 0.0) {
            target_ = limitForwardLocked(target_);
        }
    }
    applyLocked(dt);
}

void VehicleController::applyLocked(double dtSec) {
    double next = target_;
    if (cfg_.accelPctPerSec > 0.0 && target_ != 0.0) {
        if (current_ * target_ < 0.0) {
            next = 0.0;
        } else if (std::abs(target_) > std::abs(current_)) {
            const double step = cfg_.accelPctPerSec * dtSec;
            const double diff = target_ - current_;
            next = current_ + std::copysign(std::min(std::abs(diff), step), diff);
        }
    }
    if (next == current_ && !outputError_) return;
    try {
        out_.setSpeed(next);
        current_ = next;
        if (outputError_) recordEventLocked("drive output recovered");
        outputError_ = false;
    } catch (const std::exception& e) {
        if (!outputError_) recordEventLocked(std::string("drive output error: ") + e.what());
        outputError_ = true;
        target_ = 0.0;   // keep current_ so the next tick retries a stop
    }
}

void VehicleController::setSteeringLocked(double angle) {
    steering_ = angle;   // remembered even if the board is absent; re-applied on reconnect
    try {
        out_.setSteering(angle);
    } catch (const std::exception& e) {
        recordEventLocked(std::string("steering output error: ") + e.what());
    }
}

void VehicleController::recordEventLocked(const std::string& text) {
    lastEvent_ = text;
    lastEventTime_ = Clock::now();
    hasEvent_ = true;
    logInfo("Vehicle", text);
}

}  // namespace rc
