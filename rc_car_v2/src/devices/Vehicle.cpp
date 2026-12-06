#include "Vehicle.h"

#include "core/Log.h"

#include <algorithm>
#include <cmath>

namespace rc {

VehicleController::VehicleController(DriveOutput& output, VehicleConfig config)
    : out_(output), cfg_(config), speedSetting_(config.speedSetting), steering_(config.steerCenter) {
    lastTick_ = Clock::now();
    lastBeat_ = lastTick_;
    std::lock_guard<std::mutex> lock(mutex_);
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
    std::lock_guard<std::mutex> lock(mutex_);
    if (thread_.joinable() || quit_) return;
    thread_ = std::thread([this] { watchdog(); });
}

void VehicleController::shutdown() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        quit_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
    std::lock_guard<std::mutex> lock(mutex_);
    target_ = 0.0;
    try {
        out_.setSpeed(0.0);
        current_ = 0.0;
        out_.setSteering(cfg_.steerCenter);
    } catch (...) {
    }
}

void VehicleController::heartbeat() {
    std::lock_guard<std::mutex> lock(mutex_);
    lastBeat_ = Clock::now();
    beatEnabled_ = true;
}

bool VehicleController::drive(int direction) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!inhibits_.empty() || quit_) return false;
    target_ = (direction >= 0 ? 1.0 : -1.0) * speedSetting_;
    if (cfg_.leaseMs > 0) leaseUntil_ = Clock::now() + std::chrono::milliseconds(cfg_.leaseMs);
    applyLocked(0.0);
    return true;
}

void VehicleController::stop() {
    std::lock_guard<std::mutex> lock(mutex_);
    target_ = 0.0;
    applyLocked(0.0);
}

void VehicleController::emergencyStop(const std::string& reason) {
    std::lock_guard<std::mutex> lock(mutex_);
    target_ = 0.0;
    applyLocked(0.0);
    recordEventLocked(reason);
}

void VehicleController::setInhibit(const std::string& source, bool on, const std::string& reason) {
    std::lock_guard<std::mutex> lock(mutex_);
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
    std::lock_guard<std::mutex> lock(mutex_);
    setSteeringLocked(std::clamp(steering_ + delta, cfg_.steerMin, cfg_.steerMax));
}

void VehicleController::steerTo(double angle) {
    std::lock_guard<std::mutex> lock(mutex_);
    setSteeringLocked(std::clamp(angle, cfg_.steerMin, cfg_.steerMax));
}

void VehicleController::steerCenter() {
    std::lock_guard<std::mutex> lock(mutex_);
    setSteeringLocked(cfg_.steerCenter);
}

void VehicleController::changeSpeedSetting(double delta) {
    std::lock_guard<std::mutex> lock(mutex_);
    speedSetting_ = std::clamp(speedSetting_ + delta, cfg_.speedMin, cfg_.speedMax);
    if (target_ != 0.0) {
        target_ = target_ > 0.0 ? speedSetting_ : -speedSetting_;
        applyLocked(0.0);
    }
}

void VehicleController::setSpeedSetting(double value) {
    std::lock_guard<std::mutex> lock(mutex_);
    speedSetting_ = std::clamp(value, cfg_.speedMin, cfg_.speedMax);
    if (target_ != 0.0) {
        target_ = target_ > 0.0 ? speedSetting_ : -speedSetting_;
        applyLocked(0.0);
    }
}

VehicleController::State VehicleController::state() const {
    std::lock_guard<std::mutex> lock(mutex_);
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
    return s;
}

void VehicleController::watchdog() {
    std::unique_lock<std::mutex> lock(mutex_);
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
