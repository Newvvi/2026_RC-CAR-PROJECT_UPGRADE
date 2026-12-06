#include "Vehicle.h"

#include <algorithm>
#include <cmath>
#include <iostream>

namespace {

class NullDrive : public DriveOutput {
public:
    void setSpeed(double percent) override {
        if (percent != lastSpeed_) {
            std::cout << "[NullDrive] speed " << percent << "%" << std::endl;
            lastSpeed_ = percent;
        }
    }
    void setSteering(double angle) override {
        if (angle != lastAngle_) {
            std::cout << "[NullDrive] steering " << angle << std::endl;
            lastAngle_ = angle;
        }
    }
    std::string describe() const override { return "NONE (dry-run, motors untouched)"; }

private:
    double lastSpeed_ = 0.0, lastAngle_ = 1e9;
};

}  // namespace

std::unique_ptr<DriveOutput> makeNullDrive() { return std::make_unique<NullDrive>(); }

VehicleController::VehicleController(std::unique_ptr<DriveOutput> output, VehicleConfig config)
    : out_(std::move(output)), cfg_(config), speedSetting_(config.speedSetting), steering_(config.steerCenter) {
    lastTick_ = Clock::now();
    lastBeat_ = lastTick_;
    try {
        out_->setSpeed(0.0);
        out_->setSteering(steering_);
    } catch (const std::exception& e) {
        fault_ = true;
        recordEventLocked(std::string("init error: ") + e.what());
    }
}

VehicleController::~VehicleController() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        quit_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
    try {                                   // 어떤 경로로 종료되든 마지막에 정지 + 조향 중앙
        out_->setSpeed(0.0);
        out_->setSteering(cfg_.steerCenter);
    } catch (...) {
    }
}

void VehicleController::start() {
    if (thread_.joinable()) return;
    thread_ = std::thread([this] { watchdog(); });
}

void VehicleController::heartbeat() {
    std::lock_guard<std::mutex> lock(mutex_);
    lastBeat_ = Clock::now();
    beatEnabled_ = true;
}

bool VehicleController::drive(int direction) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (blocked_) return false;
    const double want = (direction >= 0 ? 1.0 : -1.0) * speedSetting_;
    target_ = want;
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

void VehicleController::setBlocked(bool blocked, const std::string& reason) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (blocked == blocked_) return;
    blocked_ = blocked;
    blockReason_ = blocked ? reason : "";
    if (blocked) {
        target_ = 0.0;
        applyLocked(0.0);
        recordEventLocked("blocked: " + reason);
    } else {
        recordEventLocked("unblocked");
    }
}

void VehicleController::steerBy(double delta) {
    std::lock_guard<std::mutex> lock(mutex_);
    setSteeringLocked(std::clamp(steering_ + delta, cfg_.steerMin, cfg_.steerMax));
}

void VehicleController::steerCenter() {
    std::lock_guard<std::mutex> lock(mutex_);
    setSteeringLocked(cfg_.steerCenter);
}

void VehicleController::changeSpeedSetting(double delta) {
    std::lock_guard<std::mutex> lock(mutex_);
    speedSetting_ = std::clamp(speedSetting_ + delta, cfg_.speedMin, cfg_.speedMax);
    if (target_ != 0.0) {                    // 주행 중이면 새 속도 설정을 바로 반영(방향 유지)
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
    if (target_ != 0.0 && cfg_.leaseMs > 0) {
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(leaseUntil_ - Clock::now()).count();
        s.leaseRemainingMs = static_cast<int>(std::max<long long>(0, ms));
    }
    s.fault = fault_;
    s.blocked = blocked_;
    s.blockReason = blockReason_;
    s.lastEvent = lastEvent_;
    s.lastEventAgeS = hasEvent_ ? secondsSince(lastEventTime_) : -1.0;
    s.output = out_->describe();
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
            recordEventLocked("drive lease expired -> stop");
        } else if (beatEnabled_ &&
                   std::chrono::duration_cast<std::chrono::milliseconds>(now - lastBeat_).count() > cfg_.heartbeatTimeoutMs) {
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
            next = 0.0;                                   // 방향 전환은 먼저 정지
        } else if (std::abs(target_) > std::abs(current_)) {   // 가속만 제한, 감속/정지는 즉시
            const double step = cfg_.accelPctPerSec * dtSec;    // 키 입력 직후(dt=0)는 변화 없음 -> 다음 tick부터 가속
            const double diff = target_ - current_;
            next = current_ + std::copysign(std::min(std::abs(diff), step), diff);
        }
    }
    if (next == current_) return;
    try {
        out_->setSpeed(next);
        current_ = next;
        fault_ = false;                                         // 출력이 다시 정상으로 돌아옴
    } catch (const std::exception& e) {
        fault_ = true;
        target_ = 0.0;                                          // current_는 그대로 두어 다음 tick에 정지를 다시 시도
        recordEventLocked(std::string("drive output error: ") + e.what());
    }
}

void VehicleController::setSteeringLocked(double angle) {
    try {
        out_->setSteering(angle);
        steering_ = angle;
    } catch (const std::exception& e) {
        fault_ = true;
        recordEventLocked(std::string("steering output error: ") + e.what());
    }
}

void VehicleController::recordEventLocked(const std::string& text) {
    lastEvent_ = text;
    lastEventTime_ = Clock::now();
    hasEvent_ = true;
    std::cerr << "[Vehicle] " << text << std::endl;
}
