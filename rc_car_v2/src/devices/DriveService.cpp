#include "DriveService.h"

#include "core/Log.h"
#include "hal/HalError.h"
#include "rt/CpuAffinity.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <thread>

namespace rc {

// DriveOutput that may or may not have a board behind it. Thread-safe.
class DriveService::ManagedOutput : public DriveOutput {
public:
    ManagedOutput(const hal::RobotHatConfig& cfg, bool simulated) : cfg_(cfg), simulated_(simulated) {}

    void setSpeed(double percent) override {
        std::lock_guard<std::mutex> lock(mutex_);
        if (simulated_) return;
        if (!hat_) {
            if (std::abs(percent) > 0.001) throw std::runtime_error("motor board not connected");
            return;   // "stop" on an absent board is trivially satisfied
        }
        // A stop must not be lost to a transient bus error: retry before giving up on the board.
        const int attempts = std::abs(percent) < 0.001 ? 3 : 1;
        for (int i = 1;; ++i) {
            try {
                hat_->setSpeed(percent);
                return;
            } catch (const std::exception& e) {
                if (i < attempts) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    continue;
                }
                dropLocked(e.what());
                throw;   // VehicleController keeps retrying the stop; connect() writes zero first
            }
        }
    }

    void setSteering(double angle) override {
        std::lock_guard<std::mutex> lock(mutex_);
        steering_ = angle;
        hasSteering_ = true;
        if (simulated_ || !hat_) return;
        try {
            hat_->setSteering(angle);
        } catch (const std::exception& e) {
            dropLocked(e.what());
            throw;
        }
    }

    void setMount(double pan, double tilt) {
        std::lock_guard<std::mutex> lock(mutex_);
        pan_ = std::clamp(std::isfinite(pan) ? pan : cfg_.panCenter, cfg_.panMin, cfg_.panMax);
        tilt_ = std::clamp(std::isfinite(tilt) ? tilt : cfg_.tiltCenter, cfg_.tiltMin, cfg_.tiltMax);
        armed_ = true;
        if (simulated_ || !hat_) return;
        try {
            hat_->setPan(pan_);
            hat_->setTilt(tilt_);
        } catch (const std::exception& e) {
            dropLocked(e.what());   // the supervisor reconnects and re-applies the mount
        }
    }

    MountState mount() const {
        std::lock_guard<std::mutex> lock(mutex_);
        MountState m;
        m.armed = armed_;
        m.pan = armed_ ? pan_ : cfg_.panCenter;
        m.tilt = armed_ ? tilt_ : cfg_.tiltCenter;
        m.panCenter = cfg_.panCenter;
        m.tiltCenter = cfg_.tiltCenter;
        return m;
    }

    // Called by the supervisor thread only. Returns status for the health cell.
    DeviceStatus connect(std::string& detail, std::string& endpoint) {
        double steer;
        bool hasSteer;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            steer = steering_;
            hasSteer = hasSteering_;
        }
        try {
            auto hat = std::make_unique<hal::RobotHat>(cfg_);   // leaves motors stopped
            if (hasSteer) hat->setSteering(steer);
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (armed_) {   // re-apply only a mount the user has commanded
                    hat->setPan(pan_);
                    hat->setTilt(tilt_);
                }
            }
            endpoint = hat->endpoint();
            std::lock_guard<std::mutex> lock(mutex_);
            hat_ = std::move(hat);
            lostReason_.clear();
            detail = "Robot HAT ready";
            return DeviceStatus::Ok;
        } catch (const hal::HalError& e) {
            detail = e.deviceMissing() ? "not responding" : e.what();
            if (e.code() == EBUSY) detail = "GPIO busy (another robot_app running?)";
            return e.deviceMissing() ? DeviceStatus::Absent : DeviceStatus::Fault;
        } catch (const std::exception& e) {
            detail = e.what();
            return DeviceStatus::Fault;
        }
    }

    // Periodic write while idle. Returns false (and drops the board) on failure.
    bool keepAlive() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!hat_) return false;
        try {
            if (hasSteering_) hat_->setSteering(steering_);
            if (armed_) {
                hat_->setPan(pan_);
                hat_->setTilt(tilt_);
            }
            return true;
        } catch (const std::exception& e) {
            dropLocked(e.what());
            return false;
        }
    }

    bool connected() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return hat_ != nullptr;
    }

    std::string takeLostReason() {
        std::lock_guard<std::mutex> lock(mutex_);
        std::string r;
        r.swap(lostReason_);
        return r;
    }

    void disconnect() {
        std::lock_guard<std::mutex> lock(mutex_);
        hat_.reset();   // destructor stops the motors (best effort)
    }

private:
    void dropLocked(const std::string& why) {
        hat_.reset();
        lostReason_ = why;
    }

    hal::RobotHatConfig cfg_;
    bool simulated_;
    mutable std::mutex mutex_;
    std::unique_ptr<hal::RobotHat> hat_;
    double steering_ = 0.0;
    bool hasSteering_ = false;
    bool armed_ = false;
    double pan_ = 0.0, tilt_ = 0.0;
    std::string lostReason_;
};

DriveService::DriveService(DriveConfig config) : cfg_(std::move(config)) {
    output_ = std::make_unique<ManagedOutput>(cfg_.hat, cfg_.mode == "simulated");
    vehicle_ = std::make_unique<VehicleController>(*output_, cfg_.vehicle);
    if (cfg_.mode == "off") {
        health_.set(DeviceStatus::Disabled, "disabled in config");
        vehicle_->setInhibit("motor", true, "motor disabled");
    } else if (cfg_.mode == "simulated") {
        health_.set(DeviceStatus::Ok, "simulated (no hardware)", "sim");
    } else {
        health_.set(DeviceStatus::Absent, "searching");
        vehicle_->setInhibit("motor", true, "motor board absent");
    }
}

DriveService::~DriveService() { stop(); }

void DriveService::start() {
    vehicle_->start();
    if (cfg_.mode == "hardware" && !thread_.joinable()) {
        stop_ = false;
        thread_ = std::thread([this] {
            const rt::RuntimeConfig rcfg = rt::runtimeConfig();
            rt::enterThread("rc-drive", rcfg.ioCore, rt::Sched::Fifo, rcfg.rt.drive);   // FIFO only where allowed
            run();
        });
    }
}

void DriveService::stop() {
    {
        std::lock_guard<std::mutex> lock(wakeMutex_);
        stop_ = true;
    }
    wake_.notify_all();
    if (thread_.joinable()) thread_.join();
    vehicle_->shutdown();
    output_->disconnect();
}

bool DriveService::sleepInterruptible(int ms) {
    std::unique_lock<std::mutex> lock(wakeMutex_);
    return !wake_.wait_for(lock, std::chrono::milliseconds(ms), [this] { return stop_.load(); });
}

DriveSnapshot DriveService::snapshot() const {
    return {output_->mount(), health_.get(), vehicle_->state(), cfg_.mode};
}

void DriveService::mountTo(double pan, double tilt) {
    if (cfg_.mode != "off") output_->setMount(pan, tilt);
}

void DriveService::mountMove(double dPan, double dTilt) {
    const auto m = output_->mount();   // not armed: start from the configured centre
    mountTo(m.pan + dPan, m.tilt + dTilt);
}

void DriveService::mountCenter() { mountTo(cfg_.hat.panCenter, cfg_.hat.tiltCenter); }

MountState DriveService::mount() const { return output_->mount(); }

void DriveService::run() {
    try {
        runLoop();
    } catch (const std::exception& e) {
        logError("MOTOR", std::string("supervisor crashed: ") + e.what());
        vehicle_->emergencyStop("motor supervisor crashed");
        vehicle_->setInhibit("motor", true, "motor supervisor crashed");
        health_.set(DeviceStatus::Fault, "supervisor crashed");
    }
}

void DriveService::runLoop() {
    Backoff backoff(1000, 10000);
    Clock::time_point lastKeepAlive = Clock::now();
    while (!stop_.load()) {
        if (!output_->connected()) {
            const std::string lost = output_->takeLostReason();
            if (!lost.empty()) {
                health_.set(DeviceStatus::Fault, "lost: " + lost);
                vehicle_->setInhibit("motor", true, "motor board fault");
                backoff.fail();
            }
            if (backoff.ready()) {
                std::string detail, endpoint;
                const DeviceStatus st = output_->connect(detail, endpoint);
                health_.set(st, detail, endpoint);
                if (st == DeviceStatus::Ok) {
                    backoff.reset();
                    lastKeepAlive = Clock::now();
                    vehicle_->stop();   // never resume motion after a reconnect
                    vehicle_->setInhibit("motor", false);
                } else {
                    vehicle_->setInhibit("motor", true, st == DeviceStatus::Absent ? "motor board absent" : "motor board fault");
                    backoff.fail();
                }
            }
        } else if (secondsSince(lastKeepAlive) * 1000.0 >= cfg_.keepAliveMs) {
            lastKeepAlive = Clock::now();
            output_->keepAlive();   // failure is picked up by the !connected branch
        }
        if (!sleepInterruptible(200)) break;
    }
}

}  // namespace rc
