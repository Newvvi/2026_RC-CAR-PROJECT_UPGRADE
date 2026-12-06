#include "ImuService.h"

#include "hal/Bno055.h"
#include "hal/HalError.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>

namespace rc {
namespace {
double wrap360(double d) {
    d = std::fmod(d, 360.0);
    return d < 0 ? d + 360.0 : d;
}
}  // namespace

ImuService::ImuService(ImuConfig config) : cfg_(std::move(config)) {
    if (!cfg_.enabled) health_.set(DeviceStatus::Disabled, "disabled in config");
}

ImuService::~ImuService() { stop(); }

void ImuService::start() {
    if (!cfg_.enabled || thread_.joinable()) return;
    stop_ = false;
    thread_ = std::thread([this] {
        while (!stop_.load()) {
            try {
                run();
                return;
            } catch (const std::exception& e) {
                health_.set(DeviceStatus::Fault, std::string("thread error: ") + e.what());
                sleepInterruptible(1000);
            }
        }
    });
}

void ImuService::stop() {
    {
        std::lock_guard<std::mutex> lock(wakeMutex_);
        stop_ = true;
    }
    wake_.notify_all();
    if (thread_.joinable()) thread_.join();
}

bool ImuService::sleepInterruptible(int ms) {
    std::unique_lock<std::mutex> lock(wakeMutex_);
    return !wake_.wait_for(lock, std::chrono::milliseconds(ms), [this] { return stop_.load(); });
}

ImuSnapshot ImuService::snapshot() const {
    ImuSnapshot s;
    s.health = health_.get();
    std::lock_guard<std::mutex> lock(mutex_);
    s.sample = sample_;
    return s;
}

void ImuService::run() {
    char ep[48];
    std::snprintf(ep, sizeof(ep), "%s:0x%02X", cfg_.i2cBus.c_str(), cfg_.address);
    const std::string endpoint = ep;
    const int periodMs = cfg_.pollHz > 0 ? std::max(1, 1000 / cfg_.pollHz) : 20;
    Backoff backoff(1000, 10000);
    std::unique_ptr<hal::Bno055> imu;
    int failures = 0;
    Clock::time_point lastCalib{};

    while (!stop_.load()) {
        if (!imu) {
            if (!backoff.ready()) {
                if (!sleepInterruptible(static_cast<int>(std::min<long long>(backoff.waitMs(), 500)))) break;
                continue;
            }
            try {
                imu = std::make_unique<hal::Bno055>(cfg_.address, cfg_.i2cBus);
                failures = 0;
                backoff.reset();
                health_.set(DeviceStatus::Ok, "NDOF mode", endpoint);
            } catch (const hal::HalError& e) {
                health_.set(e.deviceMissing() ? DeviceStatus::Absent : DeviceStatus::Fault,
                            e.deviceMissing() ? "not responding" : e.what(), endpoint);
                backoff.fail();
            } catch (const std::exception& e) {
                health_.set(DeviceStatus::Fault, e.what(), endpoint);
                backoff.fail();
            }
            continue;
        }

        try {
            const auto euler = imu->readEuler();
            ImuSample s;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                s = sample_;
            }
            if (secondsSince(lastCalib) > 1.0) {
                const auto c = imu->readCalibration();
                s.calSys = c.sys;
                s.calGyro = c.gyro;
                s.calAccel = c.accel;
                s.calMag = c.mag;
                lastCalib = Clock::now();
            }
            s.valid = true;
            s.rawHeadingDeg = euler.headingDeg;
            s.headingDeg = wrap360(euler.headingDeg + cfg_.magDeclinationDeg + cfg_.yawOffsetDeg);
            s.rollDeg = euler.rollDeg;
            s.pitchDeg = euler.pitchDeg;
            s.stamp = Clock::now();
            {
                std::lock_guard<std::mutex> lock(mutex_);
                sample_ = s;
            }
            failures = 0;
        } catch (const std::exception& e) {
            if (++failures >= cfg_.failLimit) {
                imu.reset();
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    sample_.valid = false;
                }
                health_.set(DeviceStatus::Fault, std::string("lost: ") + e.what(), endpoint);
                backoff.fail();
                continue;
            }
        }
        if (!sleepInterruptible(periodMs)) break;
    }
}

}  // namespace rc
