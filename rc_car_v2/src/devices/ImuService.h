#pragma once
// BNO055 IMU in a background thread: probe -> 50 Hz polling -> drop on errors -> reconnect with backoff.
#include "core/DeviceHealth.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>

namespace rc {

struct ImuConfig {
    bool enabled = true;
    std::string i2cBus = "/dev/i2c-1";
    std::uint8_t address = 0x28;
    int pollHz = 50;
    int failLimit = 5;                  // consecutive read errors before the device is dropped
    double magDeclinationDeg = -8.0;    // Seoul ~8 deg W: true = magnetic + declination
    double yawOffsetDeg = 0.0;          // IMU mounting offset vs vehicle forward
};

struct ImuSample {
    bool valid = false;
    double headingDeg = 0.0;            // true north, clockwise, 0..360 (declination + offset applied)
    double rawHeadingDeg = 0.0;         // sensor (magnetic)
    double rollDeg = 0.0, pitchDeg = 0.0;
    int calSys = 0, calGyro = 0, calAccel = 0, calMag = 0;
    Clock::time_point stamp{};
};

struct ImuSnapshot {
    DeviceHealth health;
    ImuSample sample;
    bool headingTrusted() const { return health.ok() && sample.valid && sample.calMag >= 3; }
};

class ImuService {
public:
    explicit ImuService(ImuConfig config);
    ~ImuService();
    ImuService(const ImuService&) = delete;
    ImuService& operator=(const ImuService&) = delete;

    void start();
    void stop();
    ImuSnapshot snapshot() const;

private:
    void run();
    bool sleepInterruptible(int ms);

    ImuConfig cfg_;
    HealthCell health_{"IMU"};
    std::thread thread_;
    std::atomic<bool> stop_{false};
    std::mutex wakeMutex_;
    std::condition_variable wake_;
    mutable std::mutex mutex_;
    ImuSample sample_;
};

}  // namespace rc
