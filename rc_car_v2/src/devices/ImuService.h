#pragma once
// BNO055 IMU in a background thread: probe -> 50 Hz polling -> drop on errors -> reconnect with backoff.
#include "core/DeviceHealth.h"
#include "fusion/MotionTypes.h"
#include "rt/Seqlock.h"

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
    // V3 motion (chip mounted Z up): yaw rate clockwise = sign * gyro_z; forward axis of the car in chip axes.
    double yawRateSign = -1.0;
    std::string forwardAxis = "+y";     // +x | -x | +y | -y
};

struct ImuSample {
    bool valid = false;
    double headingDeg = 0.0;            // true north, clockwise, 0..360 (declination + offset applied)
    double rawHeadingDeg = 0.0;         // sensor (magnetic)
    double rollDeg = 0.0, pitchDeg = 0.0;
    int calSys = 0, calGyro = 0, calAccel = 0, calMag = 0;
    Clock::time_point stamp{};
    // V3
    bool motionValid = false;
    double yawRateCwDps = 0.0;          // + = turning right
    double accelFwd = 0.0, accelLat = 0.0;   // m/s^2, gravity removed (BNO055 LIA)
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
    fusion::ImuHistory history() const { return history_.load(); }   // lock-free (Seqlock)

private:
    void run();
    bool sleepInterruptible(int ms);
    rt::Seqlock<fusion::ImuHistory> history_;
    fusion::ImuHistory local_;   // IMU thread only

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
