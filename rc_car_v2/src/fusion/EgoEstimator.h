#pragma once
// Ego speed filter (ARCHITECTURE_V3 §6.3). State [v, b_a]; input: forward linear acceleration (BNO055 LIA).
// Pseudo-measurements: command model (sigma 0.3 m/s), ZUPT (0.02, or 0.1 without IMU), GPS speed (0.3 when
// FIX and v > 0.5 m/s). Without IMU the input is dropped and sigma_v grows, so the AEB margin widens by itself.
// Integrating LIA alone would drift within seconds on a vibrating RC car; the pseudo-measurements bound it.
#include "fusion/MotionTypes.h"
#include "fusion/WorldState.h"

#include <cstdint>

namespace rc::fusion {

struct EgoConfig {
    double mpsPerPct = 0.0;        // speed per duty % above the deadband; 0 = uncalibrated (no command model)
    double deadbandPct = 10.0;     // duty at which the car starts to move (drive.speed.min)
    double sigmaCmd = 0.3;
    double sigmaZupt = 0.02, sigmaZuptNoImu = 0.1;
    int zuptHoldMs = 300;
    double zuptGyroDps = 2.0;
    double zuptAccelStd = 0.3;     // m/s^2: LIA standard deviation over the hold window
    double sigmaGps = 0.3, gpsMinSpeed = 0.5;
    double sigmaAccel = 0.5;       // m/s^2/sqrt(Hz): white noise on the LIA input
    double sigmaBias = 0.05;       // m/s^2/sqrt(s): bias random walk
    double sigmaNoImu = 0.8;       // m/s/sqrt(s): speed random walk without IMU input
    int imuStaleMs = 100;          // newest IMU sample older than this = no IMU
    double maxSpeed = 6.0;
};

struct EgoInputs {
    std::int64_t tNs = 0;
    double dutyPct = 0.0;          // what the drive outputs now (signed, %)
    bool imuOk = false;
    const ImuHistory* imu = nullptr;
    bool gpsFix = false, gpsHasSpeed = false;
    double gpsSpeedMps = 0.0;
    std::int64_t gpsStampNs = 0;   // each GPS speed is used once
};

class EgoEstimator {
public:
    explicit EgoEstimator(EgoConfig c = {});
    void reset();
    EgoState step(const EgoInputs& in);
    const EgoState& state() const { return st_; }
    const EgoConfig& config() const { return cfg_; }
    void setConfig(const EgoConfig& c) { cfg_ = c; }
    // Command model alone (exposed for tests and the PF planner).
    double commandSpeed(double dutyPct) const;

private:
    void propagate(double accel, double dt);
    void measure(double z, double sigma);

    EgoConfig cfg_;
    double v_ = 0.0, b_ = 0.0;
    double P00_ = 0.25, P01_ = 0.0, P11_ = 0.04;
    std::int64_t tPrev_ = 0, tImuPrev_ = 0, tLastNonZero_ = 0, gpsStampUsed_ = 0;
    bool started_ = false;
    EgoState st_;
};

}  // namespace rc::fusion
