#include "EgoEstimator.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace rc::fusion {

EgoEstimator::EgoEstimator(EgoConfig c) : cfg_(c) {}

void EgoEstimator::reset() {
    v_ = b_ = 0.0;
    P00_ = 0.25;
    P01_ = 0.0;
    P11_ = 0.04;
    started_ = false;
    gpsStampUsed_ = 0;
    st_ = EgoState{};
}

double EgoEstimator::commandSpeed(double duty) const {
    if (!(cfg_.mpsPerPct > 0.0) || !std::isfinite(duty)) return 0.0;
    const double mag = std::max(0.0, std::abs(duty) - cfg_.deadbandPct) * cfg_.mpsPerPct;
    return duty < 0.0 ? -mag : mag;
}

void EgoEstimator::propagate(double a, double dt) {
    if (!(dt > 0.0) || !std::isfinite(a)) return;
    v_ += (a - b_) * dt;   // F = [[1, -dt], [0, 1]]
    const double p00 = P00_ - 2.0 * dt * P01_ + dt * dt * P11_ + cfg_.sigmaAccel * cfg_.sigmaAccel * dt;
    const double p01 = P01_ - dt * P11_;
    const double p11 = P11_ + cfg_.sigmaBias * cfg_.sigmaBias * dt;
    P00_ = p00;
    P01_ = p01;
    P11_ = p11;
}

void EgoEstimator::measure(double z, double sigma) {
    if (!std::isfinite(z)) return;
    const double S = P00_ + sigma * sigma;
    if (!(S > 0.0)) return;
    const double k0 = P00_ / S, k1 = P01_ / S;
    const double y = z - v_;
    v_ += k0 * y;
    b_ += k1 * y;
    const double p00 = (1.0 - k0) * P00_;
    const double p01 = (1.0 - k0) * P01_;
    const double p11 = P11_ - k1 * P01_;
    P00_ = std::max(p00, 1e-8);
    P01_ = p01;
    P11_ = std::max(p11, 1e-8);
}

EgoState EgoEstimator::step(const EgoInputs& in) {
    const std::int64_t t = in.tNs;
    if (!started_) {
        tPrev_ = tImuPrev_ = tLastNonZero_ = t;
        started_ = true;
    }
    const double dt = std::clamp(static_cast<double>(t - tPrev_) * 1e-9, 0.0, 1.0);
    tPrev_ = t;
    std::uint8_t sources = 0;

    // 1) propagation: every IMU sample since the last one used, or a growing random walk without IMU
    const ImuHistory* h = in.imu;
    const ImuMotionSample* newest = (h && h->size() > 0) ? h->newest() : nullptr;
    const std::int64_t staleNs = static_cast<std::int64_t>(cfg_.imuStaleMs) * 1'000'000;
    const bool imuUsable = in.imuOk && newest && t - newest->tNs <= staleNs;
    double gyroMaxDps = 0.0, accSum = 0.0, accSq = 0.0;
    int accN = 0;
    const std::int64_t holdNs = static_cast<std::int64_t>(cfg_.zuptHoldMs) * 1'000'000;
    if (imuUsable) {
        for (std::uint32_t i = 0; i < h->size(); ++i) {
            const ImuMotionSample& s = h->at(i);
            if (s.tNs > tImuPrev_ && s.tNs <= t) {
                propagate(s.accelFwd, std::clamp(static_cast<double>(s.tNs - tImuPrev_) * 1e-9, 0.0, 0.1));
                tImuPrev_ = s.tNs;
                sources |= kEgoImu;
            }
            if (s.tNs > t - holdNs && s.tNs <= t && std::isfinite(s.accelFwd) && std::isfinite(s.yawRateCw)) {
                gyroMaxDps = std::max(gyroMaxDps, std::abs(static_cast<double>(s.yawRateCw)) * 180.0 / std::numbers::pi);
                accSum += s.accelFwd;
                accSq += static_cast<double>(s.accelFwd) * s.accelFwd;
                ++accN;
            }
        }
    } else {
        P00_ += cfg_.sigmaNoImu * cfg_.sigmaNoImu * dt;
        tImuPrev_ = t;
    }

    // 2) command model
    const double duty = std::isfinite(in.dutyPct) ? in.dutyPct : 0.0;
    if (cfg_.mpsPerPct > 0.0) {
        measure(commandSpeed(duty), cfg_.sigmaCmd);
        sources |= kEgoCmd;
    }

    // 3) zero-velocity update: no command for zuptHoldMs (and, with IMU, no rotation and little vibration)
    if (std::abs(duty) > 1e-6) tLastNonZero_ = t;
    bool stationary = false;
    if (t - tLastNonZero_ >= holdNs) {
        if (imuUsable) {
            const double mean = accN > 0 ? accSum / accN : 0.0;
            const double var = accN > 1 ? std::max(0.0, accSq / accN - mean * mean) : 0.0;
            if (accN >= 3 && gyroMaxDps < cfg_.zuptGyroDps && std::sqrt(var) < cfg_.zuptAccelStd) {
                measure(0.0, cfg_.sigmaZupt);
                stationary = true;
            }
        } else {
            measure(0.0, cfg_.sigmaZuptNoImu);
            stationary = true;
        }
        if (stationary) sources |= kEgoZupt;
    }

    // 4) GPS speed (each fix once; GPS speed is unsigned, the command gives the direction)
    if (in.gpsFix && in.gpsHasSpeed && in.gpsStampNs != gpsStampUsed_ && std::isfinite(in.gpsSpeedMps) &&
        in.gpsSpeedMps > cfg_.gpsMinSpeed) {
        measure(duty < 0.0 ? -in.gpsSpeedMps : in.gpsSpeedMps, cfg_.sigmaGps);
        gpsStampUsed_ = in.gpsStampNs;
        sources |= kEgoGps;
    }

    if (!std::isfinite(v_) || !std::isfinite(b_) || !std::isfinite(P00_)) reset();
    v_ = std::clamp(v_, -cfg_.maxSpeed, cfg_.maxSpeed);
    P00_ = std::min(P00_, 25.0);   // sigma_v <= 5 m/s

    st_.tNs = t;
    st_.v = static_cast<float>(v_);
    st_.sigmaV = static_cast<float>(std::sqrt(P00_));
    st_.accelBias = static_cast<float>(b_);
    st_.yawRateDps = imuUsable ? static_cast<float>(newest->yawRateCw * 180.0 / std::numbers::pi) : 0.f;
    st_.sources = sources;
    st_.imuOk = imuUsable;
    st_.stationary = stationary;
    return st_;
}

}  // namespace rc::fusion
