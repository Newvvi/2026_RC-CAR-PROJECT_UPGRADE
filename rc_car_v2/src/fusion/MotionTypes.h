#pragma once
// IMU motion history shared by the IMU thread (writer) and rc-pfc / rc-ai (readers) through a Seqlock.
// Trivially copyable on purpose (~1.6 KB).
#include <array>
#include <cstdint>

namespace rc::fusion {

struct ImuMotionSample {
    std::int64_t tNs = 0;      // CLOCK_MONOTONIC
    float yawRateCw = 0.f;     // rad/s, + = clockwise seen from above (right turn)
    float accelFwd = 0.f;      // m/s^2, linear acceleration (gravity removed) along the car's forward axis
    float accelLat = 0.f;      // m/s^2, + = right
    float headingDeg = 0.f;    // true heading, clockwise from north
    std::uint8_t calSys = 0, calGyro = 0, calAccel = 0, calMag = 0;
};

struct ImuHistory {
    static constexpr std::uint32_t kN = 64;   // 1.28 s at 50 Hz
    std::array<ImuMotionSample, kN> s{};
    std::uint32_t count = 0;                  // samples ever written; newest = s[(count - 1) % kN]

    void push(const ImuMotionSample& m) {
        s[count % kN] = m;
        ++count;
    }
    std::uint32_t size() const { return count < kN ? count : kN; }
    // i = 0 oldest ... size()-1 newest
    const ImuMotionSample& at(std::uint32_t i) const { return s[(count - size() + i) % kN]; }
    const ImuMotionSample* newest() const { return count ? &s[(count - 1) % kN] : nullptr; }
};

// Integrates the yaw rate over [t0Ns, t1Ns] (trapezoid between samples, rate held constant beyond the ends).
// false when the history is empty or does not overlap the interval at all.
inline bool integrateYaw(const ImuHistory& h, std::int64_t t0Ns, std::int64_t t1Ns, float& dPsiCw) {
    dPsiCw = 0.f;
    const std::uint32_t n = h.size();
    if (n == 0 || t1Ns <= t0Ns) return n != 0;
    if (h.at(n - 1).tNs < t0Ns - 200'000'000 || h.at(0).tNs > t1Ns) return false;   // > 200 ms stale or future
    double acc = 0.0;
    auto rateAt = [&](std::int64_t t) -> double {   // piecewise-linear rate, clamped at the ends
        if (t <= h.at(0).tNs) return h.at(0).yawRateCw;
        for (std::uint32_t i = 1; i < n; ++i) {
            const auto& a = h.at(i - 1);
            const auto& b = h.at(i);
            if (t <= b.tNs) {
                const double span = static_cast<double>(b.tNs - a.tNs);
                const double w = span > 0 ? static_cast<double>(t - a.tNs) / span : 1.0;
                return a.yawRateCw + w * (b.yawRateCw - a.yawRateCw);
            }
        }
        return h.at(n - 1).yawRateCw;
    };
    // Integrate over the sample breakpoints inside [t0, t1].
    std::int64_t prevT = t0Ns;
    double prevR = rateAt(t0Ns);
    for (std::uint32_t i = 0; i < n; ++i) {
        const std::int64_t t = h.at(i).tNs;
        if (t <= t0Ns) continue;
        if (t >= t1Ns) break;
        const double r = h.at(i).yawRateCw;
        acc += 0.5 * (prevR + r) * static_cast<double>(t - prevT) * 1e-9;
        prevT = t;
        prevR = r;
    }
    const double r1 = rateAt(t1Ns);
    acc += 0.5 * (prevR + r1) * static_cast<double>(t1Ns - prevT) * 1e-9;
    dPsiCw = static_cast<float>(acc);
    return true;
}

}  // namespace rc::fusion
