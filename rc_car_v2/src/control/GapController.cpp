#include "GapController.h"

#include <algorithm>
#include <cmath>

namespace rc::control {

void GapController::reset() {
    out_ = rate_ = integ_ = 0.0;
    moving_ = false;
}

double GapController::step(double range, double rangeRate, double dt, bool valid, double steerFraction) {
    if (!std::isfinite(dt) || dt < 0.0) dt = 0.0;
    dt = std::min(dt, 0.5);
    if (!valid || !std::isfinite(range) || !std::isfinite(rangeRate) || range <= cfg_.stopDist) {
        reset();
        return 0.0;
    }
    const double sf = std::isfinite(steerFraction) ? std::clamp(steerFraction, 0.0, 1.0) : 1.0;
    const double cap = std::max(0.0, cfg_.capPct * (1.0 - cfg_.steerSlowdown * sf));
    const double e = range - cfg_.followDist;
    double u = cfg_.kp * e + cfg_.kd * rangeRate + cfg_.ki * integ_;
    // conditional integration (anti-windup): only while unsaturated or when the error unwinds the saturation
    if (cfg_.ki > 0.0) {
        const bool satHigh = u >= cap && e > 0.0;
        const bool satLow = u <= 0.0 && e < 0.0;
        if (!satHigh && !satLow) integ_ = std::clamp(integ_ + e * dt, -cfg_.iMax / cfg_.ki, cfg_.iMax / cfg_.ki);
        u = cfg_.kp * e + cfg_.kd * rangeRate + cfg_.ki * integ_;
    }
    const double raw = std::clamp(u, 0.0, cap);
    const double threshold = moving_ ? 0.0 : cfg_.startPct;
    double duty = 0.0;
    if (raw > threshold && cap > 0.0) {
        const double lo = std::min(cfg_.minPct, cap);
        duty = lo + raw * (cap - lo) / cap;
    }
    if (duty > out_) {   // limit increases (rate and jerk); the deadband jump itself is allowed
        const double base = std::max(out_, std::min(cfg_.minPct, cap));
        rate_ = std::min(rate_ + cfg_.jerkPctPerS2 * dt, cfg_.accelPctPerS);
        duty = std::min(duty, base + rate_ * dt);
    } else {
        rate_ = 0.0;
    }
    out_ = std::clamp(duty, 0.0, cap);
    moving_ = out_ > 0.0;
    return out_;
}

}  // namespace rc::control
