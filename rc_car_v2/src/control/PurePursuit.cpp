#include "PurePursuit.h"

#include <algorithm>
#include <cmath>

namespace rc::control {

PurePursuit::PurePursuit(PurePursuitConfig c) : cfg_(c), angle_(c.center) {}

double PurePursuit::curvature(double x, double y) {
    const double d2 = x * x + y * y;
    return d2 > 1e-9 ? 2.0 * y / d2 : 0.0;
}

double PurePursuit::target(double x, double y) const {
    if (!std::isfinite(x) || !std::isfinite(y) || std::hypot(x, y) < cfg_.minDist) return angle_;
    const double delta = std::atan(curvature(x, y) * cfg_.wheelbase);
    const double a = cfg_.center + cfg_.gainDegPerRad * delta;
    return std::clamp(a, cfg_.minDeg, cfg_.maxDeg);
}

double PurePursuit::step(double x, double y, double dt, bool valid) {
    const double goal = valid ? target(x, y) : cfg_.center;
    const double maxStep = cfg_.slewDegPerS * std::clamp(std::isfinite(dt) ? dt : 0.0, 0.0, 0.5);
    angle_ += std::clamp(goal - angle_, -maxStep, maxStep);
    angle_ = std::clamp(angle_, cfg_.minDeg, cfg_.maxDeg);
    return angle_;
}

void PurePursuit::reset(double currentAngle) {
    angle_ = std::isfinite(currentAngle) ? std::clamp(currentAngle, cfg_.minDeg, cfg_.maxDeg) : cfg_.center;
}

double PurePursuit::steerFraction() const {
    const double half = std::max(cfg_.maxDeg - cfg_.center, cfg_.center - cfg_.minDeg);
    return half > 0.0 ? std::min(1.0, std::abs(angle_ - cfg_.center) / half) : 0.0;
}

}  // namespace rc::control
