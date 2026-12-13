#pragma once
// Per-track ground filter (ARCHITECTURE_V3 §6.2). State [x, y, vx, vy]: position in the ego frame (x forward,
// y right) and the target's world velocity expressed in ego axes. Measurement: the raw foot pixel (u, v) of the
// associated detection through h(x) = pi(H^-1 [x y 1]) with the analytic Jacobian of GroundProjector.
// Prediction removes the ego motion (forward distance, clockwise yaw) and moves the target at constant velocity.
#include "ai/GroundProjector.h"

#include <opencv2/core/matx.hpp>

namespace rc::perception {

struct GroundEkfConfig {
    double sigmaAccel = 1.5;     // m/s^2, walking people
    double gateChi2 = 13.8;      // 2 DOF, 99.9 %
    int maxRejects = 3;          // consecutive gated measurements -> re-initialise from the measurement
    double initSigmaV = 1.5;     // m/s
    double maxRange = 30.0;      // farther ground solutions are not trusted (near-horizon blow-up)
};

class GroundEkf {
public:
    enum class Result { Init, Updated, Gated, Reinit, Invalid };

    bool initialized() const { return init_; }
    void reset() { init_ = false; rejects_ = 0; }
    // Advances by dt seconds; the ego drove ds metres forward (sigmaDs) and turned dPsiCw radians clockwise.
    void predict(double dt, double ds, double dPsiCw, double sigmaDs, const GroundEkfConfig& c);
    // Foot pixel with pixel standard deviations. frame = size of the image the pixel belongs to.
    Result update(float u, float v, float sigmaU, float sigmaV, const ai::GroundProjector& proj, cv::Size frame,
                  const GroundEkfConfig& c);

    double x() const { return s_[0]; }
    double y() const { return s_[1]; }
    double vx() const { return s_[2]; }
    double vy() const { return s_[3]; }
    double range() const;
    double rangeRate(double egoV) const;   // d|p|/dt with the relative velocity (target - ego)
    double bearingDeg() const;             // + = right
    double sigmaRange() const;
    double ttc(double egoV) const;         // s; < 0 when not closing
    const cv::Vec4d& state() const { return s_; }
    const cv::Matx44d& cov() const { return P_; }

private:
    bool initFrom(float u, float v, float sigmaU, float sigmaV, const ai::GroundProjector& proj, cv::Size frame,
                  const GroundEkfConfig& c);
    cv::Vec4d s_;
    cv::Matx44d P_;
    bool init_ = false;
    int rejects_ = 0;
};

}  // namespace rc::perception
