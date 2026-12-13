#include "GroundEkf.h"

#include "KalmanBox.h"   // choleskyInverse

#include <algorithm>
#include <cmath>
#include <numbers>

namespace rc::perception {

void GroundEkf::predict(double dt, double ds, double dPsiCw, double sigmaDs, const GroundEkfConfig& c) {
    if (!init_ || !(dt >= 0.0) || !std::isfinite(ds) || !std::isfinite(dPsiCw)) return;
    dt = std::min(dt, 1.0);
    // 1) target moves with its world velocity, 2) ego drives ds forward, 3) ego turns clockwise by dPsiCw.
    const double x = s_[0] + s_[2] * dt - ds;
    const double y = s_[1] + s_[3] * dt;
    const double cs = std::cos(dPsiCw), sn = std::sin(dPsiCw);
    const double vx = s_[2], vy = s_[3];
    s_ = cv::Vec4d(cs * x + sn * y, -sn * x + cs * y, cs * vx + sn * vy, -sn * vx + cs * vy);

    cv::Matx44d A = cv::Matx44d::eye();
    A(0, 2) = dt;
    A(1, 3) = dt;
    cv::Matx44d Rb = cv::Matx44d::zeros();
    Rb(0, 0) = cs;
    Rb(0, 1) = sn;
    Rb(1, 0) = -sn;
    Rb(1, 1) = cs;
    Rb(2, 2) = cs;
    Rb(2, 3) = sn;
    Rb(3, 2) = -sn;
    Rb(3, 3) = cs;
    const cv::Matx44d F = Rb * A;
    const double q = c.sigmaAccel * c.sigmaAccel;
    const double dt2 = dt * dt, dt3 = dt2 * dt, dt4 = dt3 * dt;
    cv::Matx44d Q = cv::Matx44d::zeros();   // white acceleration (isotropic, so rotation-invariant)
    Q(0, 0) = Q(1, 1) = q * dt4 / 4.0;
    Q(0, 2) = Q(2, 0) = Q(1, 3) = Q(3, 1) = q * dt3 / 2.0;
    Q(2, 2) = Q(3, 3) = q * dt2;
    Q(0, 0) += sigmaDs * sigmaDs;           // ego distance uncertainty (along x)
    P_ = F * P_ * F.t() + Q;
}

bool GroundEkf::initFrom(float u, float v, float sigmaU, float sigmaV, const ai::GroundProjector& proj, cv::Size frame,
                         const GroundEkfConfig& c) {
    float x = 0.f, y = 0.f;
    double J[4];
    if (!proj.toMetersFast(u, v, frame, x, y)) return false;
    if (!(x > 0.f) || std::hypot(x, y) > c.maxRange) return false;
    if (!proj.jacobianToPixel(x, y, frame, J)) return false;
    const double det = J[0] * J[3] - J[1] * J[2];
    if (std::abs(det) < 1e-12) return false;
    const cv::Matx22d Ji(J[3] / det, -J[1] / det, -J[2] / det, J[0] / det);
    const cv::Matx22d R(static_cast<double>(sigmaU) * sigmaU, 0.0, 0.0, static_cast<double>(sigmaV) * sigmaV);
    const cv::Matx22d Pp = Ji * R * Ji.t();   // pixel noise mapped onto the ground
    s_ = cv::Vec4d(x, y, 0.0, 0.0);
    P_ = cv::Matx44d::zeros();
    P_(0, 0) = Pp(0, 0);
    P_(0, 1) = Pp(0, 1);
    P_(1, 0) = Pp(1, 0);
    P_(1, 1) = Pp(1, 1);
    P_(2, 2) = P_(3, 3) = c.initSigmaV * c.initSigmaV;
    init_ = true;
    rejects_ = 0;
    return true;
}

GroundEkf::Result GroundEkf::update(float u, float v, float sigmaU, float sigmaV, const ai::GroundProjector& proj,
                                    cv::Size frame, const GroundEkfConfig& c) {
    if (!proj.ready() || !std::isfinite(u) || !std::isfinite(v)) return Result::Invalid;
    if (!init_) return initFrom(u, v, sigmaU, sigmaV, proj, frame, c) ? Result::Init : Result::Invalid;
    float pu = 0.f, pv = 0.f;
    double J[4];
    if (!proj.toPixel(static_cast<float>(s_[0]), static_cast<float>(s_[1]), frame, pu, pv) ||
        !proj.jacobianToPixel(static_cast<float>(s_[0]), static_cast<float>(s_[1]), frame, J)) {
        // the estimate drifted behind the camera: restart from this measurement
        init_ = false;
        return initFrom(u, v, sigmaU, sigmaV, proj, frame, c) ? Result::Reinit : Result::Invalid;
    }
    const cv::Vec2d nu(static_cast<double>(u) - pu, static_cast<double>(v) - pv);
    const cv::Matx<double, 2, 4> H(J[0], J[1], 0.0, 0.0, J[2], J[3], 0.0, 0.0);
    const cv::Matx22d R(static_cast<double>(sigmaU) * sigmaU, 0.0, 0.0, static_cast<double>(sigmaV) * sigmaV);
    const cv::Matx22d S = H * P_ * H.t() + R;
    cv::Matx22d Si;
    if (!choleskyInverse(S, Si)) return Result::Invalid;
    const double d2 = nu.dot(Si * nu);
    if (d2 > c.gateChi2) {
        if (++rejects_ >= c.maxRejects) {
            init_ = false;
            return initFrom(u, v, sigmaU, sigmaV, proj, frame, c) ? Result::Reinit : Result::Gated;
        }
        return Result::Gated;
    }
    rejects_ = 0;
    const cv::Matx<double, 4, 2> K = P_ * H.t() * Si;
    s_ += K * nu;
    const cv::Matx44d IKH = cv::Matx44d::eye() - K * H;
    P_ = IKH * P_ * IKH.t() + K * R * K.t();
    return Result::Updated;
}

double GroundEkf::range() const { return std::hypot(s_[0], s_[1]); }

double GroundEkf::rangeRate(double egoV) const {
    const double r = range();
    if (r < 1e-6) return 0.0;
    return (s_[0] * (s_[2] - egoV) + s_[1] * s_[3]) / r;
}

double GroundEkf::bearingDeg() const { return std::atan2(s_[1], s_[0]) * 180.0 / std::numbers::pi; }

double GroundEkf::sigmaRange() const {
    const double r = range();
    if (r < 1e-6) return std::sqrt(std::max(0.0, P_(0, 0) + P_(1, 1)));
    const double ux = s_[0] / r, uy = s_[1] / r;
    return std::sqrt(std::max(0.0, ux * ux * P_(0, 0) + 2.0 * ux * uy * P_(0, 1) + uy * uy * P_(1, 1)));
}

double GroundEkf::ttc(double egoV) const {
    const double rr = rangeRate(egoV);
    if (rr >= -1e-3) return -1.0;
    return range() / -rr;
}

}  // namespace rc::perception
