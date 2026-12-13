#include "KalmanBox.h"

#include <algorithm>

namespace rc::perception {

void KalmanBox::init(const Vec4& z, const KalmanNoise& n) {
    x_ = Vec8(z[0], z[1], std::max(z[2], 1.0), std::max(z[3], 1.0), 0.0, 0.0, 0.0, 0.0);
    const double h = x_[3];
    const double sp = std::max(n.minPx, 2.0 * n.stdPos * h);
    const double sf = std::max(sp, 1.48 * n.footErr * h);
    const double sv = 10.0 * n.stdVel * h * n.refHz;   // px/s: unknown motion at birth
    P_ = Mat88::zeros();
    P_(0, 0) = sp * sp;
    P_(1, 1) = sf * sf;
    P_(2, 2) = sp * sp;
    P_(3, 3) = sp * sp;
    for (int i = 4; i < 8; ++i) P_(i, i) = sv * sv;
}

void KalmanBox::predict(double dt, const KalmanNoise& n) {
    if (!(dt > 0.0)) return;
    dt = std::min(dt, 1.0);
    for (int i = 0; i < 4; ++i) x_[i] += dt * x_[i + 4];
    x_[2] = std::max(x_[2], 1.0);
    x_[3] = std::max(x_[3], 1.0);
    Mat88 F = Mat88::eye();
    for (int i = 0; i < 4; ++i) F(i, i + 4) = dt;
    P_ = F * P_ * F.t();
    const double h = x_[3];
    const double frames = dt * n.refHz;   // noise defined per frame at refHz; variance grows linearly with time
    const double qp = n.stdPosProcess * h, qv = n.stdVel * h * n.refHz;
    for (int i = 0; i < 4; ++i) {
        P_(i, i) += qp * qp * frames;
        P_(i + 4, i + 4) += qv * qv * frames;
    }
}

Mat44 KalmanBox::measurementNoise(const KalmanNoise& n, bool footValid) const {
    const double h = std::max(x_[3], 1.0);
    const double sp = std::max(n.minPx, n.stdPos * h);
    double sf = std::max(n.minPx, 1.48 * n.footErr * h);
    double sh = sp;
    if (!footValid) {   // cut box: bottom and height say nothing about the person
        sf = 1e3 * h;
        sh = 1e3 * h;
    }
    return Mat44::diag(Vec4(sp * sp, sf * sf, sp * sp, sh * sh));
}

void KalmanBox::update(const Vec4& z, const KalmanNoise& n, bool footValid) {
    const Mat44 R = measurementNoise(n, footValid);
    Mat44 S;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) S(i, j) = P_(i, j) + R(i, j);
    Mat44 Si;
    if (!choleskyInverse(S, Si)) return;
    Mat84 PHt;
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 4; ++j) PHt(i, j) = P_(i, j);
    const Mat84 K = PHt * Si;
    Vec4 y = z - measurement();
    if (!footValid) {
        y[1] = 0.0;
        y[3] = 0.0;
    }
    x_ += K * y;
    x_[2] = std::max(x_[2], 1.0);
    x_[3] = std::max(x_[3], 1.0);
    Mat88 IKH = Mat88::eye();   // Joseph form keeps P symmetric positive definite
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 4; ++j) IKH(i, j) -= K(i, j);
    P_ = IKH * P_ * IKH.t() + K * R * K.t();
}

double KalmanBox::footMahalanobis(const Vec4& z, const KalmanNoise& n) const {
    const Mat44 R = measurementNoise(n, true);
    const Mat22 S(P_(0, 0) + R(0, 0), P_(0, 1), P_(1, 0), P_(1, 1) + R(1, 1));
    Mat22 Si;
    if (!choleskyInverse(S, Si)) return 1e9;
    const cv::Vec2d d(z[0] - x_[0], z[1] - x_[1]);
    return d.dot(Si * d);
}

void KalmanBox::box(float& x1, float& y1, float& x2, float& y2) const {
    x1 = static_cast<float>(x_[0] - 0.5 * x_[2]);
    x2 = static_cast<float>(x_[0] + 0.5 * x_[2]);
    y1 = static_cast<float>(x_[1] - x_[3]);
    y2 = static_cast<float>(x_[1]);
}

}  // namespace rc::perception
