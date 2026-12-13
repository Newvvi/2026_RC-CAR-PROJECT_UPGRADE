#pragma once
// Constant-velocity Kalman filter on z = [u, v, w, h]: u = box centre x, v = box bottom (foot row), w, h.
// State [u, v, w, h, du, dv, dw, dh] (rates in px/s, variable dt). Noise scales with the box height
// (ARCHITECTURE_V3 §6.2); the foot-row noise comes from the model card: sigma_v = 1.48 * foot_err * h.
// Fixed-size cv::Matx only: no allocation.
#include <opencv2/core/matx.hpp>

#include <cmath>

namespace rc::perception {

using Vec4 = cv::Vec<double, 4>;
using Vec8 = cv::Vec<double, 8>;
using Mat22 = cv::Matx<double, 2, 2>;
using Mat44 = cv::Matx<double, 4, 4>;
using Mat88 = cv::Matx<double, 8, 8>;
using Mat84 = cv::Matx<double, 8, 4>;

// Inverse of a small symmetric positive-definite matrix through its Cholesky factor. false if not SPD.
template <int N>
bool choleskyInverse(const cv::Matx<double, N, N>& A, cv::Matx<double, N, N>& inv) {
    cv::Matx<double, N, N> L = cv::Matx<double, N, N>::zeros();
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A(i, j);
            for (int k = 0; k < j; ++k) s -= L(i, k) * L(j, k);
            if (i == j) {
                if (!(s > 1e-12)) return false;
                L(i, i) = std::sqrt(s);
            } else {
                L(i, j) = s / L(j, j);
            }
        }
    }
    cv::Matx<double, N, N> Li = cv::Matx<double, N, N>::zeros();   // L^-1 (lower triangular)
    for (int i = 0; i < N; ++i) {
        Li(i, i) = 1.0 / L(i, i);
        for (int j = 0; j < i; ++j) {
            double s = 0.0;
            for (int k = j; k < i; ++k) s += L(i, k) * Li(k, j);
            Li(i, j) = -s / L(i, i);
        }
    }
    inv = Li.t() * Li;
    return true;
}

struct KalmanNoise {
    double stdPos = 1.0 / 20.0;    // x h: u, w, h measurement noise (and the initial position uncertainty)
    // x h, per frame at refHz: position process noise. DeepSORT uses stdPos (1/20); half of it meets the 30 Hz
    // interpolation target (RMSE <= 1.5 px at sigma 2 px, test_tracker) at ~3 px more lag in a hard reversal.
    double stdPosProcess = 1.0 / 40.0;
    double stdVel = 1.0 / 160.0;   // x h, per frame at refHz
    double refHz = 15.0;
    double footErr = 0.03;         // model's median relative foot error
    double minPx = 1.0;            // noise floor (px)
};

class KalmanBox {
public:
    void init(const Vec4& z, const KalmanNoise& n);
    void predict(double dt, const KalmanNoise& n);
    // footValid = false: the box bottom is cut (frame or ROI edge): v and h carry no information.
    void update(const Vec4& z, const KalmanNoise& n, bool footValid);
    void shiftU(double du) { x_[0] += du; }
    const Vec8& state() const { return x_; }
    const Mat88& cov() const { return P_; }
    Vec4 measurement() const { return {x_[0], x_[1], x_[2], x_[3]}; }
    // Squared Mahalanobis distance (2 DOF) between the foot point (u, v) of z and the predicted foot.
    double footMahalanobis(const Vec4& z, const KalmanNoise& n) const;
    void box(float& x1, float& y1, float& x2, float& y2) const;
    static Vec4 fromBox(float x1, float y1, float x2, float y2) {
        return {0.5 * (x1 + x2), static_cast<double>(y2), static_cast<double>(x2 - x1), static_cast<double>(y2 - y1)};
    }

private:
    Mat44 measurementNoise(const KalmanNoise& n, bool footValid) const;
    Vec8 x_;
    Mat88 P_;
};

}  // namespace rc::perception
