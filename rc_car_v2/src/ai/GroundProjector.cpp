#include "GroundProjector.h"

#include <cmath>
#include <limits>
#include <opencv2/imgproc.hpp>

namespace rc::ai {

bool GroundProjector::calibrate(const std::vector<cv::Point2f>& pixels, const std::vector<cv::Point2f>& meters, cv::Size base) {
    if (pixels.size() != 4 || meters.size() != 4 || base.area() <= 0) return false;
    H_ = cv::getPerspectiveTransform(pixels, meters);
    base_ = base;
    if (H_.empty()) return false;
    // V3 cache: plain doubles for the allocation-free paths, plus which side of the horizon is "ground".
    cv::Mat Hd;
    H_.convertTo(Hd, CV_64F);
    const cv::Mat Hi = Hd.inv();
    for (int i = 0; i < 9; ++i) {
        h_[i] = Hd.at<double>(i / 3, i % 3);
        hi_[i] = Hi.at<double>(i / 3, i % 3);
    }
    double ws = 0.0, wis = 0.0;
    for (int k = 0; k < 4; ++k) {
        ws += h_[6] * pixels[k].x + h_[7] * pixels[k].y + h_[8];
        wis += hi_[6] * meters[k].x + hi_[7] * meters[k].y + hi_[8];
    }
    wSign_ = ws >= 0.0 ? 1.0 : -1.0;
    wiSign_ = wis >= 0.0 ? 1.0 : -1.0;
    return true;
}

cv::Point2f GroundProjector::toMeters(const cv::Point2f& pixel, cv::Size frameSize) const {
    if (H_.empty() || frameSize.area() <= 0) return {0.f, 0.f};
    const cv::Point2f p(pixel.x * base_.width / frameSize.width, pixel.y * base_.height / frameSize.height);
    std::vector<cv::Point2f> in{p}, out;
    cv::perspectiveTransform(in, out, H_);
    return out[0];
}

bool GroundProjector::toMetersFast(float u, float v, cv::Size frameSize, float& x, float& y) const {
    if (H_.empty() || frameSize.area() <= 0) return false;
    // Same scaling and evaluation order as toMeters() / cv::perspectiveTransform.
    const float pu = u * base_.width / frameSize.width;
    const float pv = v * base_.height / frameSize.height;
    double w = pu * h_[6] + pv * h_[7] + h_[8];
    if (!(w * wSign_ > 1e-9)) return false;   // on or above the horizon: the ray never meets the ground
    w = 1.0 / w;
    x = static_cast<float>((pu * h_[0] + pv * h_[1] + h_[2]) * w);
    y = static_cast<float>((pu * h_[3] + pv * h_[4] + h_[5]) * w);
    return true;
}

bool GroundProjector::toPixel(float x, float y, cv::Size frameSize, float& u, float& v) const {
    if (H_.empty() || frameSize.area() <= 0) return false;
    const double w = hi_[6] * x + hi_[7] * y + hi_[8];
    if (!(w * wiSign_ > 1e-12)) return false;   // behind the camera
    const double ub = (hi_[0] * x + hi_[1] * y + hi_[2]) / w;
    const double vb = (hi_[3] * x + hi_[4] * y + hi_[5]) / w;
    u = static_cast<float>(ub * frameSize.width / base_.width);
    v = static_cast<float>(vb * frameSize.height / base_.height);
    return true;
}

bool GroundProjector::jacobianToPixel(float x, float y, cv::Size frameSize, double J[4]) const {
    if (H_.empty() || frameSize.area() <= 0) return false;
    const double U = hi_[0] * x + hi_[1] * y + hi_[2];
    const double V = hi_[3] * x + hi_[4] * y + hi_[5];
    const double W = hi_[6] * x + hi_[7] * y + hi_[8];
    if (!(W * wiSign_ > 1e-12)) return false;
    const double sx = static_cast<double>(frameSize.width) / base_.width;
    const double sy = static_cast<double>(frameSize.height) / base_.height;
    const double W2 = W * W;
    J[0] = sx * (hi_[0] * W - U * hi_[6]) / W2;   // du/dx
    J[1] = sx * (hi_[1] * W - U * hi_[7]) / W2;   // du/dy
    J[2] = sy * (hi_[3] * W - V * hi_[6]) / W2;   // dv/dx
    J[3] = sy * (hi_[4] * W - V * hi_[7]) / W2;   // dv/dy
    return true;
}

float GroundProjector::horizonRow(cv::Size frameSize) const {
    if (H_.empty() || frameSize.area() <= 0 || std::abs(h_[7]) < 1e-12) return std::numeric_limits<float>::quiet_NaN();
    const double uc = base_.width * 0.5;
    const double vb = -(h_[6] * uc + h_[8]) / h_[7];   // w(u, v) = 0 on the horizon line
    return static_cast<float>(vb * frameSize.height / base_.height);
}

}  // namespace rc::ai
