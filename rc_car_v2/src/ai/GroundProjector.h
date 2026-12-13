#pragma once
// Camera pixel -> ground metres (x forward, y right) via a 4-point homography.
// Calibration pixels are given for a base resolution (448x336) and scaled to the actual frame size.
#include <opencv2/core.hpp>
#include <vector>

namespace rc::ai {

class GroundProjector {
public:
    GroundProjector() = default;
    bool calibrate(const std::vector<cv::Point2f>& pixels, const std::vector<cv::Point2f>& meters, cv::Size base);
    bool ready() const { return !H_.empty(); }
    cv::Point2f toMeters(const cv::Point2f& pixel, cv::Size frameSize) const;

    // ---- V3 additions (ARCHITECTURE_V3 §6.2): same H, no allocation, plus validity and derivatives.
    // Same values as toMeters() for points below the horizon; false for points on/above it (no ground hit).
    bool toMetersFast(float u, float v, cv::Size frameSize, float& x, float& y) const;
    // Ground metres -> frame pixels (inverse homography). false if the point is behind the camera.
    bool toPixel(float x, float y, cv::Size frameSize, float& u, float& v) const;
    // d(u,v)/d(x,y) at ground point (x,y) in frame px per metre, row-major [du/dx du/dy dv/dx dv/dy].
    bool jacobianToPixel(float x, float y, cv::Size frameSize, double J[4]) const;
    // Image row of the horizon at the centre column (frame px); NaN if the calibration has no horizon.
    float horizonRow(cv::Size frameSize) const;
    cv::Size base() const { return base_; }

private:
    cv::Mat H_;
    cv::Size base_;
    double h_[9] = {};     // H, pixel (base) -> metre, row-major
    double hi_[9] = {};    // H^-1, metre -> pixel (base)
    double wSign_ = 1.0;   // sign of H's w for points on the ground in front of the camera
    double wiSign_ = 1.0;  // sign of H^-1's w for the same points
};

}  // namespace rc::ai
