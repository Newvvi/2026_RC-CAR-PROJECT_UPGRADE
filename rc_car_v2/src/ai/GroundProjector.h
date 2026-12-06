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

private:
    cv::Mat H_;
    cv::Size base_;
};

}  // namespace rc::ai
