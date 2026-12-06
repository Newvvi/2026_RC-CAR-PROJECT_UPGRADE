#include "GroundProjector.h"

#include <opencv2/imgproc.hpp>

namespace rc::ai {

bool GroundProjector::calibrate(const std::vector<cv::Point2f>& pixels, const std::vector<cv::Point2f>& meters, cv::Size base) {
    if (pixels.size() != 4 || meters.size() != 4 || base.area() <= 0) return false;
    H_ = cv::getPerspectiveTransform(pixels, meters);
    base_ = base;
    return !H_.empty();
}

cv::Point2f GroundProjector::toMeters(const cv::Point2f& pixel, cv::Size frameSize) const {
    if (H_.empty() || frameSize.area() <= 0) return {0.f, 0.f};
    const cv::Point2f p(pixel.x * base_.width / frameSize.width, pixel.y * base_.height / frameSize.height);
    std::vector<cv::Point2f> in{p}, out;
    cv::perspectiveTransform(in, out, H_);
    return out[0];
}

}  // namespace rc::ai
