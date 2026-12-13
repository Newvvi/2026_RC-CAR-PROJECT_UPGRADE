#include "RoiPlanner.h"

#include <algorithm>
#include <cmath>

namespace rc::ai {

RoiPlanner::RoiPlanner(RoiConfig cfg) : cfg_(std::move(cfg)) {
    if (cfg_.pattern.empty()) cfg_.pattern = {0};
    enabled_.store(cfg_.enabled);
}

void RoiPlanner::setEnabled(bool on) { enabled_.store(on, std::memory_order_relaxed); }
bool RoiPlanner::enabled() const { return enabled_.load(std::memory_order_relaxed); }

void RoiPlanner::setFocus(const cv::Rect2f& b, std::int64_t tNs) {
    Focus f;
    f.x = b.x;
    f.y = b.y;
    f.w = b.width;
    f.h = b.height;
    f.tNs = tNs;
    f.valid = 1;
    focus_.store(f);
}

void RoiPlanner::clearFocus() { focus_.store(Focus{}); }

cv::Rect RoiPlanner::cropFor(const cv::Rect2f& box, cv::Size frame, cv::Size in) const {
    if (frame.area() <= 0 || in.area() <= 0 || box.width <= 0.f || box.height <= 0.f) return {};
    const float aspect = static_cast<float>(in.width) / static_cast<float>(in.height);
    float w = box.width * (1.f + 2.f * cfg_.margin);
    float h = box.height * (1.f + 2.f * cfg_.margin);
    if (w / h < aspect) w = h * aspect;   // match the model aspect: no letterbox padding wasted
    else h = w / aspect;
    w = std::max(w, static_cast<float>(in.width));   // never upscale
    h = std::max(h, static_cast<float>(in.height));
    if (w >= static_cast<float>(frame.width) || h >= static_cast<float>(frame.height)) return {};
    if (w * h > cfg_.maxCoverage * static_cast<float>(frame.area())) return {};
    const float cx = box.x + box.width * 0.5f, cy = box.y + box.height * 0.5f;
    int iw = static_cast<int>(std::lround(w)), ih = static_cast<int>(std::lround(h));
    iw = std::min(iw, frame.width);
    ih = std::min(ih, frame.height);
    int x = static_cast<int>(std::lround(cx - w * 0.5f));
    int y = static_cast<int>(std::lround(cy - h * 0.5f));
    x = std::clamp(x, 0, frame.width - iw);
    y = std::clamp(y, 0, frame.height - ih);
    return {x, y, iw, ih};
}

cv::Rect RoiPlanner::next(cv::Size frame, cv::Size in, std::int64_t nowNs) {
    const auto fullFrame = [&] {
        lastFullNs_ = nowNs;
        return cv::Rect();
    };
    if (!enabled()) return fullFrame();
    const int slot = cfg_.pattern[step_ % cfg_.pattern.size()];
    ++step_;
    const std::int64_t gapNs = static_cast<std::int64_t>(cfg_.maxFullGapMs) * 1'000'000;
    if (slot == 0 || lastFullNs_ == 0 || nowNs - lastFullNs_ >= gapNs) return fullFrame();
    const Focus f = focus_.load();
    if (!f.valid) return fullFrame();
    if (nowNs - f.tNs > static_cast<std::int64_t>(cfg_.focusTimeoutMs) * 1'000'000) return fullFrame();
    const cv::Rect roi = cropFor(cv::Rect2f(f.x, f.y, f.w, f.h), frame, in);
    if (roi.area() <= 0) return fullFrame();
    return roi;
}

}  // namespace rc::ai
