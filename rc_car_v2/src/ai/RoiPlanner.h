#pragma once
// ROI zoom (ARCHITECTURE_V3 §6.5, off by default). When the controller has a locked target, some inferences
// run on a crop around it at up to native resolution (small/far people get more pixels); a full frame still
// runs at least every maxFullGapMs so new people and the AEB corridor are never blind.
#include "rt/Seqlock.h"

#include <atomic>
#include <cstdint>
#include <opencv2/core.hpp>
#include <vector>

namespace rc::ai {

struct RoiConfig {
    bool enabled = false;
    std::vector<int> pattern{1, 1, 0};   // 1 = ROI pass, 0 = full frame; repeats
    int maxFullGapMs = 150;
    int focusTimeoutMs = 300;            // a focus hint older than this is ignored
    float margin = 0.35f;                // box grows by this fraction on every side
    float maxCoverage = 0.8f;            // ROI larger than this share of the frame -> just run the full frame
};

class RoiPlanner {
public:
    explicit RoiPlanner(RoiConfig cfg = {});
    void setEnabled(bool on);
    bool enabled() const;
    // Any thread (rc-pfc): the locked target's box in frame pixels at time tNs.
    void setFocus(const cv::Rect2f& box, std::int64_t tNs);
    void clearFocus();
    // AI thread: region for the next inference, cv::Rect() = full frame.
    cv::Rect next(cv::Size frame, cv::Size modelInput, std::int64_t nowNs);
    // Pure geometry, exposed for tests: crop around `box` with the model's aspect ratio, never smaller than the
    // model input (no upscaling), clamped into the frame. Empty if it would not be meaningfully smaller.
    cv::Rect cropFor(const cv::Rect2f& box, cv::Size frame, cv::Size modelInput) const;

private:
    struct Focus {
        float x = 0, y = 0, w = 0, h = 0;
        std::int64_t tNs = 0;
        std::uint32_t valid = 0;
    };
    RoiConfig cfg_;
    std::atomic<bool> enabled_{false};
    rt::Seqlock<Focus> focus_;
    std::size_t step_ = 0;            // AI thread only
    std::int64_t lastFullNs_ = 0;     // AI thread only
};

}  // namespace rc::ai
