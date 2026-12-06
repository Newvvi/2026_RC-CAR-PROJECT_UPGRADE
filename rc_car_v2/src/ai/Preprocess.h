#pragma once
// Pure OpenCV pre/post-processing (no inference runtime dependency) so it can be unit-tested anywhere.
#include "ModelSpec.h"

#include <opencv2/core.hpp>
#include <vector>

namespace rc::ai {

struct LetterboxInfo {
    float scale = 1.f;          // dst = src * scale + pad
    float padX = 0.f, padY = 0.f;
    float scaleX = 1.f, scaleY = 1.f;   // used when letterbox == false (stretch)
    cv::Size src, dst;
    bool keepAspect = true;
};

struct Detection {
    cv::Rect2f box;   // original frame pixels
    float score = 0.f;
};

int interpolationFlag(const std::string& name);

// Resizes src (BGR) into a dst-sized canvas. Returns the mapping needed to undo it.
LetterboxInfo letterbox(const cv::Mat& src, cv::Mat& dst, cv::Size dstSize, bool keepAspect, int padValue, int interp);

// Model-input coordinates -> original frame coordinates, clamped to the frame.
cv::Rect2f unletterbox(const cv::Rect2f& r, const LetterboxInfo& info);

// BGR uint8 frame -> float NCHW tensor in `out` (size 3*H*W). Fills info.
void makeInputTensor(const cv::Mat& bgr, const ModelSpec& spec, cv::Size inputSize, std::vector<float>& out,
                     LetterboxInfo& info);

// Greedy class-agnostic NMS, sorted by score. O(n^2) on candidates above threshold.
std::vector<Detection> nms(std::vector<Detection> dets, float iouThreshold, int maxDetections);

float iou(const cv::Rect2f& a, const cv::Rect2f& b);

}  // namespace rc::ai
