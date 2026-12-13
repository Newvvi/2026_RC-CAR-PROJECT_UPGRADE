#pragma once
// Pure OpenCV pre/post-processing (no inference runtime dependency) so it can be unit-tested anywhere.
#include "DetBatch.h"
#include "ModelSpec.h"

#include <cstdint>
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

// ---------------------------------------------------------------- V3 (ARCHITECTURE_V3 §6.1)
// The functions above stay the reference implementation (preprocess.py-equivalent). The V3 path below plans the
// letterbox once per (frame, model, ROI), resizes once with the same OpenCV call and then writes the NCHW float
// tensor in a single fused pass. It is bit-exact with makeInputTensor() (test_preprocess_fused).

struct LetterboxPlan {
    cv::Size frame;                  // full camera frame
    cv::Rect roi;                    // part of the frame fed to the model (the whole frame unless ROI mode)
    cv::Size dst;                    // model input
    bool keepAspect = true;
    float scale = 1.f;               // letterbox: dst = (src - roi.tl) * scale + pad
    float scaleX = 1.f, scaleY = 1.f;   // stretch
    int newW = 0, newH = 0, padX = 0, padY = 0;   // content rectangle inside dst
    bool valid() const { return roi.width > 0 && roi.height > 0 && newW > 0 && newH > 0 && dst.area() > 0; }
    bool fullFrame() const { return roi == cv::Rect(0, 0, frame.width, frame.height); }
};

// roi == cv::Rect() means the full frame. A zero-size ROI or one outside the frame gives valid() == false.
LetterboxPlan makeLetterboxPlan(cv::Size frame, cv::Size dst, bool keepAspect, cv::Rect roi = {});

// Model px -> frame px (ROI offset applied), clamped to the ROI. For the full frame this equals unletterbox().
// edgeFlags (optional) receives kDetRoiEdge* bits for sides that touch an ROI border lying inside the frame.
cv::Rect2f planToFrame(const cv::Rect2f& modelBox, const LetterboxPlan& plan, std::uint8_t* edgeFlags = nullptr);
cv::Point2f planToFrame(const cv::Point2f& modelPx, const LetterboxPlan& plan);   // unclamped
cv::Point2f frameToPlan(const cv::Point2f& framePx, const LetterboxPlan& plan);   // unclamped inverse

// Allocation-free greedy NMS (same result as nms()): sorts `cands` in place, writes survivors to `keep`.
void nmsInto(std::vector<Detection>& cands, float iouThreshold, int maxDetections, std::vector<Detection>& keep,
             std::vector<std::uint8_t>& removed);

class FusedPreprocessor {
public:
    // Builds the value LUT with the reference convertTo() and enables NEON only if it reproduces all 256 values.
    void configure(const ModelSpec& spec);
    // frame: full BGR CV_8UC3 camera frame. out: 3 * plan.dst.area() floats, NCHW. false: plan/frame mismatch.
    bool run(const cv::Mat& frame, const LetterboxPlan& plan, float* out);
    bool neonActive() const { return neonOk_ && neonAllowed_; }
    bool neonVerified() const { return neonOk_; }
    void setNeonAllowed(bool on) { neonAllowed_ = on; }   // tests / bench: force the LUT path

private:
    void fillRow(float* d0, float* d1, float* d2, int n, float v) const;
    void convertRow(const std::uint8_t* bgr, float* dB, float* dG, float* dR, int n) const;
    float lut_[256] = {};
    float scale_ = 1.f / 255.f;
    bool rgb_ = true;
    int interp_ = 1;     // cv::INTER_LINEAR
    int pad_ = 114;
    bool neonOk_ = false, neonAllowed_ = true;
    cv::Mat scratch_;    // resized content, reused across frames
};

}  // namespace rc::ai
