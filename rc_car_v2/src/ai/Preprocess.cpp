#include "Preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <opencv2/imgproc.hpp>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace rc::ai {

int interpolationFlag(const std::string& name) {
    if (name == "area") return cv::INTER_AREA;
    if (name == "nearest") return cv::INTER_NEAREST;
    if (name == "cubic") return cv::INTER_CUBIC;
    return cv::INTER_LINEAR;
}

LetterboxInfo letterbox(const cv::Mat& src, cv::Mat& dst, cv::Size dstSize, bool keepAspect, int padValue, int interp) {
    LetterboxInfo info;
    info.src = src.size();
    info.dst = dstSize;
    info.keepAspect = keepAspect;
    if (!keepAspect) {
        info.scaleX = static_cast<float>(dstSize.width) / static_cast<float>(src.cols);
        info.scaleY = static_cast<float>(dstSize.height) / static_cast<float>(src.rows);
        if (src.size() == dstSize) dst = src;
        else cv::resize(src, dst, dstSize, 0, 0, interp);
        return info;
    }
    info.scale = std::min(static_cast<float>(dstSize.width) / static_cast<float>(src.cols),
                          static_cast<float>(dstSize.height) / static_cast<float>(src.rows));
    const int newW = static_cast<int>(std::round(src.cols * info.scale));
    const int newH = static_cast<int>(std::round(src.rows * info.scale));
    const int padW = dstSize.width - newW, padH = dstSize.height - newH;
    info.padX = static_cast<float>(padW / 2);
    info.padY = static_cast<float>(padH / 2);
    if (newW == src.cols && newH == src.rows && padW == 0 && padH == 0) {
        dst = src;
        return info;
    }
    cv::Mat resized;
    if (newW == src.cols && newH == src.rows) resized = src;
    else cv::resize(src, resized, cv::Size(newW, newH), 0, 0, interp);
    const int left = padW / 2, top = padH / 2;
    cv::copyMakeBorder(resized, dst, top, padH - top, left, padW - left, cv::BORDER_CONSTANT,
                       cv::Scalar::all(padValue));
    return info;
}

cv::Rect2f unletterbox(const cv::Rect2f& r, const LetterboxInfo& info) {
    float x1, y1, x2, y2;
    if (info.keepAspect) {
        x1 = (r.x - info.padX) / info.scale;
        y1 = (r.y - info.padY) / info.scale;
        x2 = (r.x + r.width - info.padX) / info.scale;
        y2 = (r.y + r.height - info.padY) / info.scale;
    } else {
        x1 = r.x / info.scaleX;
        y1 = r.y / info.scaleY;
        x2 = (r.x + r.width) / info.scaleX;
        y2 = (r.y + r.height) / info.scaleY;
    }
    const float W = static_cast<float>(info.src.width), H = static_cast<float>(info.src.height);
    x1 = std::clamp(x1, 0.f, W);
    x2 = std::clamp(x2, 0.f, W);
    y1 = std::clamp(y1, 0.f, H);
    y2 = std::clamp(y2, 0.f, H);
    return {x1, y1, std::max(0.f, x2 - x1), std::max(0.f, y2 - y1)};
}

void makeInputTensor(const cv::Mat& bgr, const ModelSpec& spec, cv::Size inputSize, std::vector<float>& out,
                     LetterboxInfo& info) {
    cv::Mat boxed;
    info = letterbox(bgr, boxed, inputSize, spec.letterbox, spec.padValue, interpolationFlag(spec.interpolation));
    cv::Mat color;
    if (spec.rgb) cv::cvtColor(boxed, color, cv::COLOR_BGR2RGB);
    else color = boxed;
    cv::Mat f;
    color.convertTo(f, CV_32FC3, spec.scale);   // [H, W, 3]

    const int H = inputSize.height, W = inputSize.width;
    out.resize(static_cast<std::size_t>(3) * H * W);   // [1, 3, H, W]
    std::vector<cv::Mat> planes = {
        cv::Mat(H, W, CV_32F, out.data()),
        cv::Mat(H, W, CV_32F, out.data() + static_cast<std::size_t>(H) * W),
        cv::Mat(H, W, CV_32F, out.data() + static_cast<std::size_t>(2) * H * W),
    };
    cv::split(f, planes);   // writes into the preallocated planes (same size/type -> no realloc)
}

float iou(const cv::Rect2f& a, const cv::Rect2f& b) {
    const float inter = (a & b).area();
    const float uni = a.area() + b.area() - inter;
    return uni > 0.f ? inter / uni : 0.f;
}

namespace {
// Score descending with a geometric tie-break: a total order, so the kept set does not depend on the input
// order or on which candidates below the operating threshold are present (V3 decodes a superset).
bool detBefore(const Detection& a, const Detection& b) {
    if (a.score != b.score) return a.score > b.score;
    if (a.box.x != b.box.x) return a.box.x < b.box.x;
    if (a.box.y != b.box.y) return a.box.y < b.box.y;
    if (a.box.width != b.box.width) return a.box.width < b.box.width;
    return a.box.height < b.box.height;
}
}  // namespace

std::vector<Detection> nms(std::vector<Detection> dets, float iouThreshold, int maxDetections) {
    std::sort(dets.begin(), dets.end(), detBefore);
    std::vector<Detection> keep;
    if (maxDetections <= 0) return keep;
    std::vector<bool> removed(dets.size(), false);
    for (std::size_t i = 0; i < dets.size(); ++i) {
        if (removed[i]) continue;
        keep.push_back(dets[i]);
        if (static_cast<int>(keep.size()) >= maxDetections) break;
        for (std::size_t j = i + 1; j < dets.size(); ++j)
            if (!removed[j] && iou(dets[i].box, dets[j].box) > iouThreshold) removed[j] = true;
    }
    return keep;
}

// ---------------------------------------------------------------- V3
LetterboxPlan makeLetterboxPlan(cv::Size frame, cv::Size dst, bool keepAspect, cv::Rect roi) {
    LetterboxPlan p;
    p.frame = frame;
    p.dst = dst;
    p.keepAspect = keepAspect;
    const cv::Rect full(0, 0, frame.width, frame.height);
    p.roi = roi == cv::Rect() ? full : roi;
    if (frame.width <= 0 || frame.height <= 0 || dst.width <= 0 || dst.height <= 0 || p.roi.width <= 0 ||
        p.roi.height <= 0 || (p.roi & full) != p.roi)
        return p;   // newW == 0 -> !valid()
    const int sw = p.roi.width, sh = p.roi.height;
    if (!keepAspect) {
        p.scaleX = static_cast<float>(dst.width) / static_cast<float>(sw);
        p.scaleY = static_cast<float>(dst.height) / static_cast<float>(sh);
        p.newW = dst.width;
        p.newH = dst.height;
        return p;
    }
    // Same arithmetic as letterbox() so that both paths pick identical sizes and padding.
    p.scale = std::min(static_cast<float>(dst.width) / static_cast<float>(sw),
                       static_cast<float>(dst.height) / static_cast<float>(sh));
    const int newW = static_cast<int>(std::round(sw * p.scale));
    const int newH = static_cast<int>(std::round(sh * p.scale));
    if (newW <= 0 || newH <= 0 || newW > dst.width || newH > dst.height) return p;
    p.newW = newW;
    p.newH = newH;
    p.padX = (dst.width - newW) / 2;
    p.padY = (dst.height - newH) / 2;
    return p;
}

cv::Rect2f planToFrame(const cv::Rect2f& r, const LetterboxPlan& p, std::uint8_t* edgeFlags) {
    float x1, y1, x2, y2;
    if (p.keepAspect) {
        const float px = static_cast<float>(p.padX), py = static_cast<float>(p.padY);
        x1 = (r.x - px) / p.scale;
        y1 = (r.y - py) / p.scale;
        x2 = (r.x + r.width - px) / p.scale;
        y2 = (r.y + r.height - py) / p.scale;
    } else {
        x1 = r.x / p.scaleX;
        y1 = r.y / p.scaleY;
        x2 = (r.x + r.width) / p.scaleX;
        y2 = (r.y + r.height) / p.scaleY;
    }
    const float L = static_cast<float>(p.roi.x), T = static_cast<float>(p.roi.y);
    const float R = L + static_cast<float>(p.roi.width), B = T + static_cast<float>(p.roi.height);
    x1 = std::clamp(x1 + L, L, R);
    x2 = std::clamp(x2 + L, L, R);
    y1 = std::clamp(y1 + T, T, B);
    y2 = std::clamp(y2 + T, T, B);
    if (edgeFlags) {
        std::uint8_t f = 0;
        if (!p.fullFrame()) {
            constexpr float tol = 0.5f;
            if (p.roi.x > 0 && x1 <= L + tol) f |= kDetRoiEdgeL;
            if (p.roi.x + p.roi.width < p.frame.width && x2 >= R - tol) f |= kDetRoiEdgeR;
            if (p.roi.y > 0 && y1 <= T + tol) f |= kDetRoiEdgeT;
            if (p.roi.y + p.roi.height < p.frame.height && y2 >= B - tol) f |= kDetRoiEdgeB;
        }
        *edgeFlags = f;
    }
    return {x1, y1, std::max(0.f, x2 - x1), std::max(0.f, y2 - y1)};
}

cv::Point2f planToFrame(const cv::Point2f& m, const LetterboxPlan& p) {
    const cv::Point2f o(static_cast<float>(p.roi.x), static_cast<float>(p.roi.y));
    if (p.keepAspect)
        return {(m.x - static_cast<float>(p.padX)) / p.scale + o.x, (m.y - static_cast<float>(p.padY)) / p.scale + o.y};
    return {m.x / p.scaleX + o.x, m.y / p.scaleY + o.y};
}

cv::Point2f frameToPlan(const cv::Point2f& f, const LetterboxPlan& p) {
    const float dx = f.x - static_cast<float>(p.roi.x), dy = f.y - static_cast<float>(p.roi.y);
    if (p.keepAspect) return {dx * p.scale + static_cast<float>(p.padX), dy * p.scale + static_cast<float>(p.padY)};
    return {dx * p.scaleX, dy * p.scaleY};
}

void nmsInto(std::vector<Detection>& cands, float iouThreshold, int maxDetections, std::vector<Detection>& keep,
             std::vector<std::uint8_t>& removed) {
    std::sort(cands.begin(), cands.end(), detBefore);
    keep.clear();
    if (maxDetections <= 0) return;
    removed.assign(cands.size(), 0);   // keeps capacity: no allocation once warmed up
    for (std::size_t i = 0; i < cands.size(); ++i) {
        if (removed[i]) continue;
        keep.push_back(cands[i]);
        if (static_cast<int>(keep.size()) >= maxDetections) break;
        for (std::size_t j = i + 1; j < cands.size(); ++j)
            if (!removed[j] && iou(cands[i].box, cands[j].box) > iouThreshold) removed[j] = 1;
    }
}

#if defined(__ARM_NEON)
namespace {
inline void store16(float* d, uint8x16_t v, float32x4_t s) {
    const uint16x8_t lo = vmovl_u8(vget_low_u8(v));
    const uint16x8_t hi = vmovl_u8(vget_high_u8(v));
    vst1q_f32(d, vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo))), s));
    vst1q_f32(d + 4, vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo))), s));
    vst1q_f32(d + 8, vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi))), s));
    vst1q_f32(d + 12, vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi))), s));
}
// 16 BGR pixels -> three planes of 16 floats (value * scale, one IEEE rounding like convertTo).
inline void neonConvert16(const std::uint8_t* bgr, float* dB, float* dG, float* dR, float32x4_t s) {
    const uint8x16x3_t px = vld3q_u8(bgr);
    store16(dB, px.val[0], s);
    store16(dG, px.val[1], s);
    store16(dR, px.val[2], s);
}
}  // namespace
#endif

void FusedPreprocessor::configure(const ModelSpec& spec) {
    rgb_ = spec.rgb;
    interp_ = interpolationFlag(spec.interpolation);
    pad_ = std::clamp(spec.padValue, 0, 255);   // copyMakeBorder saturates the pad value the same way
    scale_ = static_cast<float>(spec.scale);
    cv::Mat ramp(1, 256, CV_8UC1);
    for (int i = 0; i < 256; ++i) ramp.at<std::uint8_t>(0, i) = static_cast<std::uint8_t>(i);
    cv::Mat f;
    ramp.convertTo(f, CV_32F, spec.scale);   // the reference conversion defines every value
    for (int i = 0; i < 256; ++i) lut_[i] = f.at<float>(0, i);
    neonOk_ = false;
#if defined(__ARM_NEON)
    {
        const float32x4_t s = vdupq_n_f32(scale_);
        std::uint8_t px[48];
        float b[16], g[16], r[16];
        bool ok = true;
        for (int base = 0; base < 256 && ok; base += 16) {
            for (int k = 0; k < 16; ++k) {
                const int v = base + k;
                px[3 * k] = static_cast<std::uint8_t>(v);
                px[3 * k + 1] = static_cast<std::uint8_t>(255 - v);
                px[3 * k + 2] = static_cast<std::uint8_t>((v * 7) & 255);
            }
            neonConvert16(px, b, g, r, s);
            for (int k = 0; k < 16 && ok; ++k) {
                ok = std::memcmp(&b[k], &lut_[px[3 * k]], sizeof(float)) == 0 &&
                     std::memcmp(&g[k], &lut_[px[3 * k + 1]], sizeof(float)) == 0 &&
                     std::memcmp(&r[k], &lut_[px[3 * k + 2]], sizeof(float)) == 0;
            }
        }
        neonOk_ = ok;   // otherwise the LUT path is used (always exact)
    }
#endif
}

void FusedPreprocessor::fillRow(float* d0, float* d1, float* d2, int n, float v) const {
    std::fill_n(d0, n, v);
    std::fill_n(d1, n, v);
    std::fill_n(d2, n, v);
}

void FusedPreprocessor::convertRow(const std::uint8_t* bgr, float* dB, float* dG, float* dR, int n) const {
    int x = 0;
#if defined(__ARM_NEON)
    if (neonOk_ && neonAllowed_) {
        const float32x4_t s = vdupq_n_f32(scale_);
        for (; x + 16 <= n; x += 16) neonConvert16(bgr + 3 * x, dB + x, dG + x, dR + x, s);
    }
#endif
    for (; x < n; ++x) {
        dB[x] = lut_[bgr[3 * x]];
        dG[x] = lut_[bgr[3 * x + 1]];
        dR[x] = lut_[bgr[3 * x + 2]];
    }
}

bool FusedPreprocessor::run(const cv::Mat& frame, const LetterboxPlan& p, float* out) {
    if (!p.valid() || !out || frame.type() != CV_8UC3 || frame.size() != p.frame) return false;
    const cv::Mat src = frame(p.roi);
    const cv::Mat* content = &src;
    if (p.newW != p.roi.width || p.newH != p.roi.height) {
        cv::resize(src, scratch_, cv::Size(p.newW, p.newH), 0, 0, interp_);   // same call as letterbox()
        content = &scratch_;
    }
    const int W = p.dst.width, H = p.dst.height;
    const std::size_t plane = static_cast<std::size_t>(W) * static_cast<std::size_t>(H);
    float* p0 = out;
    float* p1 = out + plane;
    float* p2 = out + 2 * plane;
    float* dR = rgb_ ? p0 : p2;   // reference: cvtColor(BGR2RGB) then split -> R, G, B planes
    float* dG = p1;
    float* dB = rgb_ ? p2 : p0;
    const float padV = lut_[pad_];
    const int right = W - p.padX - p.newW;
    for (int y = 0; y < H; ++y) {
        const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(W);
        const int cy = y - p.padY;
        if (cy < 0 || cy >= p.newH) {
            fillRow(p0 + row, p1 + row, p2 + row, W, padV);
            continue;
        }
        if (p.padX > 0) fillRow(p0 + row, p1 + row, p2 + row, p.padX, padV);
        const std::size_t c = row + static_cast<std::size_t>(p.padX);
        convertRow(content->ptr<std::uint8_t>(cy), dB + c, dG + c, dR + c, p.newW);
        if (right > 0) {
            const std::size_t o = c + static_cast<std::size_t>(p.newW);
            fillRow(p0 + o, p1 + o, p2 + o, right, padV);
        }
    }
    return true;
}

}  // namespace rc::ai
