#include "Preprocess.h"

#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>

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

std::vector<Detection> nms(std::vector<Detection> dets, float iouThreshold, int maxDetections) {
    std::sort(dets.begin(), dets.end(), [](const Detection& a, const Detection& b) { return a.score > b.score; });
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

}  // namespace rc::ai
