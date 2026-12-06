#include "TestUtil.h"
#include "ai/GroundProjector.h"
#include "ai/Preprocess.h"

#include <opencv2/imgproc.hpp>

using namespace rc::ai;

int main() {
    // 4:3 -> 4:3: no padding, pure scale (320x240 -> 448x336, scale 1.4)
    {
        cv::Mat src(240, 320, CV_8UC3, cv::Scalar(10, 20, 30)), dst;
        auto info = letterbox(src, dst, {448, 336}, true, 114, cv::INTER_LINEAR);
        CHECK(dst.size() == cv::Size(448, 336));
        CHECK_NEAR(info.scale, 1.4, 1e-6);
        CHECK_NEAR(info.padX, 0, 1e-6);
        CHECK_NEAR(info.padY, 0, 1e-6);
        auto r = unletterbox({140.f, 70.f, 28.f, 56.f}, info);
        CHECK_NEAR(r.x, 100, 1e-4);
        CHECK_NEAR(r.y, 50, 1e-4);
        CHECK_NEAR(r.width, 20, 1e-4);
        CHECK_NEAR(r.height, 40, 1e-4);
    }
    // 16:9 -> 4:3: vertical padding with value 114
    {
        cv::Mat src(360, 640, CV_8UC3, cv::Scalar(0, 0, 255)), dst;
        auto info = letterbox(src, dst, {448, 336}, true, 114, cv::INTER_LINEAR);
        CHECK_NEAR(info.scale, 0.7, 1e-6);
        CHECK_NEAR(info.padX, 0, 1e-6);
        CHECK_NEAR(info.padY, 42, 1e-6);   // (336 - 252) / 2
        CHECK(dst.at<cv::Vec3b>(0, 0) == cv::Vec3b(114, 114, 114));
        CHECK(dst.at<cv::Vec3b>(168, 224) == cv::Vec3b(0, 0, 255));
        // box touching the padding is clamped into the image
        auto r = unletterbox({0.f, 0.f, 70.f, 84.f}, info);
        CHECK_NEAR(r.y, 0, 1e-4);
        CHECK_NEAR(r.height, 60, 1e-3);   // (84 - 42) / 0.7
    }
    // stretch mode
    {
        cv::Mat src(240, 320, CV_8UC3), dst;
        auto info = letterbox(src, dst, {320, 320}, false, 114, cv::INTER_LINEAR);
        auto r = unletterbox({0.f, 0.f, 160.f, 160.f}, info);
        CHECK_NEAR(r.width, 160, 1e-4);
        CHECK_NEAR(r.height, 120, 1e-4);
    }
    // NCHW tensor, RGB order, scale
    {
        cv::Mat src(2, 2, CV_8UC3, cv::Scalar(255, 0, 51));   // B=255 G=0 R=51
        ModelSpec spec;
        spec.rgb = true;
        std::vector<float> t;
        LetterboxInfo info;
        makeInputTensor(src, spec, {2, 2}, t, info);
        CHECK(t.size() == 12);
        CHECK_NEAR(t[0], 51.0 / 255.0, 1e-6);   // R plane first
        CHECK_NEAR(t[4], 0.0, 1e-6);            // G
        CHECK_NEAR(t[8], 1.0, 1e-6);            // B
    }
    // NMS
    {
        std::vector<Detection> d = {{{0, 0, 10, 10}, 0.9f}, {{1, 1, 10, 10}, 0.8f}, {{50, 50, 10, 10}, 0.7f}};
        auto k = nms(d, 0.5f, 100);
        CHECK(k.size() == 2);
        CHECK_NEAR(k[0].score, 0.9, 1e-6);
        CHECK(nms(d, 0.5f, 1).size() == 1);
    }
    // Ground projection reproduces calibration points and scales with frame size
    {
        GroundProjector g;
        CHECK(g.calibrate({{133, 259}, {315, 259}, {189, 147}, {259, 147}}, {{1, -0.5f}, {1, 0.5f}, {3, -0.5f}, {3, 0.5f}}, {448, 336}));
        auto m = g.toMeters({315, 259}, {448, 336});
        CHECK_NEAR(m.x, 1.0, 1e-3);
        CHECK_NEAR(m.y, 0.5, 1e-3);
        auto m2 = g.toMeters({189.f / 1.4f, 147.f / 1.4f}, {320, 240});
        CHECK_NEAR(m2.x, 3.0, 1e-3);
        CHECK_NEAR(m2.y, -0.5, 1e-3);
    }
    return test::finish("test_letterbox");
}
