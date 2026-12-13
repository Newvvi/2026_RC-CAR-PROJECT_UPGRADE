// Coordinate chain of the V3 detector path (ARCHITECTURE_V3 §10): frame -> model -> frame round trips for every
// plan (full frame and ROI, letterbox and stretch), equality with the V2 unletterbox() on the full frame, ROI clamp
// and edge flags, and ground metres that do not depend on the capture size (640x480 vs 448x336).
#include "TestUtil.h"
#include "V3TestUtil.h"
#include "ai/DetBatch.h"
#include "ai/Preprocess.h"

#include <algorithm>
#include <opencv2/imgproc.hpp>
#include <vector>

namespace {

using rc::ai::LetterboxPlan;

float maxErr = 0.f;
void near(cv::Point2f a, cv::Point2f b, float tol) {
    const float e = std::max(std::abs(a.x - b.x), std::abs(a.y - b.y));
    maxErr = std::max(maxErr, e);
    CHECK(e <= tol);
}

}  // namespace

int main() {
    const std::vector<cv::Size> frames = {{448, 336}, {640, 480}};
    const std::vector<cv::Size> dsts = {{320, 240}, {384, 288}, {448, 336}};
    for (const cv::Size& f : frames) {
        const std::vector<cv::Rect> rois = {cv::Rect(), cv::Rect(f.width / 4, f.height / 4, f.width / 2, f.height / 2),
                                            cv::Rect(f.width - f.width / 3, 0, f.width / 3, f.height / 2)};
        for (const cv::Size& d : dsts) {
            for (const bool lb : {true, false}) {
                for (const cv::Rect& roi : rois) {
                    const LetterboxPlan p = rc::ai::makeLetterboxPlan(f, d, lb, roi);
                    CHECK(p.valid());
                    // frame -> model -> frame on a grid inside the ROI
                    for (int gy = 0; gy <= 8; ++gy)
                        for (int gx = 0; gx <= 8; ++gx) {
                            const cv::Point2f fp(p.roi.x + p.roi.width * gx / 8.f, p.roi.y + p.roi.height * gy / 8.f);
                            near(rc::ai::planToFrame(rc::ai::frameToPlan(fp, p), p), fp, 1e-3f);
                        }
                    // model -> frame -> model over the content rectangle
                    for (int k = 0; k <= 10; ++k) {
                        const cv::Point2f mp(p.padX + p.newW * k / 10.f, p.padY + p.newH * (10 - k) / 10.f);
                        near(rc::ai::frameToPlan(rc::ai::planToFrame(mp, p), p), mp, 1e-3f);
                    }
                }
                // full frame: identical to the V2 unletterbox()
                const LetterboxPlan full = rc::ai::makeLetterboxPlan(f, d, lb);
                cv::Mat src(f, CV_8UC3, cv::Scalar::all(0)), boxed;
                const rc::ai::LetterboxInfo info = rc::ai::letterbox(src, boxed, d, lb, 114, cv::INTER_LINEAR);
                CHECK(full.fullFrame());
                const cv::Rect2f boxes[] = {{10.f, 20.f, 50.f, 120.f},
                                            {-5.f, -5.f, 30.f, 30.f},   // reaches into the padding: clamped
                                            {static_cast<float>(d.width) - 20.f, static_cast<float>(d.height) - 40.f, 60.f, 80.f}};
                for (const cv::Rect2f& b : boxes) {
                    std::uint8_t flags = 0xFF;
                    const cv::Rect2f a = rc::ai::planToFrame(b, full, &flags);
                    const cv::Rect2f r = rc::ai::unletterbox(b, info);
                    near(a.tl(), r.tl(), 1e-3f);
                    near(a.br(), r.br(), 1e-3f);
                    CHECK(flags == 0);   // full frame: never an ROI edge
                    CHECK(a.x >= 0.f && a.y >= 0.f && a.x + a.width <= f.width + 1e-3f && a.y + a.height <= f.height + 1e-3f);
                }
            }
        }
    }

    // ROI clamp and edge flags: ROI inside the frame on the left/top, touching the frame on the right
    {
        const cv::Size f(640, 480);
        const cv::Rect roi(400, 100, 240, 180);   // right edge = frame edge (640)
        const LetterboxPlan p = rc::ai::makeLetterboxPlan(f, {320, 240}, true, roi);
        CHECK(p.valid() && !p.fullFrame());
        // a box spilling over every side of the model input
        std::uint8_t flags = 0;
        const cv::Rect2f all = rc::ai::planToFrame(cv::Rect2f(-50.f, -50.f, 500.f, 400.f), p, &flags);
        near(all.tl(), cv::Point2f(400.f, 100.f), 1e-3f);
        near(all.br(), cv::Point2f(640.f, 280.f), 1e-3f);
        CHECK(flags & rc::ai::kDetRoiEdgeL);
        CHECK(flags & rc::ai::kDetRoiEdgeT);
        CHECK(flags & rc::ai::kDetRoiEdgeB);         // ROI bottom (280) lies inside the frame: feet may be cut
        CHECK(!(flags & rc::ai::kDetRoiEdgeR));      // ROI right is the frame border: not an ROI cut
        // an interior box: unchanged by the round trip, no flags
        const cv::Rect2f inner(450.f, 150.f, 40.f, 90.f);
        const cv::Point2f m1 = rc::ai::frameToPlan(inner.tl(), p), m2 = rc::ai::frameToPlan(inner.br(), p);
        const cv::Rect2f back = rc::ai::planToFrame(cv::Rect2f(m1, m2), p, &flags);
        near(back.tl(), inner.tl(), 1e-3f);
        near(back.br(), inner.br(), 1e-3f);
        CHECK(flags == 0);
        // ROI chaining: the same frame point through two different plans
        const LetterboxPlan wide = rc::ai::makeLetterboxPlan(f, {384, 288}, true);
        const cv::Point2f fp(500.f, 200.f);
        near(rc::ai::planToFrame(rc::ai::frameToPlan(fp, wide), wide), rc::ai::planToFrame(rc::ai::frameToPlan(fp, p), p), 1e-3f);
    }

    // zero-size or out-of-frame ROI is refused
    CHECK(!rc::ai::makeLetterboxPlan({640, 480}, {320, 240}, true, cv::Rect(100, 100, 0, 10)).valid());
    CHECK(!rc::ai::makeLetterboxPlan({640, 480}, {320, 240}, true, cv::Rect(100, 100, 10, 0)).valid());
    CHECK(!rc::ai::makeLetterboxPlan({640, 480}, {320, 240}, true, cv::Rect(600, 400, 100, 100)).valid());
    CHECK(!rc::ai::makeLetterboxPlan({640, 480}, {320, 240}, true, cv::Rect(-10, 0, 100, 100)).valid());

    // ground metres do not depend on the capture size, and the whole chain lands on the truth
    {
        const test::PinholeCam cam;
        const rc::ai::GroundProjector g = cam.projector();
        CHECK(g.ready());
        float worstScale = 0.f, worstTruth = 0.f, worstFast = 0.f, worstPx = 0.f, worstChain = 0.f;
        const LetterboxPlan roiPlan = rc::ai::makeLetterboxPlan({640, 480}, {320, 240}, true, cv::Rect(160, 120, 320, 240));
        for (double x = 0.5; x <= 6.0; x += 0.5)
            for (double y = -1.5; y <= 1.5; y += 0.5) {
                double u = 0, v = 0;
                if (!cam.project(x, y, u, v) || u < 0 || u > 448 || v < 0 || v > 336) continue;
                const cv::Point2f p448(static_cast<float>(u), static_cast<float>(v));
                const cv::Point2f p640(p448.x * 640.f / 448.f, p448.y * 480.f / 336.f);
                const cv::Point2f m448 = g.toMeters(p448, {448, 336});
                const cv::Point2f m640 = g.toMeters(p640, {640, 480});
                worstScale = std::max(worstScale, static_cast<float>(cv::norm(m448 - m640)));
                worstTruth = std::max(worstTruth, static_cast<float>(std::hypot(m448.x - x, m448.y - y)));
                float fx = 0.f, fy = 0.f;
                CHECK(g.toMetersFast(p640.x, p640.y, {640, 480}, fx, fy));
                worstFast = std::max(worstFast, std::hypot(fx - m640.x, fy - m640.y));
                float pu = 0.f, pv = 0.f;
                CHECK(g.toPixel(static_cast<float>(x), static_cast<float>(y), {640, 480}, pu, pv));
                worstPx = std::max(worstPx, std::hypot(pu - p640.x, pv - p640.y));
                if (roiPlan.roi.contains(cv::Point(static_cast<int>(p640.x), static_cast<int>(p640.y)))) {
                    const cv::Point2f model = rc::ai::frameToPlan(p640, roiPlan);   // detector output in ROI model px
                    const cv::Point2f back = rc::ai::planToFrame(model, roiPlan);
                    const cv::Point2f mc = g.toMeters(back, {640, 480});
                    worstChain = std::max(worstChain, static_cast<float>(std::hypot(mc.x - x, mc.y - y)));
                }
            }
        std::printf("  metres: 640 vs 448 %.2e, truth %.2e, fast %.2e, chain %.2e; toPixel %.2e px\n", worstScale,
                    worstTruth, worstFast, worstChain, worstPx);
        CHECK(worstScale <= 1e-4f);
        CHECK(worstFast <= 1e-4f);
        CHECK(worstTruth <= 2e-3f);
        CHECK(worstChain <= 2e-3f);
        CHECK(worstPx <= 1e-2f);
        float hx = 0.f, hy = 0.f;   // above the horizon: no ground solution
        CHECK(!g.toMetersFast(224.f, static_cast<float>(cam.horizonRow()) - 20.f, {448, 336}, hx, hy));
        CHECK(std::abs(g.horizonRow({448, 336}) - static_cast<float>(cam.horizonRow())) < 0.5f);
    }
    std::printf("  max round-trip error %.2e px\n", maxErr);
    return test::finish("test_unletterbox_dynamic");
}
