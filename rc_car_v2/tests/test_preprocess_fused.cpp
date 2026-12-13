// Fused preprocessing (ARCHITECTURE_V3 §10): FusedPreprocessor::run() must equal the reference makeInputTensor()
// bit for bit (memcmp) for every source size x model size x ROI x letterbox/stretch, with the NEON path and with
// the LUT path, plus a few interpolation / colour order / scale variants.
#include "TestUtil.h"
#include "ai/Preprocess.h"

#include <cstring>
#include <opencv2/core.hpp>
#include <vector>

namespace {

using rc::ai::FusedPreprocessor;
using rc::ai::LetterboxInfo;
using rc::ai::LetterboxPlan;
using rc::ai::ModelSpec;

int combos = 0, mismatches = 0, neonRuns = 0;

void compare(const cv::Mat& frame, const ModelSpec& spec, cv::Size dst, cv::Rect roi, const char* roiName) {
    const LetterboxPlan plan = rc::ai::makeLetterboxPlan(frame.size(), dst, spec.letterbox, roi);
    CHECK(plan.valid());
    if (!plan.valid()) return;
    std::vector<float> ref;
    LetterboxInfo info;
    rc::ai::makeInputTensor(frame(plan.roi), spec, dst, ref, info);
    // the plan and the reference pick the same geometry
    if (spec.letterbox) {
        CHECK(plan.scale == info.scale);
        CHECK(static_cast<float>(plan.padX) == info.padX && static_cast<float>(plan.padY) == info.padY);
    } else {
        CHECK(plan.scaleX == info.scaleX && plan.scaleY == info.scaleY);
    }
    for (const bool neon : {true, false}) {
        FusedPreprocessor fp;
        fp.configure(spec);
        fp.setNeonAllowed(neon);
        if (!neon) CHECK(!fp.neonActive());
        if (fp.neonActive()) ++neonRuns;
        std::vector<float> out(ref.size(), -1.f);
        CHECK(fp.run(frame, plan, out.data()));
        ++combos;
        if (std::memcmp(out.data(), ref.data(), ref.size() * sizeof(float)) != 0) {
            ++mismatches;
            std::printf("  mismatch: src %dx%d dst %dx%d roi %s letterbox %d interp %s rgb %d neon %d\n", frame.cols,
                        frame.rows, dst.width, dst.height, roiName, spec.letterbox ? 1 : 0, spec.interpolation.c_str(),
                        spec.rgb ? 1 : 0, neon && fp.neonActive() ? 1 : 0);
        }
    }
}

cv::Mat randomFrame(cv::Size s, int seed) {
    cv::Mat m(s, CV_8UC3);
    cv::RNG rng(static_cast<std::uint64_t>(seed));
    rng.fill(m, cv::RNG::UNIFORM, 0, 256);
    return m;
}

}  // namespace

int main() {
    const std::vector<cv::Size> srcs = {{448, 336}, {640, 480}, {1280, 720}, {333, 251}};
    const std::vector<cv::Size> dsts = {{320, 240}, {384, 288}, {448, 336}};
    int seed = 1;
    for (const cv::Size& s : srcs) {
        const cv::Mat frame = randomFrame(s, seed++);
        const cv::Rect full;   // = whole frame
        const cv::Rect centre(s.width / 4, s.height / 4, s.width / 2, s.height / 2);
        const cv::Rect edge(s.width - s.width / 3, s.height - s.height / 3, s.width / 3, s.height / 3);
        for (const cv::Size& d : dsts) {
            for (const bool lb : {true, false}) {
                ModelSpec spec;
                spec.letterbox = lb;
                compare(frame, spec, d, full, "full");
                compare(frame, spec, d, centre, "centre");
                compare(frame, spec, d, edge, "edge");
            }
        }
    }
    // variants on one source: interpolation, BGR input, unnormalised scale, other pad value
    {
        const cv::Mat frame = randomFrame({640, 480}, 99);
        const cv::Rect roi(100, 60, 300, 200);
        for (const char* interp : {"area", "nearest", "cubic"}) {
            ModelSpec spec;
            spec.interpolation = interp;
            compare(frame, spec, {320, 240}, {}, "full");
            compare(frame, spec, {384, 288}, roi, "roi");
        }
        ModelSpec bgr;
        bgr.rgb = false;
        compare(frame, bgr, {320, 240}, roi, "roi");
        ModelSpec raw;
        raw.scale = 1.0;
        raw.padValue = 0;
        compare(frame, raw, {448, 336}, {}, "full");
    }

    // invalid plans and inputs are refused
    {
        const cv::Mat frame = randomFrame({448, 336}, 7);
        FusedPreprocessor fp;
        fp.configure(ModelSpec{});
        std::vector<float> out(3 * 320 * 240);
        CHECK(!rc::ai::makeLetterboxPlan({448, 336}, {320, 240}, true, cv::Rect(10, 10, 0, 50)).valid());
        CHECK(!rc::ai::makeLetterboxPlan({448, 336}, {320, 240}, true, cv::Rect(400, 300, 100, 100)).valid());
        CHECK(!rc::ai::makeLetterboxPlan({448, 336}, {0, 240}, true).valid());
        const LetterboxPlan other = rc::ai::makeLetterboxPlan({640, 480}, {320, 240}, true);
        CHECK(!fp.run(frame, other, out.data()));   // frame size differs from the plan
        const LetterboxPlan ok = rc::ai::makeLetterboxPlan({448, 336}, {320, 240}, true);
        CHECK(!fp.run(frame, ok, nullptr));
        cv::Mat gray(336, 448, CV_8UC1, cv::Scalar(0));
        CHECK(!fp.run(gray, ok, out.data()));
        CHECK(fp.run(frame, ok, out.data()));
        std::printf("  NEON verified: %s\n", fp.neonVerified() ? "yes" : "no (LUT path)");
#if defined(__ARM_NEON)
        CHECK(fp.neonVerified());   // on the Pi the NEON path is the one under test
#endif
    }
    std::printf("  %d combinations (%d on the NEON path), %d mismatches\n", combos, neonRuns, mismatches);
#if defined(__ARM_NEON)
    CHECK(neonRuns > 0);
#endif
    CHECK(mismatches == 0);
    CHECK(combos >= 4 * 3 * 3 * 2 * 2);
    return test::finish("test_preprocess_fused");
}
