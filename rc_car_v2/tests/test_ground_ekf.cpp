// Ground EKF (ARCHITECTURE_V3 §10), synthetic camera fitted to the car calibration, sigma = 2 px foot noise, 15 Hz:
//  - analytic Jacobian (jacobianToPixel) vs central differences of the pinhole model
//  - a person walking at the car (5 m -> 1 m, 1 m/s), crossing at 2.5 m (1 m/s), and a standing person with the car
//    driving at 0.8 m/s (ego compensation): after 1 s of tracking, range error <= 5 % within 3 m and RMS range-rate
//    error <= 0.15 m/s
//  - sigma_range grows with distance; above-horizon and too-far points are refused; outlier gating and re-init
//  - coasting with ego motion and yaw is pure geometry
//  - TRUNCATED / ROI-cut boxes mark the foot invalid in the tracker (rc-pfc then skips the EKF update)
#include "TestUtil.h"
#include "V3TestUtil.h"
#include "perception/GroundEkf.h"
#include "perception/Tracker.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <random>

namespace {

using rc::perception::GroundEkf;
using rc::perception::GroundEkfConfig;
const cv::Size kFrame(448, 336);

struct Truth {
    double x, y, vx, vy;   // ego frame, target world velocity
};

struct Stats {
    double maxRangeErr = 0.0, rdotSq = 0.0, vSq = 0.0;
    int n = 0, nNear = 0;   // samples used, and those within 3 m (guards against vacuous passes)
    GroundEkf ekf;
};

Stats run(const test::PinholeCam& cam, const rc::ai::GroundProjector& proj, const std::function<Truth(double)>& truth,
          double tEnd, double egoV, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> noise(0.0, 2.0);
    const GroundEkfConfig cfg;
    const double dt = 1.0 / 15.0;
    const float sigma = 4.f;   // what rc-pfc assumes (footSigmaK * footErr * box height, ~4-6 px here)
    Stats st;
    for (int k = 0; k * dt <= tEnd + 1e-9; ++k) {
        const double t = k * dt;
        const Truth g = truth(t);
        if (k > 0) st.ekf.predict(dt, egoV * dt, 0.0, 0.0, cfg);
        double u = 0, v = 0;
        cam.project(g.x, g.y, u, v);
        st.ekf.update(static_cast<float>(u + noise(rng)), static_cast<float>(v + noise(rng)), sigma, sigma, proj, kFrame, cfg);
        if (t < 1.0 || !st.ekf.initialized()) continue;
        const double r = std::hypot(g.x, g.y);
        if (r <= 3.0) {
            st.maxRangeErr = std::max(st.maxRangeErr, std::abs(st.ekf.range() - r) / r);
            ++st.nNear;
        }
        const double rdot = (g.x * (g.vx - egoV) + g.y * g.vy) / r;
        st.rdotSq += std::pow(st.ekf.rangeRate(egoV) - rdot, 2);
        st.vSq += std::pow(st.ekf.vx() - g.vx, 2) + std::pow(st.ekf.vy() - g.vy, 2);
        ++st.n;
    }
    return st;
}

double rms(double sq, int n) { return std::sqrt(sq / std::max(1, n)); }

}  // namespace

int main() {
    const test::PinholeCam cam;
    const rc::ai::GroundProjector proj = cam.projector();
    CHECK(proj.ready());
    const GroundEkfConfig cfg;

    // Jacobian: analytic (through H^-1) vs central differences of the exact pinhole model
    for (const auto& p : {cv::Point2d(1.2, 0.0), cv::Point2d(2.0, 0.5), cv::Point2d(3.0, -1.0), cv::Point2d(5.0, 1.0)}) {
        double J[4];
        CHECK(proj.jacobianToPixel(static_cast<float>(p.x), static_cast<float>(p.y), kFrame, J));
        const double e = 1e-5;
        double u1 = 0, v1 = 0, u2 = 0, v2 = 0, u3 = 0, v3 = 0, u4 = 0, v4 = 0;
        CHECK(cam.project(p.x + e, p.y, u1, v1) && cam.project(p.x - e, p.y, u2, v2) && cam.project(p.x, p.y + e, u3, v3) &&
              cam.project(p.x, p.y - e, u4, v4));
        const double N[4] = {(u1 - u2) / (2 * e), (u3 - u4) / (2 * e), (v1 - v2) / (2 * e), (v3 - v4) / (2 * e)};
        for (int i = 0; i < 4; ++i) CHECK(std::abs(J[i] - N[i]) <= 1e-3 * std::max(1.0, std::abs(N[i])));
    }

    // a person walking straight at the car
    {
        const Stats s = run(cam, proj, [](double t) { return Truth{5.0 - t, 0.3, -1.0, 0.0}; }, 4.0, 0.0, 1);
        std::printf("  approach: range err %.1f %%, rdot RMS %.3f m/s, final r %.2f m ttc %.2f s\n", 100 * s.maxRangeErr,
                    rms(s.rdotSq, s.n), s.ekf.range(), s.ekf.ttc(0.0));
        CHECK(s.n > 15 && s.nNear > 5);
        CHECK(s.maxRangeErr <= 0.05);
        CHECK(rms(s.rdotSq, s.n) <= 0.15);
        const double r = std::hypot(1.0, 0.3), ttc = r / (1.0 / r);   // r / |rdot|, rdot = x vx / r
        CHECK(s.ekf.ttc(0.0) > 0.0 && std::abs(s.ekf.ttc(0.0) - ttc) <= 0.25 * ttc);
    }
    // a person crossing in front
    {
        const Stats s = run(cam, proj, [](double t) { return Truth{2.5, -1.5 + t, 0.0, 1.0}; }, 3.0, 0.0, 2);
        std::printf("  crossing: range err %.1f %%, rdot RMS %.3f m/s, velocity RMS %.3f m/s, vy %.2f\n",
                    100 * s.maxRangeErr, rms(s.rdotSq, s.n), rms(s.vSq, s.n), s.ekf.vy());
        CHECK(s.n > 15 && s.nNear > 5);
        CHECK(s.maxRangeErr <= 0.05);
        CHECK(rms(s.rdotSq, s.n) <= 0.15);
        CHECK(rms(s.vSq, s.n) <= 0.25);
        CHECK(s.ekf.bearingDeg() > 0.0);   // ends on the right
    }
    // a standing person, the car driving at 0.8 m/s: the motion belongs to the ego, not the target
    {
        const Stats s = run(cam, proj, [](double t) { return Truth{4.0 - 0.8 * t, 0.2, 0.0, 0.0}; }, 3.5, 0.8, 3);
        std::printf("  ego approach: range err %.1f %%, rdot RMS %.3f m/s, target speed RMS %.3f m/s\n",
                    100 * s.maxRangeErr, rms(s.rdotSq, s.n), rms(s.vSq, s.n));
        CHECK(s.n > 15 && s.nNear > 5);
        CHECK(s.maxRangeErr <= 0.05);
        CHECK(rms(s.rdotSq, s.n) <= 0.15);
        CHECK(rms(s.vSq, s.n) <= 0.25);
    }

    // sigma_range grows with distance (same pixel noise)
    {
        double prev = 0.0;
        for (const double x : {1.5, 2.5, 4.0, 6.0}) {
            GroundEkf e;
            double u = 0, v = 0;
            cam.project(x, 0.0, u, v);
            CHECK(e.update(static_cast<float>(u), static_cast<float>(v), 4.f, 4.f, proj, kFrame, cfg) == GroundEkf::Result::Init);
            CHECK_NEAR(e.range(), x, 1e-3 * x);
            CHECK(e.sigmaRange() > prev);
            prev = e.sigmaRange();
        }
    }
    // above the horizon and too far: refused, nothing initialised
    {
        GroundEkf e;
        CHECK(e.update(224.f, static_cast<float>(cam.horizonRow()) - 10.f, 4.f, 4.f, proj, kFrame, cfg) == GroundEkf::Result::Invalid);
        double u = 0, v = 0;
        cam.project(40.0, 0.0, u, v);   // below the horizon but beyond maxRange (30 m)
        CHECK(e.update(static_cast<float>(u), static_cast<float>(v), 4.f, 4.f, proj, kFrame, cfg) == GroundEkf::Result::Invalid);
        CHECK(e.update(std::nanf(""), 200.f, 4.f, 4.f, proj, kFrame, cfg) == GroundEkf::Result::Invalid);
        CHECK(!e.initialized());
        rc::ai::GroundProjector none;   // no calibration at all
        CHECK(e.update(224.f, 250.f, 4.f, 4.f, none, kFrame, cfg) == GroundEkf::Result::Invalid);
    }
    // gating: one outlier is ignored, maxRejects in a row re-initialise from the measurement
    {
        GroundEkf e;
        double u = 0, v = 0;
        cam.project(2.0, 0.0, u, v);
        for (int k = 0; k < 20; ++k) {
            if (k) e.predict(1.0 / 15.0, 0.0, 0.0, 0.0, cfg);
            e.update(static_cast<float>(u), static_cast<float>(v), 4.f, 4.f, proj, kFrame, cfg);
        }
        const double r0 = e.range();
        e.predict(1.0 / 15.0, 0.0, 0.0, 0.0, cfg);
        CHECK(e.update(static_cast<float>(u), static_cast<float>(v) + 80.f, 4.f, 4.f, proj, kFrame, cfg) == GroundEkf::Result::Gated);
        CHECK_NEAR(e.range(), r0, 0.02);
        CHECK(e.update(static_cast<float>(u), static_cast<float>(v) + 80.f, 4.f, 4.f, proj, kFrame, cfg) == GroundEkf::Result::Gated);
        CHECK(e.update(static_cast<float>(u), static_cast<float>(v) + 80.f, 4.f, 4.f, proj, kFrame, cfg) == GroundEkf::Result::Reinit);
        CHECK(e.range() < r0 - 0.2);   // now at the (closer) new measurement
    }
    // coast: ego drives 1.6 m and then turns 0.3 rad clockwise; a standing target moves accordingly
    {
        GroundEkf e;
        double u = 0, v = 0;
        cam.project(3.0, 0.5, u, v);
        CHECK(e.update(static_cast<float>(u), static_cast<float>(v), 4.f, 4.f, proj, kFrame, cfg) == GroundEkf::Result::Init);
        const double x0 = e.x(), y0 = e.y();
        for (int k = 0; k < 20; ++k) e.predict(0.1, 0.08, 0.0, 0.01, cfg);
        CHECK_NEAR(e.x(), x0 - 1.6, 1e-9);
        CHECK_NEAR(e.y(), y0, 1e-9);
        const double sBefore = e.sigmaRange();
        e.predict(0.0, 0.0, 0.3, 0.0, cfg);
        const double x1 = std::cos(0.3) * (x0 - 1.6) + std::sin(0.3) * y0, y1 = -std::sin(0.3) * (x0 - 1.6) + std::cos(0.3) * y0;
        CHECK_NEAR(e.x(), x1, 1e-9);
        CHECK_NEAR(e.y(), y1, 1e-9);
        CHECK(e.sigmaRange() >= sBefore * 0.5);   // rotation alone does not shrink the uncertainty much
        e.predict(-1.0, 0.0, 0.0, 0.0, cfg);      // invalid dt: ignored
        CHECK_NEAR(e.x(), x1, 1e-9);
    }
    // TRUNCATED (box at the frame bottom) and ROI-cut feet are flagged by the tracker
    {
        rc::perception::Tracker tr;
        rc::ai::DetBatch b;
        b.frameW = 448;
        b.frameH = 336;
        b.tCaptureNs = 1'000'000'000;
        b.count = 2;
        b.dets[0] = {50.f, 120.f, 110.f, 335.5f, 0.9f, 0};                         // feet below the frame
        b.dets[1] = {250.f, 80.f, 300.f, 200.f, 0.9f, rc::ai::kDetRoiEdgeB};      // cut by the ROI bottom
        tr.update(b, 0.f);
        CHECK(tr.size() == 2);
        CHECK(tr[0].truncated && !tr[0].footValid);
        CHECK(!tr[1].truncated && !tr[1].footValid);
    }
    return test::finish("test_ground_ekf");
}
