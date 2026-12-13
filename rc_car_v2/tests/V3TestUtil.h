#pragma once
// Shared fixtures for the V3 tests: a synthetic pinhole camera whose ground plane maps through an exact homography,
// so ground truth in metres and pixels is known for any point.
#include "ai/GroundProjector.h"

#include <cmath>
#include <numbers>
#include <opencv2/core.hpp>
#include <vector>

namespace test {

struct PinholeCam {
    // At the 448x336 base resolution. Fitted to the car's configured calibration (config.json: (1, +-0.5) m at
    // row 259, (3, +-0.5) m at row 147; residual < 2.5 px): effective height 0.96 m, pitch 22.7 deg, f 235.4 px,
    // horizon near row 69. The bottom row sees the ground at about 0.6 m.
    double fx = 235.4, fy = 235.4, cx = 224.0, cy = 168.0;
    double height = 0.96, pitchDeg = 22.7;

    // Ground point (x forward, y right, metres) -> base pixel. false behind the camera.
    bool project(double x, double y, double& u, double& v) const {
        const double th = pitchDeg * std::numbers::pi / 180.0;
        const double zc = x * std::cos(th) + height * std::sin(th);
        const double yc = -x * std::sin(th) + height * std::cos(th);
        if (zc <= 1e-6) return false;
        u = cx + fx * y / zc;
        v = cy + fy * yc / zc;
        return true;
    }
    // Same in an arbitrary frame size (the calibration scales with the frame).
    bool projectIn(double x, double y, cv::Size frame, double& u, double& v) const {
        if (!project(x, y, u, v)) return false;
        u *= frame.width / 448.0;
        v *= frame.height / 336.0;
        return true;
    }
    double horizonRow() const { return cy - fy * std::tan(pitchDeg * std::numbers::pi / 180.0); }

    rc::ai::GroundProjector projector() const {
        const double pts[4][2] = {{1.0, -0.5}, {1.0, 0.5}, {3.0, -0.5}, {3.0, 0.5}};
        std::vector<cv::Point2f> px, m;
        for (const auto& p : pts) {
            double u = 0, v = 0;
            project(p[0], p[1], u, v);
            px.emplace_back(static_cast<float>(u), static_cast<float>(v));
            m.emplace_back(static_cast<float>(p[0]), static_cast<float>(p[1]));
        }
        rc::ai::GroundProjector g;
        g.calibrate(px, m, cv::Size(448, 336));
        return g;
    }
};

}  // namespace test
