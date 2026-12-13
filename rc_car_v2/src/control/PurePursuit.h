#pragma once
// Pure-pursuit steering toward the target's ground point (ARCHITECTURE_V3 §6.3):
// kappa = 2y / (x^2 + y^2), delta = atan(kappa * L), servo = centre + gain * delta (deg), clamped to the existing
// servo range [-90, -50] around -75 and slew-limited to 120 deg/s. Larger servo angle = right (D key).
namespace rc::control {

struct PurePursuitConfig {
    double wheelbase = 0.0;          // m; 0 = uncalibrated (PF refuses to engage)
    double center = -75.0, minDeg = -90.0, maxDeg = -50.0;
    double gainDegPerRad = 57.29578;
    double slewDegPerS = 120.0;
    double minDist = 0.3;            // closer targets: hold the current steering
};

class PurePursuit {
public:
    explicit PurePursuit(PurePursuitConfig c = {});
    static double curvature(double x, double y);   // 1/m, + = right
    double target(double x, double y) const;       // clamped servo angle, no slew
    // One control step: slews toward target(x, y), or toward the centre when !valid.
    double step(double x, double y, double dt, bool valid);
    double angle() const { return angle_; }
    // |delta| as a fraction of the larger servo half-range (0..1): used to slow down in tight turns.
    double steerFraction() const;
    void reset() { angle_ = cfg_.center; }
    void reset(double currentAngle);                // start slewing from where the servo is (clamped; NaN = centre)
    const PurePursuitConfig& config() const { return cfg_; }

private:
    PurePursuitConfig cfg_;
    double angle_;
};

}  // namespace rc::control
