#pragma once
// Following-distance controller in duty space (ARCHITECTURE_V3 §6.3):
//   raw = clamp(Kp (r - r*) + Kd r_dot + Ki I, 0, cap)      (Ki = 0 by default; conditional integration)
//   duty = raw > 0 ? speedMin + raw (cap - speedMin) / cap : 0   (deadband compensation)
// 0 at r <= r_stop or without a valid target. Increases are acceleration- and jerk-limited, decreases immediate.
namespace rc::control {

struct GapConfig {
    double followDist = 1.5, stopDist = 0.8;   // m
    double kp = 20.0, kd = 8.0, ki = 0.0;      // duty % per m, per m/s, per m*s
    double iMax = 10.0;                        // integral clamp (duty %)
    double capPct = 35.0;
    double minPct = 10.0;                      // smallest duty that moves the car (drive.speed.min)
    double startPct = 2.0;                     // raw demand needed to start from standstill (hysteresis)
    double accelPctPerS = 40.0, jerkPctPerS2 = 400.0;
    double steerSlowdown = 0.5;                // cap reduction at full steering
};

class GapController {
public:
    explicit GapController(GapConfig c = {}) : cfg_(c) {}
    // steerFraction 0..1 (PurePursuit::steerFraction). Returns the duty (%).
    double step(double range, double rangeRate, double dt, bool valid, double steerFraction = 0.0);
    void reset();
    double output() const { return out_; }
    double integral() const { return integ_; }
    const GapConfig& config() const { return cfg_; }

private:
    GapConfig cfg_;
    double out_ = 0.0, rate_ = 0.0, integ_ = 0.0;
    bool moving_ = false;
};

}  // namespace rc::control
