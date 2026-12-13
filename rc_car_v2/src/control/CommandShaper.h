#pragma once
// Last stage before the VehicleController (ARCHITECTURE_V3 §6.3): anything non-finite becomes (0, centre),
// everything else is clamped into the configured limits and the duty is quantised (no 0.01 % chatter on I2C).
namespace rc::control {

struct ShaperConfig {
    double steerCenter = -75.0, steerMin = -90.0, steerMax = -50.0;
    double speedCapPct = 35.0;   // autonomy never exceeds this
    double quantumPct = 0.5;
};

struct Command {
    double pct = 0.0;            // forward duty, >= 0 (autonomy never reverses)
    double steerDeg = -75.0;
};

class CommandShaper {
public:
    explicit CommandShaper(ShaperConfig c = {}) : cfg_(c) {}
    // sanitized (optional) = true when a non-finite input was replaced.
    Command shape(const Command& in, bool* sanitized = nullptr) const;
    const ShaperConfig& config() const { return cfg_; }

private:
    ShaperConfig cfg_;
};

}  // namespace rc::control
