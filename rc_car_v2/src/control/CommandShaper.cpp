#include "CommandShaper.h"

#include <algorithm>
#include <cmath>

namespace rc::control {

Command CommandShaper::shape(const Command& in, bool* sanitized) const {
    Command out;
    out.steerDeg = cfg_.steerCenter;
    const bool finite = std::isfinite(in.pct) && std::isfinite(in.steerDeg);
    if (sanitized) *sanitized = !finite;
    if (!finite) return out;   // (0, centre)
    double pct = std::clamp(in.pct, 0.0, std::max(0.0, cfg_.speedCapPct));
    if (cfg_.quantumPct > 0.0) pct = std::floor(pct / cfg_.quantumPct + 0.5) * cfg_.quantumPct;
    out.pct = std::min(pct, std::max(0.0, cfg_.speedCapPct));
    out.steerDeg = std::clamp(in.steerDeg, cfg_.steerMin, cfg_.steerMax);
    return out;
}

}  // namespace rc::control
