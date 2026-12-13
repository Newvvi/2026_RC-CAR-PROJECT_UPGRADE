#include "AebSupervisor.h"

#include <algorithm>
#include <cmath>

namespace rc::control {

using fusion::AebState;

void AebSupervisor::setEnabled(bool on) {
    if (on == enabled_) return;
    enabled_ = on;
    state_ = on ? AebState::Armed : AebState::Off;
    sawRelease_ = false;
    lastReason_ = "";
}

float AebSupervisor::stoppingDistance(float v, float sigmaV) const {
    const float vv = std::max(0.f, (std::isfinite(v) ? v : 0.f) + 2.f * (std::isfinite(sigmaV) ? sigmaV : 1.f));
    return vv * cfg_.reactionS + vv * vv / (2.f * std::max(0.1f, cfg_.decel)) + cfg_.margin;
}

bool AebSupervisor::inCorridor(const fusion::TrackOut& t) const {
    if (!(t.flags & fusion::kTrkGround) || (t.flags & fusion::kTrkCalibInvalid)) return false;
    if (!(t.gx > 0.f) || t.gx > cfg_.corridorLength) return false;
    const float horizon = t.ttc > 0.f ? std::min(t.ttc, 3.f) : 0.f;   // where it will be when we meet
    return std::abs(t.gy + t.gvy * horizon) <= cfg_.corridorHalfWidth || std::abs(t.gy) <= cfg_.corridorHalfWidth;
}

bool AebSupervisor::evaluate(const AebInputs& in, float dStop, std::uint32_t& id, const char*& reason) const {
    id = 0;
    reason = "";
    const float w = in.latest && in.latest->frameW > 0 ? static_cast<float>(in.latest->frameW) : 0.f;
    const int n = in.tracks ? in.count : 0;
    for (int i = 0; i < n; ++i) {
        const fusion::TrackOut& t = in.tracks[i];
        if (!(t.flags & fusion::kTrkFresh)) continue;
        if (t.flags & fusion::kTrkTruncated) {   // image-only: needs no calibration
            const float fw = w > 0.f ? w : std::max(t.x2, 1.f);
            const float lo = 0.5f * fw * (1.f - cfg_.centralBand), hi = 0.5f * fw * (1.f + cfg_.centralBand);
            if (t.x2 >= lo && t.x1 <= hi) {
                id = t.id;
                reason = "truncated";
                return true;
            }
        }
        if (!(t.flags & fusion::kTrkConfirmed) || !in.calibValid || !inCorridor(t)) continue;
        if (t.range - 2.f * t.sigmaRange <= dStop) {
            id = t.id;
            reason = "range";
            return true;
        }
        if (t.ttc > 0.f && t.ttc < cfg_.ttcMin && -t.rangeRate > cfg_.closingMin) {
            id = t.id;
            reason = "ttc";
            return true;
        }
    }
    // fast path: one confident detection close in front, before any track is confirmed
    if (in.latest && in.projector && in.calibValid && in.projector->ready() &&
        in.tNs - in.latest->tCaptureNs <= static_cast<std::int64_t>(cfg_.freshMs) * 1'000'000) {
        const ai::DetBatch& b = *in.latest;
        const cv::Size frame(b.frameW, b.frameH);
        for (int j = 0; j < b.count; ++j) {
            const ai::Det& d = b.dets[static_cast<std::size_t>(j)];
            if (!(d.score >= b.opThr + cfg_.fastScoreMargin) || (d.flags & ai::kDetRoiEdgeB)) continue;
            float x = 0.f, y = 0.f;
            if (!in.projector->toMetersFast(0.5f * (d.x1 + d.x2), d.y2, frame, x, y)) continue;
            if (x > 0.f && x <= cfg_.fastRange && std::abs(y) <= cfg_.corridorHalfWidth) {
                reason = "fast";
                return true;
            }
        }
    }
    return false;
}

AebDecision AebSupervisor::step(const AebInputs& in) {
    AebDecision d;
    d.dStop = stoppingDistance(in.ego.v, in.ego.sigmaV);
    if (!enabled_) {
        state_ = AebState::Off;
        d.state = state_;
        return d;
    }
    std::uint32_t id = 0;
    const char* reason = "";
    // The corridor is always evaluated (the release timer must see a person who stays in front of a stopped
    // car); it only triggers while moving forward or asked to.
    const bool occupied = evaluate(in, d.dStop, id, reason);
    const bool trigger = occupied && (in.movingForward || in.forwardRequested);
    if (occupied) {
        lastOccupiedNs_ = in.tNs;
        preemptUntilNs_ = in.tNs + static_cast<std::int64_t>(static_cast<double>(cfg_.preemptHoldS) * 1e9);
        preemptReason_ = reason;
    }
    if (trigger) {
        if (state_ != AebState::Braking) sawRelease_ = false;   // a new event needs its own release
        state_ = AebState::Braking;
        lastReason_ = reason;
        d.triggered = true;
        d.trackId = id;
    }
    if (!in.forwardRequested) sawRelease_ = true;
    switch (state_) {
        case AebState::Off: state_ = AebState::Armed; break;
        case AebState::Armed: break;
        case AebState::Braking:
            if (!occupied && static_cast<double>(in.tNs - lastOccupiedNs_) * 1e-9 >= cfg_.releaseClearS)
                state_ = AebState::Hold;
            break;
        case AebState::Hold:
            // Re-arm only after the key was released once: a key held through the event never restarts the
            // car, and the next deliberate press drives at once (V2 UI drops a press that hits an inhibit).
            if (sawRelease_) {
                state_ = AebState::Armed;
                lastReason_ = "";
            }
            break;
    }
    d.state = state_;
    const bool event = state_ == AebState::Braking || state_ == AebState::Hold;
    // Standing with someone inside the stopping distance: forward is blocked before anyone asks to move, so the
    // first forward press is refused by the vehicle instead of running until the next cycle. No event, no
    // release key needed; it lasts preemptHoldS past the last occupied cycle, so a detection flickering at the
    // corridor edge does not toggle the inhibit (and stutter the car) every cycle. Fail-safe: it only blocks longer.
    const bool preempt = state_ == AebState::Armed && (occupied || in.tNs < preemptUntilNs_);
    d.inhibit = event || preempt;
    d.reason = event ? lastReason_ : preempt ? preemptReason_ : "";
    return d;
}

}  // namespace rc::control
