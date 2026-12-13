#pragma once
// Automatic emergency braking for SAFETY_STOP and PERSON_FOLLOW (ARCHITECTURE_V3 §6.3).
// Corridor: 0 < x <= length and |y + vy * TTC| <= half width (people walking in from the side count too).
// Triggers (only while moving forward or asked to): r - 2 sigma_r <= d_stop(v + 2 sigma_v); TTC < 1 s with
// closing speed > 0.2 m/s; a TRUNCATED person in the central image band; or the fast path: one detection
// >= opThr + 0.1 within 1 m (no confirmation wait). Acts through setForwardInhibit("aeb"): reversing stays allowed.
// Release: corridor clear for 1 s AND the forward key (PF: deadman) released at least once since the trigger;
// the next press then drives again. A key held through the event never restarts the car by itself.
#include "ai/DetBatch.h"
#include "ai/GroundProjector.h"
#include "fusion/WorldState.h"

#include <cstdint>

namespace rc::control {

struct AebConfig {
    float corridorHalfWidth = 0.25f, corridorLength = 4.0f;
    float reactionS = 0.2f, decel = 1.5f, margin = 0.3f;
    float ttcMin = 1.0f, closingMin = 0.2f;
    float fastRange = 1.0f, fastScoreMargin = 0.1f;
    float releaseClearS = 1.0f;
    float centralBand = 0.5f;      // truncated boxes count if they overlap the central band (fraction of width)
    int freshMs = 300;             // detections older than this are not used by the fast path
    float preemptHoldS = 0.2f;     // pre-emptive inhibit outlives the last occupied cycle (edge flicker)
};

struct AebInputs {
    std::int64_t tNs = 0;
    const fusion::TrackOut* tracks = nullptr;
    int count = 0;
    fusion::EgoState ego;
    bool calibValid = false;
    bool forwardRequested = false;   // forward key (SAFETY_STOP) or deadman (PF)
    bool movingForward = false;      // duty > 0 or v > 0.1 m/s
    const ai::DetBatch* latest = nullptr;          // newest detections for the fast path (may be null)
    const ai::GroundProjector* projector = nullptr;
};

struct AebDecision {
    fusion::AebState state = fusion::AebState::Off;
    bool inhibit = false;            // forward blocked: Braking/Hold, or Armed with the corridor occupied
    bool triggered = false;          // a trigger fired in this step
    float dStop = 0.f;
    std::uint32_t trackId = 0;       // trigger track (0 = fast path or none)
    const char* reason = "";
};

class AebSupervisor {
public:
    explicit AebSupervisor(AebConfig c = {}) : cfg_(c) {}
    void setEnabled(bool on);
    bool enabled() const { return enabled_; }
    AebDecision step(const AebInputs& in);
    float stoppingDistance(float v, float sigmaV) const;
    bool inCorridor(const fusion::TrackOut& t) const;
    fusion::AebState state() const { return state_; }
    const AebConfig& config() const { return cfg_; }

private:
    bool evaluate(const AebInputs& in, float dStop, std::uint32_t& id, const char*& reason) const;

    AebConfig cfg_;
    bool enabled_ = false;
    fusion::AebState state_ = fusion::AebState::Off;
    std::int64_t lastOccupiedNs_ = 0;
    std::int64_t preemptUntilNs_ = 0;
    const char* preemptReason_ = "";
    bool sawRelease_ = false;
    const char* lastReason_ = "";
};

}  // namespace rc::control
