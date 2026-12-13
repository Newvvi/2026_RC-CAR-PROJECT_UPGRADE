#pragma once
// Policy state machine (ARCHITECTURE_V3 §6.3, safety layer L4). Pure logic: rc-pfc feeds it one PolicyInputs per
// control cycle and applies the decision to the vehicle; tests drive it directly.
//   MANUAL        : V2 behaviour, rc-pfc writes nothing to the vehicle.
//   SAFETY_STOP   : manual driving + AEB (forward only) + "perception" forward inhibit when perception stalls.
//   PERSON_FOLLOW : rc-pfc owns the vehicle (driveAt). Entry needs: stopped, drive calibration, camera mount
//                   centred (ground calibration valid), AI and camera OK, a locked CONFIRMED target, fresh
//                   perception and the deadman held. A request that fails a guard stays pending (reason says why).
// Inside PF: deadman released -> IDLE (stop); perception stale or target lost -> WAITING (gentle stop, same target
// only: no automatic re-lock); manual drive/steer input -> MANUAL + stop; AI/camera fault or mount moved ->
// SAFETY_STOP (perception inhibit keeps forward blocked until perception is back).
#include "fusion/WorldState.h"

#include <cstdint>

namespace rc::control {

struct PolicyConfig {
    double perceptionStaleMs = 300.0;
    double targetLostMs = 500.0;
    double uncalibratedCapPct = 30.0;   // SAFETY_STOP without ground calibration: forward duty cap (< 0 = none)
};

struct PolicyInputs {
    std::int64_t tNs = 0;
    bool deadman = false;          // F key / HOLD TO FOLLOW held
    bool intervention = false;     // manual drive/steer input since the last cycle
    bool stopped = false;          // no drive output and |v| small
    bool calibValid = false;       // ground projector ready and camera mount centred
    bool calibrated = false;       // drive calibration present (wheelbase_m, mps_per_pct)
    bool aiOk = false;
    bool cameraOk = false;
    bool vehicleOk = true;         // motor output present (not blocked by a hard inhibit)
    double perceptionAgeMs = 1e9;  // since the capture of the newest detection batch
    std::uint32_t lockedId = 0;    // 0 = no target
    bool targetConfirmed = false;  // the locked track exists and is CONFIRMED
    double targetAgeMs = 1e9;      // since the locked track was last measured
};

struct PolicyDecision {
    fusion::PolicyMode mode = fusion::PolicyMode::Manual;
    fusion::PolicyMode requested = fusion::PolicyMode::Manual;
    fusion::FollowState follow = fusion::FollowState::Idle;
    bool changed = false;            // mode changed in this cycle
    bool autonomy = false;           // PF: rc-pfc owns the vehicle (owner Autonomy, "pfc" heartbeat required)
    bool aeb = false;                // AEB active (SAFETY_STOP, PF)
    bool perceptionInhibit = false;  // "perception" forward inhibit (SAFETY_STOP, PF)
    bool driveAllowed = false;       // PF FOLLOWING: forward commands allowed
    bool gentleStop = false;         // PF WAITING: ramp the duty down
    double forwardCapPct = -1.0;     // < 0 = none
    const char* reason = "";
};

class PolicyEngine {
public:
    explicit PolicyEngine(PolicyConfig c = {}) : cfg_(c) {}
    // UI request (applied at the next step; the last request before a step wins).
    void request(fusion::PolicyMode m) { requested_ = m; }
    PolicyDecision step(const PolicyInputs& in);
    fusion::PolicyMode mode() const { return mode_; }
    fusion::PolicyMode requested() const { return requested_; }
    fusion::FollowState follow() const { return follow_; }
    void reset();
    const PolicyConfig& config() const { return cfg_; }
    // First failing PERSON_FOLLOW entry guard, or nullptr when PF may engage.
    const char* pfGuard(const PolicyInputs& in) const;

private:
    PolicyConfig cfg_;
    fusion::PolicyMode mode_ = fusion::PolicyMode::Manual;
    fusion::PolicyMode requested_ = fusion::PolicyMode::Manual;
    fusion::FollowState follow_ = fusion::FollowState::Idle;
};

}  // namespace rc::control
