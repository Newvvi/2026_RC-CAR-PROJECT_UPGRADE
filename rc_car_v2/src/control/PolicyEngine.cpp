#include "PolicyEngine.h"

namespace rc::control {

using fusion::FollowState;
using fusion::PolicyMode;

void PolicyEngine::reset() {
    mode_ = requested_ = PolicyMode::Manual;
    follow_ = FollowState::Idle;
}

const char* PolicyEngine::pfGuard(const PolicyInputs& in) const {
    if (!in.calibrated) return "PF: drive calibration missing (wheelbase_m, mps_per_pct)";
    if (!in.calibValid) return "PF: ground calibration invalid (centre the camera mount)";
    if (!in.cameraOk) return "PF: camera not OK";
    if (!in.aiOk) return "PF: AI not running";
    if (!in.vehicleOk) return "PF: drive blocked";
    if (!in.stopped) return "PF: stop the car first";
    if (in.lockedId == 0 || !in.targetConfirmed) return "PF: no target locked (T or click)";
    if (in.perceptionAgeMs > cfg_.perceptionStaleMs || in.targetAgeMs > cfg_.targetLostMs) return "PF: target not visible";
    if (!in.deadman) return "PF: hold F (HOLD TO FOLLOW) to start";
    return nullptr;
}

PolicyDecision PolicyEngine::step(const PolicyInputs& in) {
    PolicyDecision d;
    const PolicyMode before = mode_;
    const char* reason = "";

    // 1) leaving PERSON_FOLLOW: intervention, explicit request, faults
    if (mode_ == PolicyMode::PersonFollow) {
        if (in.intervention) {
            mode_ = requested_ = PolicyMode::Manual;
            reason = "manual input: PF ended";
        } else if (requested_ != PolicyMode::PersonFollow) {
            mode_ = requested_;
            reason = "PF ended by request";
        } else if (!in.aiOk || !in.cameraOk) {
            mode_ = requested_ = PolicyMode::SafetyStop;
            reason = !in.aiOk ? "AI fault: PF ended" : "camera fault: PF ended";
        } else if (!in.calibValid) {
            mode_ = requested_ = PolicyMode::SafetyStop;
            reason = "camera mount moved: PF ended";
        } else if (!in.vehicleOk) {
            mode_ = requested_ = PolicyMode::SafetyStop;
            reason = "drive blocked: PF ended";
        }
    }

    // 2) entering modes
    if (mode_ != PolicyMode::PersonFollow && requested_ != mode_) {
        if (requested_ == PolicyMode::PersonFollow) {
            if (in.intervention) {   // manual input cancels a pending PF request
                requested_ = mode_;
                reason = "PF request cancelled by manual input";
            } else if (const char* why = pfGuard(in)) {
                reason = why;    // stays pending
            } else {
                mode_ = PolicyMode::PersonFollow;
                reason = "PF engaged";
            }
        } else {
            mode_ = requested_;
            reason = mode_ == PolicyMode::SafetyStop ? "SAFETY_STOP" : "MANUAL";
        }
    }

    // 3) follow state inside PF
    const bool percFresh = in.perceptionAgeMs <= cfg_.perceptionStaleMs;
    if (mode_ == PolicyMode::PersonFollow) {
        const bool tgt = in.lockedId != 0 && in.targetConfirmed && in.targetAgeMs <= cfg_.targetLostMs;
        if (!in.deadman) {
            follow_ = FollowState::Idle;
            if (!*reason) reason = "deadman released";
        } else if (!percFresh) {
            follow_ = FollowState::Waiting;
            if (!*reason) reason = "perception stale: waiting";
        } else if (!tgt) {
            follow_ = FollowState::Waiting;
            if (!*reason) reason = in.lockedId == 0 ? "no target: press T" : "target lost: waiting";
        } else {
            follow_ = FollowState::Following;
            if (!*reason) reason = "following";
        }
    } else {
        follow_ = FollowState::Idle;
    }

    d.mode = mode_;
    d.requested = requested_;
    d.follow = follow_;
    d.changed = mode_ != before;
    d.autonomy = mode_ == PolicyMode::PersonFollow;
    d.aeb = mode_ != PolicyMode::Manual;
    d.perceptionInhibit = d.aeb && (!percFresh || !in.aiOk);
    d.driveAllowed = d.autonomy && follow_ == FollowState::Following;
    d.gentleStop = d.autonomy && follow_ == FollowState::Waiting;
    if (mode_ == PolicyMode::SafetyStop && !in.calibValid && cfg_.uncalibratedCapPct >= 0.0)
        d.forwardCapPct = cfg_.uncalibratedCapPct;
    if (!*reason && mode_ == PolicyMode::SafetyStop) reason = d.perceptionInhibit ? "perception stale: forward blocked" : "SAFETY_STOP";
    if (!*reason && mode_ == PolicyMode::Manual) reason = "MANUAL";
    d.reason = reason;
    return d;
}

}  // namespace rc::control
