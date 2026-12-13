// Policy state machine (ARCHITECTURE_V3 §10): PERSON_FOLLOW entry guards in order (stopped, calibration, mount,
// camera/AI, target, deadman), exits (manual input -> MANUAL, AI/camera fault or mount moved -> SAFETY_STOP),
// follow states (deadman released -> IDLE, perception stale / target lost -> WAITING), a transition table, and a
// random sequence that checks the invariants on every step.
#include "TestUtil.h"
#include "control/PolicyEngine.h"

#include <cstring>
#include <random>

namespace {

using rc::control::PolicyDecision;
using rc::control::PolicyEngine;
using rc::control::PolicyInputs;
using rc::fusion::FollowState;
using rc::fusion::PolicyMode;

PolicyInputs ready() {   // every PF guard satisfied
    PolicyInputs in;
    in.tNs = 1;
    in.deadman = true;
    in.stopped = true;
    in.calibValid = true;
    in.calibrated = true;
    in.aiOk = true;
    in.cameraOk = true;
    in.vehicleOk = true;
    in.perceptionAgeMs = 80;
    in.lockedId = 7;
    in.targetConfirmed = true;
    in.targetAgeMs = 80;
    return in;
}

bool startsWith(const char* s, const char* prefix) { return s && std::strncmp(s, prefix, std::strlen(prefix)) == 0; }

PolicyEngine inPf() {
    PolicyEngine p;
    p.request(PolicyMode::PersonFollow);
    p.step(ready());
    return p;
}

}  // namespace

int main() {
    // defaults and SAFETY_STOP outputs
    {
        PolicyEngine p;
        PolicyDecision d = p.step(ready());
        CHECK(d.mode == PolicyMode::Manual && !d.aeb && !d.autonomy && !d.perceptionInhibit && d.forwardCapPct < 0);
        p.request(PolicyMode::SafetyStop);
        d = p.step(ready());
        CHECK(d.mode == PolicyMode::SafetyStop && d.changed && d.aeb && !d.autonomy && !d.perceptionInhibit);
        PolicyInputs stale = ready();
        stale.perceptionAgeMs = 400;
        d = p.step(stale);
        CHECK(d.perceptionInhibit && !d.changed);
        PolicyInputs noAi = ready();
        noAi.aiOk = false;
        CHECK(p.step(noAi).perceptionInhibit);
        PolicyInputs moved = ready();
        moved.calibValid = false;
        d = p.step(moved);
        CHECK_NEAR(d.forwardCapPct, 30.0, 1e-9);   // no ground calibration: forward capped
        CHECK(p.step(ready()).forwardCapPct < 0);
    }

    // PERSON_FOLLOW entry guards, in order; a refused request stays pending with the reason
    {
        struct Guard {
            void (*breakIt)(PolicyInputs&);
            const char* reason;
        };
        const Guard guards[] = {
            {[](PolicyInputs& i) { i.calibrated = false; }, "PF: drive calibration"},
            {[](PolicyInputs& i) { i.calibValid = false; }, "PF: ground calibration invalid"},
            {[](PolicyInputs& i) { i.cameraOk = false; }, "PF: camera not OK"},
            {[](PolicyInputs& i) { i.aiOk = false; }, "PF: AI not running"},
            {[](PolicyInputs& i) { i.vehicleOk = false; }, "PF: drive blocked"},
            {[](PolicyInputs& i) { i.stopped = false; }, "PF: stop the car first"},
            {[](PolicyInputs& i) { i.lockedId = 0; }, "PF: no target locked"},
            {[](PolicyInputs& i) { i.targetConfirmed = false; }, "PF: no target locked"},
            {[](PolicyInputs& i) { i.perceptionAgeMs = 500; }, "PF: target not visible"},
            {[](PolicyInputs& i) { i.targetAgeMs = 900; }, "PF: target not visible"},
            {[](PolicyInputs& i) { i.deadman = false; }, "PF: hold F"},
        };
        for (const Guard& g : guards) {
            PolicyEngine p;
            p.request(PolicyMode::PersonFollow);
            PolicyInputs in = ready();
            g.breakIt(in);
            const PolicyDecision d = p.step(in);
            CHECK(d.mode == PolicyMode::Manual && d.requested == PolicyMode::PersonFollow && !d.autonomy);
            if (!startsWith(d.reason, g.reason)) std::printf("  guard reason '%s' (want '%s')\n", d.reason ? d.reason : "(null)", g.reason);
            CHECK(startsWith(d.reason, g.reason));
            const PolicyDecision ok = p.step(ready());   // fixed: engages
            CHECK(ok.mode == PolicyMode::PersonFollow && ok.changed && ok.follow == FollowState::Following);
            CHECK(ok.autonomy && ok.aeb && ok.driveAllowed && !ok.gentleStop);
        }
        // the first failing guard is reported (stopped is checked before the target)
        PolicyEngine p;
        p.request(PolicyMode::PersonFollow);
        PolicyInputs in = ready();
        in.stopped = false;
        in.lockedId = 0;
        CHECK(startsWith(p.step(in).reason, "PF: stop the car first"));
        // manual input cancels a pending PF request
        in = ready();
        in.deadman = false;
        p.step(in);
        CHECK(p.requested() == PolicyMode::PersonFollow);
        in.intervention = true;
        const PolicyDecision d = p.step(in);
        CHECK(d.requested == PolicyMode::Manual && d.mode == PolicyMode::Manual);
    }

    // follow states inside PF
    {
        PolicyEngine p = inPf();
        PolicyInputs in = ready();
        in.deadman = false;
        PolicyDecision d = p.step(in);
        CHECK(d.mode == PolicyMode::PersonFollow && d.follow == FollowState::Idle && !d.driveAllowed && !d.gentleStop);
        in.deadman = true;
        CHECK(p.step(in).follow == FollowState::Following);
        in.perceptionAgeMs = 350;
        d = p.step(in);
        CHECK(d.follow == FollowState::Waiting && d.gentleStop && !d.driveAllowed && d.perceptionInhibit);
        in = ready();
        in.targetAgeMs = 600;
        d = p.step(in);
        CHECK(d.follow == FollowState::Waiting && d.gentleStop && startsWith(d.reason, "target lost"));
        in = ready();
        in.lockedId = 0;
        d = p.step(in);
        CHECK(d.follow == FollowState::Waiting && startsWith(d.reason, "no target"));
        in = ready();
        in.stopped = false;   // moving is fine once engaged
        CHECK(p.step(in).follow == FollowState::Following);
    }

    // exits: table of (event) -> mode after one step from PF
    {
        struct Exit {
            void (*apply)(PolicyInputs&, PolicyEngine&);
            PolicyMode mode;
            const char* reason;
        };
        const Exit exits[] = {
            {[](PolicyInputs& i, PolicyEngine&) { i.intervention = true; }, PolicyMode::Manual, "manual input"},
            {[](PolicyInputs& i, PolicyEngine&) { i.aiOk = false; }, PolicyMode::SafetyStop, "AI fault"},
            {[](PolicyInputs& i, PolicyEngine&) { i.cameraOk = false; }, PolicyMode::SafetyStop, "camera fault"},
            {[](PolicyInputs& i, PolicyEngine&) { i.calibValid = false; }, PolicyMode::SafetyStop, "camera mount moved"},
            {[](PolicyInputs& i, PolicyEngine&) { i.vehicleOk = false; }, PolicyMode::SafetyStop, "drive blocked"},
            {[](PolicyInputs&, PolicyEngine& p) { p.request(PolicyMode::SafetyStop); }, PolicyMode::SafetyStop, "PF ended by request"},
            {[](PolicyInputs&, PolicyEngine& p) { p.request(PolicyMode::Manual); }, PolicyMode::Manual, "PF ended by request"},
            {[](PolicyInputs& i, PolicyEngine&) { i.intervention = true; i.aiOk = false; }, PolicyMode::Manual, "manual input"},
        };
        for (const Exit& e : exits) {
            PolicyEngine p = inPf();
            PolicyInputs in = ready();
            e.apply(in, p);
            const PolicyDecision d = p.step(in);
            CHECK(d.mode == e.mode && d.changed && !d.autonomy && !d.driveAllowed);
            CHECK(d.requested == e.mode);   // no PF re-entry without a new request
            CHECK(startsWith(d.reason, e.reason));
            CHECK(p.step(ready()).mode == e.mode);   // stays out of PF
        }
        // the camera mount moved: SAFETY_STOP with the forward cap until it is centred again
        PolicyEngine p = inPf();
        PolicyInputs in = ready();
        in.calibValid = false;
        CHECK_NEAR(p.step(in).forwardCapPct, 30.0, 1e-9);
    }

    // thresholds at their boundaries (perception 300 ms, target 500 ms)
    {
        PolicyEngine p = inPf();
        PolicyInputs in = ready();
        in.perceptionAgeMs = 300;
        CHECK(p.step(in).follow == FollowState::Following);
        in.perceptionAgeMs = 301;
        CHECK(p.step(in).follow == FollowState::Waiting);
        in = ready();
        in.targetAgeMs = 500;
        CHECK(p.step(in).follow == FollowState::Following);
        in.targetAgeMs = 501;
        CHECK(p.step(in).follow == FollowState::Waiting);
    }

    // fast alternating requests, one step each: the guards are evaluated every time
    {
        PolicyEngine p, q;
        PolicyInputs moving = ready();
        moving.stopped = false;
        bool neverPf = true, eachTakes = true, eachTakesReady = true;
        for (int k = 0; k < 300; ++k) {
            const auto m = static_cast<PolicyMode>(k % 3);   // MANUAL, SAFETY_STOP, PERSON_FOLLOW, ...
            p.request(m);
            const PolicyDecision d = p.step(moving);       // never stopped: PF must never engage
            neverPf = neverPf && d.mode != PolicyMode::PersonFollow;
            if (m != PolicyMode::PersonFollow) eachTakes = eachTakes && d.mode == m;
            q.request(m);
            eachTakesReady = eachTakesReady && q.step(ready()).mode == m;   // every guard met
        }
        CHECK(neverPf);
        CHECK(eachTakes);
        CHECK(eachTakesReady);
    }

    // rapid requests: the last one before a step wins; random sequence with invariants
    {
        PolicyEngine p;
        p.request(PolicyMode::PersonFollow);
        p.request(PolicyMode::SafetyStop);
        p.request(PolicyMode::Manual);
        CHECK(p.step(ready()).mode == PolicyMode::Manual);

        std::mt19937 rng(42);
        std::uniform_int_distribution<int> coin(0, 9), req(0, 2);
        int violations = 0, entries = 0;
        PolicyEngine q;
        for (int k = 0; k < 50000; ++k) {
            if (coin(rng) == 0) q.request(static_cast<PolicyMode>(req(rng)));
            PolicyInputs in = ready();
            in.deadman = coin(rng) < 8;
            in.intervention = coin(rng) == 0;
            in.stopped = coin(rng) < 5;
            in.calibValid = coin(rng) != 0;
            in.calibrated = coin(rng) != 0;
            in.aiOk = coin(rng) != 0;
            in.cameraOk = coin(rng) != 0;
            in.vehicleOk = coin(rng) != 0;
            in.perceptionAgeMs = coin(rng) == 0 ? 500 : 80;
            in.lockedId = coin(rng) == 0 ? 0 : 7;
            in.targetConfirmed = coin(rng) != 0;
            in.targetAgeMs = coin(rng) == 0 ? 800 : 80;
            const PolicyMode before = q.mode();
            const PolicyDecision d = q.step(in);
            const bool pf = d.mode == PolicyMode::PersonFollow;
            if (d.autonomy != pf) ++violations;
            if (d.aeb != (d.mode != PolicyMode::Manual)) ++violations;
            if (pf && before != PolicyMode::PersonFollow) {   // entry only with every guard met
                ++entries;
                if (q.pfGuard(in) != nullptr || in.intervention) ++violations;
            }
            if (pf && (in.intervention || !in.aiOk || !in.cameraOk || !in.calibValid || !in.vehicleOk)) ++violations;
            if (d.driveAllowed && !(pf && in.deadman && in.perceptionAgeMs <= 300 && in.lockedId && in.targetConfirmed &&
                                    in.targetAgeMs <= 500))
                ++violations;
            if (d.driveAllowed && d.gentleStop) ++violations;
            if (d.forwardCapPct >= 0 && !(d.mode == PolicyMode::SafetyStop && !in.calibValid)) ++violations;
            if (!d.reason) ++violations;
        }
        std::printf("  random sequence: %d PF entries, %d violations\n", entries, violations);
        CHECK(entries > 10);
        CHECK(violations == 0);
        q.reset();
        CHECK(q.mode() == PolicyMode::Manual && q.requested() == PolicyMode::Manual && q.follow() == FollowState::Idle);
    }
    return test::finish("test_policy_modes");
}
