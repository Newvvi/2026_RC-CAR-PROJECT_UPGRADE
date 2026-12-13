// Safety layer and PF controllers (ARCHITECTURE_V3 §10):
//  AEB: stopping distance at 0.5 / 1 / 2 m/s, TTC trigger, people outside the corridor ignored (walking in is not),
//       no trigger while standing without a forward request, TRUNCATED and fast-path triggers, hysteresis: Braking
//       while occupied (10 s), Hold until the forward key was released, a held key never restarts the car.
//  Vehicle: the AEB inhibit blocks forward only; reverse stays available.
//  Gap controller: output always within [0, cap] (fuzz incl. NaN), 0 at r_stop / invalid target, acceleration
//       limit, steering slowdown, anti-windup after 10 s of saturation.
//  Pure pursuit: [min, max], slew limit, direction, NaN. Shaper: NaN -> (0, centre), clamp, quantum.
#include "TestUtil.h"
#include "V3TestUtil.h"
#include "control/AebSupervisor.h"
#include "control/CommandShaper.h"
#include "control/GapController.h"
#include "control/PurePursuit.h"
#include "devices/Vehicle.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <random>
#include <thread>

namespace {

using rc::control::AebConfig;
using rc::control::AebInputs;
using rc::control::AebSupervisor;
using rc::fusion::AebState;
using rc::fusion::TrackOut;

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

TrackOut person(std::uint32_t id, float gx, float gy, float gvx = 0.f, float gvy = 0.f, float egoV = 0.f, float sigma = 0.05f) {
    TrackOut t;
    t.id = id;
    t.flags = rc::fusion::kTrkConfirmed | rc::fusion::kTrkFresh | rc::fusion::kTrkGround;
    t.gx = gx;
    t.gy = gy;
    t.gvx = gvx;
    t.gvy = gvy;
    t.range = std::hypot(gx, gy);
    t.rangeRate = (gx * (gvx - egoV) + gy * gvy) / t.range;
    t.ttc = t.rangeRate < -1e-3f ? t.range / -t.rangeRate : -1.f;
    t.sigmaRange = sigma;
    t.x1 = 200.f;
    t.x2 = 240.f;
    t.y1 = 100.f;
    t.y2 = 250.f;
    return t;
}

AebInputs inputs(std::int64_t t, const TrackOut* tracks, int n, float v, bool fwd, bool moving) {
    AebInputs in;
    in.tNs = t;
    in.tracks = tracks;
    in.count = n;
    in.ego.v = v;
    in.ego.sigmaV = 0.05f;
    in.calibValid = true;
    in.forwardRequested = fwd;
    in.movingForward = moving;
    return in;
}

class FakeOutput : public rc::DriveOutput {
public:
    std::atomic<double> speed{999}, steer{999};   // written by the vehicle watchdog thread too
    void setSpeed(double p) override { speed = p; }
    void setSteering(double a) override { steer = a; }
};

}  // namespace

int main() {
    // ---------------------------------------------------------------- AEB trigger geometry
    {
        AebSupervisor aeb;
        CHECK_NEAR(aeb.stoppingDistance(1.0f, 0.1f), 1.2 * 0.2 + 1.44 / 3.0 + 0.3, 1e-5);
        CHECK(aeb.stoppingDistance(kNaN, kNaN) > aeb.config().margin);   // unknown speed: assume sigma 1
        for (const float v : {0.5f, 1.0f, 2.0f}) {
            const float d = aeb.stoppingDistance(v, 0.05f);
            for (const float off : {-0.1f, 0.25f}) {
                AebSupervisor a;
                a.setEnabled(true);
                const TrackOut t = person(1, d + off, 0.0f);   // standing person, ego closing at v
                TrackOut tc = t;
                tc.rangeRate = 0.f;   // range trigger only (TTC tested below)
                tc.ttc = -1.f;
                const auto dec = a.step(inputs(1, &tc, 1, v, true, true));
                const bool inside = off < 0.f;
                CHECK(dec.triggered == inside);
                CHECK(dec.inhibit == inside);
                if (inside) CHECK_EQ_STR(dec.reason, "range");
            }
            std::printf("  d_stop(v=%.1f) = %.2f m\n", v, d);
        }
        // TTC: far beyond d_stop but closing fast
        {
            AebSupervisor a;
            a.setEnabled(true);
            const TrackOut t = person(2, 3.0f, 0.0f, -2.5f, 0.f, 1.0f);   // closing 3.5 m/s, TTC 0.86 s
            const auto dec = a.step(inputs(1, &t, 1, 1.0f, true, true));   // d_stop 0.92 m: range alone would not trigger
            CHECK(dec.triggered);
            CHECK_EQ_STR(dec.reason, "ttc");
        }
        // outside the corridor: ignored; walking into it: triggers
        {
            AebSupervisor a;
            a.setEnabled(true);
            const TrackOut side = person(3, 0.8f, 0.6f, 0.f, 0.f, 0.5f);
            CHECK(!a.step(inputs(1, &side, 1, 0.5f, true, true)).triggered);
            const TrackOut walkingIn = person(4, 1.0f, 0.6f, 0.f, -0.8f, 1.2f);   // y + vy * ttc ~ 0
            CHECK(a.step(inputs(2, &walkingIn, 1, 1.2f, true, true)).triggered);
            TrackOut behind = person(5, -0.5f, 0.0f);
            CHECK(!AebSupervisor().inCorridor(behind));
            TrackOut far = person(6, 6.0f, 0.0f);
            CHECK(!AebSupervisor().inCorridor(far));
        }
        // standing still and no forward request: occupied but no trigger; tentative/stale/uncalibrated ignored
        {
            AebSupervisor a;
            a.setEnabled(true);
            const TrackOut t = person(7, 0.3f, 0.0f);   // inside d_stop even at v = 0 (margin 0.3 m)
            const auto pre = a.step(inputs(1, &t, 1, 0.0f, false, false));
            CHECK(!pre.triggered && pre.inhibit && pre.state == AebState::Armed);   // blocked before anyone asks
            CHECK_EQ_STR(pre.reason, "range");
            CHECK(a.step(inputs(2, &t, 1, 0.0f, true, false)).triggered);   // asked to move: trigger
            AebSupervisor b;
            b.setEnabled(true);
            TrackOut tent = t;
            tent.flags = rc::fusion::kTrkFresh | rc::fusion::kTrkGround;
            CHECK(!b.step(inputs(1, &tent, 1, 0.5f, true, true)).triggered);
            TrackOut stale = t;
            stale.flags = rc::fusion::kTrkConfirmed | rc::fusion::kTrkGround;
            CHECK(!b.step(inputs(2, &stale, 1, 0.5f, true, true)).triggered);
            AebInputs nocal = inputs(3, &t, 1, 0.5f, true, true);
            nocal.calibValid = false;
            CHECK(!b.step(nocal).triggered);
            // TRUNCATED in the central band: image-only trigger, works without calibration
            TrackOut trunc;
            trunc.id = 8;
            trunc.flags = rc::fusion::kTrkFresh | rc::fusion::kTrkTruncated;
            trunc.x1 = 180.f;
            trunc.x2 = 300.f;
            rc::ai::DetBatch frame;
            frame.frameW = 448;
            frame.frameH = 336;
            nocal = inputs(4, &trunc, 1, 0.3f, true, true);
            nocal.calibValid = false;
            nocal.latest = &frame;
            const auto dec = b.step(nocal);
            CHECK(dec.triggered);
            CHECK_EQ_STR(dec.reason, "truncated");
            AebSupervisor c;
            c.setEnabled(true);
            trunc.x1 = 5.f;   // at the image edge: not in front
            trunc.x2 = 60.f;
            nocal.tNs = 5;
            CHECK(!c.step(nocal).triggered);
        }
        // reversing away from someone in front: no event (forward stays blocked); null tracks with a count: no crash
        {
            const TrackOut t = person(10, 0.3f, 0.0f);
            AebSupervisor rev;
            rev.setEnabled(true);
            const auto r = rev.step(inputs(1, &t, 1, -0.5f, false, false));
            CHECK(!r.triggered && r.state == AebState::Armed && r.inhibit);
            CHECK(!rev.step(inputs(2, nullptr, 3, 0.5f, true, true)).triggered);
            const auto held = rev.step(inputs(100'000'000, nullptr, 0, 0.0f, false, false));
            CHECK(held.inhibit && held.state == AebState::Armed);       // gone for 0.1 s: still held
            CHECK_EQ_STR(held.reason, "range");
            const auto clear = rev.step(inputs(300'000'000, nullptr, 0, 0.0f, false, false));
            CHECK(!clear.inhibit && clear.state == AebState::Armed);   // nobody there for 0.3 s: nothing blocked
        }
        // a detection flickering at the corridor edge (every other 20 ms cycle) blocks forward without toggling
        {
            const TrackOut t = person(11, 0.3f, 0.0f);
            AebSupervisor fl;
            fl.setEnabled(true);
            int toggles = 0;
            bool last = false;
            for (int k = 0; k < 50; ++k) {
                const bool seen = k % 2 == 0;
                const auto dec = fl.step(inputs(1 + k * 20'000'000LL, seen ? &t : nullptr, seen ? 1 : 0, 0.0f, false, false));
                if (k > 0 && dec.inhibit != last) ++toggles;
                last = dec.inhibit;
            }
            CHECK(last && toggles == 0);
        }
        // fast path: a confident detection within 1 m before any track is confirmed
        {
            const test::PinholeCam cam;
            const rc::ai::GroundProjector proj = cam.projector();
            double u = 0, v = 0;
            cam.project(0.98, 0.05, u, v);
            rc::ai::DetBatch b;
            b.frameW = 448;
            b.frameH = 336;
            b.tCaptureNs = 1'000'000'000;
            b.count = 1;
            b.dets[0] = {static_cast<float>(u) - 30.f, static_cast<float>(v) - 150.f, static_cast<float>(u) + 30.f,
                         static_cast<float>(v), 0.6f, 0};
            AebSupervisor a;
            a.setEnabled(true);
            AebInputs in = inputs(1'000'000'000 + 50'000'000, nullptr, 0, 0.4f, true, true);
            in.latest = &b;
            in.projector = &proj;
            auto dec = a.step(in);
            CHECK(dec.triggered);
            CHECK_EQ_STR(dec.reason, "fast");
            AebSupervisor weak;
            weak.setEnabled(true);
            b.dets[0].score = 0.30f;   // below opThr + 0.1
            CHECK(!weak.step(in).triggered);
            b.dets[0].score = 0.6f;
            in.tNs += 400'000'000;     // older than 300 ms
            CHECK(!weak.step(in).triggered);
        }
    }

    // ---------------------------------------------------------------- AEB hysteresis and the forward key
    {
        AebSupervisor a;
        CHECK(a.step(inputs(0, nullptr, 0, 0.f, true, true)).state == AebState::Off);   // disabled
        a.setEnabled(true);
        const TrackOut t = person(9, 0.35f, 0.0f);   // stays inside d_stop after the car has stopped
        const std::int64_t dt = 20'000'000;
        std::int64_t now = 1'000'000'000;
        auto dec = a.step(inputs(now, &t, 1, 0.5f, true, true));
        CHECK(dec.state == AebState::Braking && dec.inhibit);
        // the person stays 10 s while the key is held: Braking all the time
        bool always = true;
        for (int k = 0; k < 500; ++k) {
            now += dt;
            dec = a.step(inputs(now, &t, 1, 0.0f, true, false));
            always = always && dec.state == AebState::Braking && dec.inhibit;
        }
        CHECK(always);
        // the person leaves; key still held: Braking for 1 s, then Hold (still inhibited, no restart)
        int brakingAfterClear = 0;
        for (int k = 0; k < 150; ++k) {
            now += dt;
            dec = a.step(inputs(now, nullptr, 0, 0.0f, true, false));
            if (dec.state == AebState::Braking) ++brakingAfterClear;
        }
        CHECK(brakingAfterClear >= 49 && brakingAfterClear <= 51);   // 1 s at 50 Hz
        CHECK(dec.state == AebState::Hold && dec.inhibit);
        // release the key: Armed, inhibit off; the next press drives
        now += dt;
        dec = a.step(inputs(now, nullptr, 0, 0.0f, false, false));
        now += dt;
        dec = a.step(inputs(now, nullptr, 0, 0.0f, false, false));
        CHECK(dec.state == AebState::Armed && !dec.inhibit);
        now += dt;
        dec = a.step(inputs(now, nullptr, 0, 0.0f, true, false));
        CHECK(dec.state == AebState::Armed && !dec.inhibit);
        a.setEnabled(false);
        CHECK(a.step(inputs(now + dt, &t, 1, 0.5f, true, true)).state == AebState::Off);
    }

    // ---------------------------------------------------------------- vehicle: forward-only inhibit
    {
        FakeOutput out;
        rc::VehicleConfig vc;
        vc.leaseMs = 5000;   // nothing here is about timing
        vc.heartbeatTimeoutMs = 5000;
        rc::VehicleController v(out, vc);
        v.start();
        v.heartbeat();
        v.setForwardInhibit("aeb", true, "AEB range");
        CHECK(!v.drive(+1));
        CHECK_NEAR(out.speed.load(), 0.0, 1e-9);
        CHECK(v.drive(-1));   // reversing away stays possible
        CHECK(out.speed.load() < 0.0);
        CHECK(v.state().forwardBlocked);
        v.stop();
        v.setForwardInhibit("aeb", false);
        CHECK(v.drive(+1));
        CHECK(out.speed.load() > 0.0);
        v.setForwardInhibit("aeb", true, "AEB ttc");   // forward motion in progress is cut at once
        CHECK_NEAR(out.speed.load(), 0.0, 1e-9);
        v.shutdown();
    }

    // ---------------------------------------------------------------- gap controller
    {
        rc::control::GapConfig gc;   // follow 1.5 m, stop 0.8 m, cap 35 %, min 10 %
        rc::control::GapController g(gc);
        std::mt19937 rng(3);
        std::uniform_real_distribution<double> r(-2.0, 12.0), rr(-5.0, 5.0), sf(-0.5, 1.5), dtd(-0.1, 0.6);
        int violations = 0;
        for (int k = 0; k < 20000; ++k) {
            double range = r(rng), rate = rr(rng), dt = dtd(rng), s = sf(rng);
            if (k % 97 == 0) range = std::numeric_limits<double>::quiet_NaN();
            if (k % 89 == 0) rate = std::numeric_limits<double>::infinity();
            if (k % 83 == 0) dt = std::numeric_limits<double>::quiet_NaN();
            if (k % 79 == 0) s = std::numeric_limits<double>::quiet_NaN();
            const double out = g.step(range, rate, dt, k % 7 != 0, s);
            if (!(out >= 0.0 && out <= gc.capPct)) ++violations;
        }
        CHECK(violations == 0);
        g.reset();
        CHECK_NEAR(g.step(0.8, 0.0, 0.02, true), 0.0, 1e-12);    // at r_stop
        CHECK_NEAR(g.step(0.5, -1.0, 0.02, true), 0.0, 1e-12);   // closer
        CHECK_NEAR(g.step(5.0, 0.0, 0.02, false), 0.0, 1e-12);   // target lost / perception stale (invalid)
        // from standstill: the deadband jump, then at most accelPctPerS
        g.reset();
        double prev = 0.0, first = -1.0, worstRise = 0.0;
        for (int k = 0; k < 100; ++k) {
            const double o = g.step(4.0, 0.0, 0.02, true);
            if (first < 0.0 && o > 0.0) first = o;
            if (prev > 0.0) worstRise = std::max(worstRise, (o - prev) / 0.02);
            prev = o;
        }
        CHECK(first >= gc.minPct - 1e-9 && first <= gc.minPct + gc.accelPctPerS * 0.02 + 1e-9);
        CHECK(worstRise <= gc.accelPctPerS + 1e-6);
        CHECK_NEAR(prev, gc.capPct, 1e-9);   // far away: full (capped) speed
        CHECK_NEAR(g.step(4.0, 0.0, 0.02, true, 1.0), gc.capPct * (1.0 - gc.steerSlowdown), 1e-9);   // full lock
        CHECK_NEAR(g.step(1.0, -0.5, 0.02, true), 0.0, 1e-12);   // decreases are immediate
        // anti-windup: saturated for 10 s with the integrator on, then the target stops 0.3 m inside follow distance
        rc::control::GapConfig wi = gc;
        wi.ki = 2.0;
        rc::control::GapController w(wi);
        for (int k = 0; k < 500; ++k) w.step(8.0, 0.0, 0.02, true);
        CHECK(std::abs(w.integral()) <= wi.iMax / wi.ki + 1e-9);
        double t0 = -1.0;
        for (int k = 0; k < 50; ++k) {
            if (w.step(1.2, 0.0, 0.02, true) == 0.0 && t0 < 0.0) t0 = k * 0.02;
        }
        std::printf("  anti-windup: output 0 after %.2f s (integral %.2f)\n", t0, w.integral());
        CHECK(t0 >= 0.0 && t0 <= 0.1);
    }

    // ---------------------------------------------------------------- pure pursuit and shaper
    {
        rc::control::PurePursuitConfig pc;
        pc.wheelbase = 0.15;
        rc::control::PurePursuit p(pc);
        std::mt19937 rng(9);
        std::uniform_real_distribution<double> x(-3.0, 6.0), y(-4.0, 4.0);
        int violations = 0, slew = 0;
        double prev = p.angle();
        for (int k = 0; k < 5000; ++k) {
            double tx = x(rng), ty = y(rng);
            if (k % 101 == 0) tx = std::numeric_limits<double>::quiet_NaN();
            const double a = p.step(tx, ty, 0.02, k % 13 != 0);
            if (!(a >= pc.minDeg && a <= pc.maxDeg)) ++violations;
            if (std::abs(a - prev) > pc.slewDegPerS * 0.02 + 1e-9) ++slew;
            prev = a;
            const double f = p.steerFraction();
            if (!(f >= 0.0 && f <= 1.0)) ++violations;
        }
        CHECK(violations == 0);
        CHECK(slew == 0);
        CHECK(p.target(2.0, 0.5) > pc.center);    // y + = right, curvature + = right: angle above the centre
        CHECK(p.target(2.0, -0.5) < pc.center);
        CHECK_NEAR(p.target(2.0, 0.0), pc.center, 1e-9);
        p.reset(std::numeric_limits<double>::quiet_NaN());
        CHECK_NEAR(p.angle(), pc.center, 1e-12);
        p.reset(-200.0);
        CHECK_NEAR(p.angle(), pc.minDeg, 1e-12);
        for (int k = 0; k < 100; ++k) p.step(0.0, 0.0, 0.02, false);   // invalid: back to the centre
        CHECK_NEAR(p.angle(), pc.center, 1e-9);

        rc::control::CommandShaper sh;
        bool sanitized = false;
        auto c = sh.shape({std::numeric_limits<double>::quiet_NaN(), -60.0}, &sanitized);
        CHECK(sanitized && c.pct == 0.0 && c.steerDeg == sh.config().steerCenter);
        c = sh.shape({20.0, std::numeric_limits<double>::infinity()}, &sanitized);
        CHECK(sanitized && c.pct == 0.0);
        c = sh.shape({80.0, -10.0}, &sanitized);
        CHECK(!sanitized && c.pct == sh.config().speedCapPct && c.steerDeg == sh.config().steerMax);
        c = sh.shape({-15.0, -120.0});
        CHECK(c.pct == 0.0 && c.steerDeg == sh.config().steerMin);   // autonomy never reverses
        c = sh.shape({12.26, -75.0});
        CHECK_NEAR(c.pct, 12.5, 1e-12);                              // 0.5 % quantum
    }
    return test::finish("test_controller_safety");
}
