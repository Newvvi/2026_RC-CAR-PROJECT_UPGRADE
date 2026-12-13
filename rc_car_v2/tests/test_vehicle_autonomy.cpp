// VehicleController V3 additions (ARCHITECTURE_V3 §6.3, §10): driveAt lease, required "pfc" heartbeat, owner
// arbitration (stop is always allowed), forward inhibit and caps, mixed with the V2 API that test_vehicle covers
// (that test stays unchanged), and a 1 s concurrent run of every entry point (no deadlock, cap never exceeded).
#include "TestUtil.h"
#include "devices/Vehicle.h"

#include <atomic>
#include <chrono>
#include <limits>
#include <random>
#include <thread>

namespace {

using rc::CmdOwner;

class FakeOutput : public rc::DriveOutput {
public:
    std::atomic<double> speed{999}, steer{999};
    std::atomic<double> maxSpeed{-1e9};
    std::atomic<int> nonFinite{0};
    void setSpeed(double p) override {   // serialised by the controller mutex
        speed = p;
        if (!std::isfinite(p)) ++nonFinite;
        if (p > maxSpeed.load()) maxSpeed = p;
    }
    void setSteering(double a) override {
        steer = a;
        if (!std::isfinite(a)) ++nonFinite;
    }
};

void sleepMs(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

// Polls until the output speed is `want` or timeoutMs passes (timing margins stay wide under ctest -j4).
void waitSpeed(const FakeOutput& o, double want, int timeoutMs) {
    const auto t0 = std::chrono::steady_clock::now();
    while (std::abs(o.speed.load() - want) > 1e-9 && std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(timeoutMs))
        sleepMs(10);
}

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

}  // namespace

int main() {
    FakeOutput out;
    rc::VehicleConfig cfg;
    cfg.leaseMs = 3000;   // the lease itself is tested on its own controller below
    cfg.heartbeatTimeoutMs = 1000;
    rc::VehicleController v(out, cfg);
    v.start();

    // ---- owner arbitration
    CHECK(v.owner() == CmdOwner::Manual);
    CHECK(!v.driveAt(20.0, CmdOwner::Autonomy));   // not the owner
    CHECK_NEAR(out.speed.load(), 0.0, 1e-9);
    CHECK(v.drive(+1));
    CHECK_NEAR(out.speed.load(), cfg.speedSetting, 1e-9);
    CHECK(v.setOwner(CmdOwner::Autonomy, "PF engaged"));   // a change of owner stops the car
    CHECK_NEAR(out.speed.load(), 0.0, 1e-9);
    CHECK(!v.setOwner(CmdOwner::Autonomy));
    CHECK(v.state().owner == CmdOwner::Autonomy);
    CHECK(!v.drive(+1));                                    // V2 drive API is Manual-only
    v.steerTo(-60.0);                                       // V2 steering API is Manual-only
    CHECK_NEAR(out.steer.load(), cfg.steerCenter, 1e-9);

    CHECK(v.driveAt(20.0, CmdOwner::Autonomy));
    CHECK_NEAR(out.speed.load(), 20.0, 1e-9);
    CHECK(!v.driveAt(35.0, CmdOwner::Manual));              // the other owner is ignored ...
    CHECK_NEAR(out.speed.load(), 20.0, 1e-9);               // ... and does not disturb the owner's command
    CHECK(!v.driveAt(-10.0, CmdOwner::Autonomy));           // autonomy never reverses: refused and stopped
    CHECK_NEAR(out.speed.load(), 0.0, 1e-9);
    CHECK(v.driveAt(20.0, CmdOwner::Autonomy));
    CHECK(!v.driveAt(kNaN, CmdOwner::Autonomy));            // NaN: refused and stopped
    CHECK_NEAR(out.speed.load(), 0.0, 1e-9);
    CHECK(v.steerAt(-60.0, CmdOwner::Autonomy));
    CHECK_NEAR(out.steer.load(), -60.0, 1e-9);
    CHECK(v.steerAt(-10.0, CmdOwner::Autonomy));            // clamped
    CHECK_NEAR(out.steer.load(), cfg.steerMax, 1e-9);
    CHECK(!v.steerAt(-70.0, CmdOwner::Manual));
    CHECK(!v.steerAt(kNaN, CmdOwner::Autonomy));
    CHECK_NEAR(out.steer.load(), cfg.steerMax, 1e-9);

    // stop is always allowed, whoever owns the car; the V2 speed setting does not touch an autonomy command
    CHECK(v.driveAt(20.0, CmdOwner::Autonomy));
    v.stop();
    CHECK_NEAR(out.speed.load(), 0.0, 1e-9);
    CHECK(v.driveAt(20.0, CmdOwner::Autonomy));
    v.emergencyStop("test e-stop");
    CHECK_NEAR(out.speed.load(), 0.0, 1e-9);
    CHECK(v.driveAt(20.0, CmdOwner::Autonomy));
    v.changeSpeedSetting(+10.0);
    CHECK_NEAR(out.speed.load(), 20.0, 1e-9);

    v.stop();

    // ---- lease (own controller, 1 s): refreshed at 20 Hz it keeps going past the lease; without refresh it stops
    {
        FakeOutput ol;
        rc::VehicleConfig cl;
        cl.leaseMs = 1000;
        rc::VehicleController l(ol, cl);
        l.start();
        CHECK(l.setOwner(CmdOwner::Autonomy));
        CHECK(l.driveAt(20.0, CmdOwner::Autonomy));
        for (int i = 0; i < 30; ++i) {   // 1.5 s, longer than the lease
            sleepMs(50);
            CHECK_NEAR(ol.speed.load(), 20.0, 1e-9);
            CHECK(l.driveAt(20.0, CmdOwner::Autonomy));
        }
        CHECK(l.state().leaseRemainingMs > 0);
        const auto tLast = std::chrono::steady_clock::now();
        CHECK(l.driveAt(20.0, CmdOwner::Autonomy));
        waitSpeed(ol, 0.0, 3000);
        const double after = std::chrono::duration<double>(std::chrono::steady_clock::now() - tLast).count();
        std::printf("  lease: stopped %.2f s after the last refresh (lease 1.00 s)\n", after);
        CHECK_NEAR(ol.speed.load(), 0.0, 1e-9);
        CHECK(after >= 0.95);   // never before the lease ends
        l.shutdown();
    }

    // ---- forward caps (smallest wins) and forward inhibits (reverse is not an autonomy concern here)
    v.setForwardCap("policy", 15.0);
    CHECK(v.driveAt(30.0, CmdOwner::Autonomy));
    CHECK_NEAR(out.speed.load(), 15.0, 1e-9);
    v.setForwardCap("calib", 10.0);                          // applies at once
    CHECK_NEAR(out.speed.load(), 10.0, 1e-9);
    CHECK_NEAR(v.state().forwardCap, 10.0, 1e-9);
    v.setForwardCap("calib", -1.0);
    CHECK(v.driveAt(30.0, CmdOwner::Autonomy));
    CHECK_NEAR(out.speed.load(), 15.0, 1e-9);
    v.setForwardCap("policy", kNaN);                         // NaN removes too
    CHECK(v.state().forwardCap < 0.0);
    CHECK(v.driveAt(30.0, CmdOwner::Autonomy));
    CHECK_NEAR(out.speed.load(), 30.0, 1e-9);
    v.setForwardInhibit("aeb", true, "AEB range");
    CHECK_NEAR(out.speed.load(), 0.0, 1e-9);
    CHECK(v.state().forwardBlocked);
    CHECK_EQ_STR(v.state().forwardReason, "AEB range");
    CHECK(!v.driveAt(20.0, CmdOwner::Autonomy));
    CHECK(v.driveAt(0.0, CmdOwner::Autonomy));               // holding still is fine
    v.setForwardInhibit("perception", true, "perception stale");
    v.setForwardInhibit("aeb", false);
    CHECK(!v.driveAt(20.0, CmdOwner::Autonomy));             // still blocked by perception
    v.setForwardInhibit("perception", false);
    CHECK(!v.state().forwardBlocked);
    CHECK(v.driveAt(20.0, CmdOwner::Autonomy));
    CHECK_NEAR(out.speed.load(), 20.0, 1e-9);
    v.setInhibit("camera", true, "camera stalled");          // V2 hard inhibit blocks autonomy too
    CHECK_NEAR(out.speed.load(), 0.0, 1e-9);
    CHECK(!v.driveAt(20.0, CmdOwner::Autonomy));
    v.setInhibit("camera", false);

    // ---- required "pfc" heartbeat: driveAt is refused once it is overdue
    v.requireHeartbeat("pfc", true, 1000);
    CHECK(v.state().staleBeat.empty());                       // the grace period starts now
    for (int i = 0; i < 8; ++i) {
        v.heartbeat("pfc");
        CHECK(v.driveAt(20.0, CmdOwner::Autonomy));
        sleepMs(50);
    }
    CHECK_NEAR(out.speed.load(), 20.0, 1e-9);
    bool refused = false;
    for (int i = 0; i < 80 && !refused; ++i) {               // commands keep coming, beats do not
        sleepMs(50);
        refused = !v.driveAt(20.0, CmdOwner::Autonomy);
    }
    CHECK(refused);
    CHECK_NEAR(out.speed.load(), 0.0, 1e-9);
    CHECK_EQ_STR(v.state().staleBeat, "pfc");
    // back to Manual: the PF loop drops its requirement, then the V2 API works again
    CHECK(v.setOwner(CmdOwner::Manual, "PF ended"));
    CHECK(!v.drive(+1));                                      // a stale required beat blocks every owner
    v.requireHeartbeat("pfc", false);
    CHECK(v.state().staleBeat.empty());
    CHECK(!v.driveAt(20.0, CmdOwner::Autonomy));
    CHECK(v.drive(+1));
    CHECK_NEAR(out.speed.load(), cfg.speedSetting + 10.0, 1e-9);
    v.steerTo(-80.0);
    CHECK_NEAR(out.steer.load(), -80.0, 1e-9);
    v.stop();

    // ---- the watchdog itself stops a stalled PF loop long before a (here 5 s) lease ends
    {
        FakeOutput o2;
        rc::VehicleConfig c2;
        c2.leaseMs = 5000;
        c2.heartbeatTimeoutMs = 1000;
        rc::VehicleController w(o2, c2);
        w.start();
        CHECK(w.setOwner(CmdOwner::Autonomy));
        w.requireHeartbeat("pfc", true);                     // 0 = heartbeatTimeoutMs
        w.heartbeat("pfc");
        CHECK(w.driveAt(25.0, CmdOwner::Autonomy));
        sleepMs(100);
        CHECK_NEAR(o2.speed.load(), 25.0, 1e-9);
        waitSpeed(o2, 0.0, 4000);                             // no beat, no command
        CHECK_NEAR(o2.speed.load(), 0.0, 1e-9);
        CHECK(w.state().lastEvent.find("'pfc' lost") != std::string::npos);
        w.heartbeat("pfc");
        CHECK(w.state().staleBeat.empty());
        CHECK(w.driveAt(25.0, CmdOwner::Autonomy));
        CHECK_NEAR(o2.speed.load(), 25.0, 1e-9);
        // "ui" is the V2 heartbeat: it arms the V2 watchdog
        w.requireHeartbeat("pfc", false);
        CHECK(w.setOwner(CmdOwner::Manual));
        w.heartbeat("ui");
        CHECK(w.drive(+1));
        waitSpeed(o2, 0.0, 4000);
        CHECK_NEAR(o2.speed.load(), 0.0, 1e-9);
        CHECK(w.state().lastEvent.find("stalled") != std::string::npos);
        // two required beats, one goes quiet: refused, and the stale one is named
        CHECK(w.setOwner(CmdOwner::Autonomy));
        w.requireHeartbeat("pfc", true, 1000);
        w.requireHeartbeat("aux", true, 1000);
        bool refused2 = false;
        for (int i = 0; i < 80 && !refused2; ++i) {
            w.heartbeat("pfc");
            refused2 = !w.driveAt(15.0, CmdOwner::Autonomy);
            sleepMs(50);
        }
        CHECK(refused2);
        CHECK_EQ_STR(w.state().staleBeat, "aux");
        w.requireHeartbeat("aux", false);
        w.heartbeat("pfc");
        CHECK(w.driveAt(15.0, CmdOwner::Autonomy));
        w.requireHeartbeat("pfc", false);
        w.shutdown();
        CHECK(!w.driveAt(15.0, CmdOwner::Autonomy));          // after shutdown: refused, no crash
        CHECK(!w.steerAt(-70.0, CmdOwner::Autonomy));
        CHECK_NEAR(o2.speed.load(), 0.0, 1e-9);
        CHECK(o2.nonFinite.load() == 0);
    }

    // ---- every entry point at once for 1 s: no deadlock, the forward cap is never exceeded, nothing non-finite
    {
        FakeOutput o3;
        rc::VehicleConfig c3;
        c3.leaseMs = 300;
        rc::VehicleController w(o3, c3);
        w.start();
        w.setForwardCap("test", 25.0);
        std::atomic<bool> finished{false};
        std::thread guard([&] {   // a deadlock would otherwise show only as a silent 120 s ctest timeout
            for (int i = 0; i < 400 && !finished.load(); ++i) sleepMs(50);
            if (!finished.load()) {
                std::printf("  DEADLOCK: concurrent section stuck for 20 s\n");
                std::fflush(stdout);
                std::_Exit(1);
            }
        });
        std::atomic<bool> run{true};
        std::thread pfc([&] {
            std::mt19937 rng(1);
            std::uniform_real_distribution<double> pct(-5.0, 60.0), ang(-120.0, 0.0);
            while (run) {
                w.heartbeat("pfc");
                w.driveAt(pct(rng), CmdOwner::Autonomy);
                w.steerAt(ang(rng), CmdOwner::Autonomy);
                sleepMs(5);
            }
        });
        std::thread ui([&] {
            std::mt19937 rng(2);
            std::uniform_int_distribution<int> op(0, 8);
            while (run) {
                switch (op(rng)) {
                    case 0: w.drive(+1); break;
                    case 1: w.drive(-1); break;
                    case 2: w.stop(); break;
                    case 3: w.changeSpeedSetting(+5.0); break;
                    case 4: w.changeSpeedSetting(-5.0); break;
                    case 5: w.steerBy(rng() % 2 ? 1.0 : -1.0); break;
                    case 6: w.setInhibit("x", rng() % 2 == 0, "test"); break;
                    case 7: w.setForwardInhibit("aeb", rng() % 2 == 0, "test"); break;
                    default: w.heartbeat(); break;
                }
                sleepMs(3);
            }
        });
        std::thread owner([&] {
            bool autonomy = false;
            while (run) {
                autonomy = !autonomy;
                w.requireHeartbeat("pfc", autonomy, 200);
                w.setOwner(autonomy ? CmdOwner::Autonomy : CmdOwner::Manual);
                sleepMs(50);
            }
        });
        for (int i = 0; i < 100; ++i) {
            (void)w.state();
            sleepMs(10);
        }
        run = false;
        pfc.join();
        ui.join();
        owner.join();
        finished = true;
        guard.join();
        w.setInhibit("x", false);
        w.setForwardInhibit("aeb", false);
        w.requireHeartbeat("pfc", false);
        w.setOwner(CmdOwner::Manual);
        w.stop();
        CHECK_NEAR(o3.speed.load(), 0.0, 1e-9);
        std::printf("  concurrent: max forward duty %.1f %% (cap 25)\n", o3.maxSpeed.load());
        CHECK(o3.maxSpeed.load() <= 25.0 + 1e-9);
        CHECK(o3.maxSpeed.load() > 1.0);   // forward driving did happen (the cap check is not vacuous)
        CHECK(o3.nonFinite.load() == 0);
        CHECK(w.drive(+1));                                    // still usable afterwards
        w.shutdown();
    }

    v.shutdown();
    CHECK(out.nonFinite.load() == 0);
    return test::finish("test_vehicle_autonomy");
}
