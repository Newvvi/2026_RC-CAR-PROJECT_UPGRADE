#include "TestUtil.h"
#include "devices/Vehicle.h"

#include <atomic>
#include <stdexcept>
#include <thread>

namespace {
class FakeOutput : public rc::DriveOutput {
public:
    std::atomic<double> speed{999}, steer{999};
    std::atomic<bool> fail{false};
    void setSpeed(double p) override {
        if (fail) throw std::runtime_error("bus error");
        speed = p;
    }
    void setSteering(double a) override {
        if (fail) throw std::runtime_error("bus error");
        steer = a;
    }
};
void sleepMs(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }
}  // namespace

int main() {
    FakeOutput out;
    rc::VehicleConfig cfg;
    cfg.leaseMs = 300;
    cfg.heartbeatTimeoutMs = 200;
    rc::VehicleController v(out, cfg);
    CHECK_NEAR(out.speed.load(), 0.0, 1e-9);           // constructor stops
    CHECK_NEAR(out.steer.load(), cfg.steerCenter, 1e-9);
    v.start();

    // lease: drive then expire
    CHECK(v.drive(+1));
    CHECK_NEAR(out.speed.load(), cfg.speedSetting, 1e-9);
    sleepMs(450);
    CHECK_NEAR(out.speed.load(), 0.0, 1e-9);

    // inhibit blocks and stops
    v.drive(-1);
    CHECK_NEAR(out.speed.load(), -cfg.speedSetting, 1e-9);
    v.setInhibit("motor", true, "motor board absent");
    CHECK_NEAR(out.speed.load(), 0.0, 1e-9);
    CHECK(!v.drive(+1));
    CHECK(v.state().blocked);
    v.setInhibit("camera", true, "camera stalled");
    v.setInhibit("motor", false);
    CHECK(v.state().blocked);                          // still blocked by camera
    v.setInhibit("camera", false);
    CHECK(!v.state().blocked);

    // heartbeat watchdog
    v.heartbeat();
    v.drive(+1);
    sleepMs(100);
    v.heartbeat();
    v.drive(+1);
    sleepMs(300);                                      // no heartbeat -> stop before lease ends
    CHECK_NEAR(out.speed.load(), 0.0, 1e-9);

    // output failures never escape and stop is retried
    v.heartbeat();
    out.fail = true;
    v.drive(+1);                                       // must not throw
    v.steerBy(5);                                      // must not throw
    CHECK(v.state().outputError);
    out.fail = false;
    v.heartbeat();
    sleepMs(60);
    CHECK_NEAR(out.speed.load(), 0.0, 1e-9);
    CHECK(!v.state().outputError);

    // steering clamp
    v.steerTo(1000);
    CHECK_NEAR(out.steer.load(), cfg.steerMax, 1e-9);

    v.shutdown();
    CHECK_NEAR(out.speed.load(), 0.0, 1e-9);
    CHECK_NEAR(out.steer.load(), cfg.steerCenter, 1e-9);
    return test::finish("test_vehicle");
}
