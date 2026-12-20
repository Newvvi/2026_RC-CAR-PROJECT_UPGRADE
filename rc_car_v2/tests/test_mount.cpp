// Camera pan/tilt: unarmed until the first command, clamped, centre detection, config sanitising.
#include "TestUtil.h"
#include "app/AppConfig.h"
#include "devices/DriveService.h"

int main() {
    rc::DriveConfig cfg;
    cfg.mode = "simulated";   // never touches hardware
    rc::DriveService drive(cfg);
    drive.start();

    auto m = drive.mount();
    CHECK(!m.armed);                       // nothing commanded yet: PWM channels untouched on real hardware
    CHECK_NEAR(m.pan, cfg.hat.panCenter, 1e-9);
    CHECK(!m.atCenter());

    drive.mountMove(+2.0, 0.0);            // first command starts from the configured centre
    m = drive.mount();
    CHECK(m.armed);
    CHECK_NEAR(m.pan, cfg.hat.panCenter + 2.0, 1e-9);
    CHECK_NEAR(m.tilt, cfg.hat.tiltCenter, 1e-9);
    CHECK(m.atCenter() == false);

    drive.mountCenter();
    CHECK(drive.mount().atCenter());

    drive.mountTo(1e9, -1e9);              // clamped to limits
    m = drive.mount();
    CHECK_NEAR(m.pan, cfg.hat.panMax, 1e-9);
    CHECK_NEAR(m.tilt, cfg.hat.tiltMin, 1e-9);
    drive.mountTo(std::nan(""), std::nan(""));   // non-finite -> centre
    CHECK(drive.mount().atCenter());

    // sanitiser: inverted ranges, out-of-range / clashing channels, bad step
    rc::AppConfig c;
    c.drive.hat.panMin = 50;  c.drive.hat.panMax = -50;
    c.drive.hat.tiltMin = -500; c.drive.hat.tiltMax = 500;
    c.drive.hat.panChannel = 2;            // clashes with steering
    c.drive.hat.tiltChannel = 9;
    c.drive.hat.mountStep = -1;
    rc::sanitizeConfig(c);
    const rc::hal::RobotHatConfig d;
    CHECK_NEAR(c.drive.hat.panMin, d.panMin, 1e-9);
    CHECK(c.drive.hat.tiltMin >= -90.0 && c.drive.hat.tiltMax <= 90.0);
    CHECK(c.drive.hat.panChannel == d.panChannel && c.drive.hat.tiltChannel == d.tiltChannel);
    CHECK_NEAR(c.drive.hat.mountStep, d.mountStep, 1e-9);

    // tilt clashing with a valid pan channel must end on a free channel, whatever the defaults are
    for (int pan = 0; pan <= 3; ++pan) {
        rc::AppConfig k;
        if (pan == k.drive.hat.steerChannel) continue;
        k.drive.hat.panChannel = pan;
        k.drive.hat.tiltChannel = pan;
        rc::sanitizeConfig(k);
        CHECK(k.drive.hat.panChannel == pan);
        CHECK(k.drive.hat.tiltChannel >= 0 && k.drive.hat.tiltChannel <= 3);
        CHECK(k.drive.hat.tiltChannel != pan && k.drive.hat.tiltChannel != k.drive.hat.steerChannel);
    }

    drive.stop();
    return test::finish("test_mount");
}
