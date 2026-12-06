// Phase 1 acceptance: the whole core runs with every device missing (no GPS, IMU, motor board, camera,
// model) - nothing throws, nothing exits, statuses are reported, commands are safe, shutdown is quick.
#include "TestUtil.h"
#include "app/AppCore.h"

#include <thread>

namespace {

rc::AppConfig noHardwareConfig() {
    rc::AppConfig c;
    c.imu.i2cBus = "/nonexistent/i2c-9";
    c.drive.hat.i2cBus = "/nonexistent/i2c-9";
    c.drive.hat.gpioChip = "/nonexistent/gpiochip9";
    c.gps.candidates = {"/nonexistent/ttyACM*", "/nonexistent/serial0"};
    c.camera.source = "v4l2";
    c.camera.v4l2Index = 99;
    c.ai.model.name = "missing";
    c.ai.model.path = "/nonexistent/model.onnx";
    c.ai.retryMs = 500;
    return c;
}

}  // namespace

int main() {
    // A) every device absent
    {
        rc::AppCore core(noHardwareConfig());
        core.start();
        std::this_thread::sleep_for(std::chrono::milliseconds(2500));
        const auto s = core.snapshot();
        std::printf("  GPS=%s IMU=%s MOTOR=%s CAM=%s AI=%s (%s)\n", s.gps.label().c_str(), rc::toString(s.imu.health.status),
                    rc::toString(s.drive.health.status), rc::toString(s.camera.health.status),
                    rc::toString(s.ai.health.status), s.ai.health.detail.c_str());
        CHECK_EQ_STR(s.gps.label(), "NO_GPS");
        CHECK(s.imu.health.status == rc::DeviceStatus::Absent);
        CHECK(s.drive.health.status == rc::DeviceStatus::Absent);
        CHECK(s.camera.health.status == rc::DeviceStatus::Absent);
        CHECK(s.ai.health.status == rc::DeviceStatus::Absent);
        CHECK(s.drive.vehicle.blocked);

        // Commands are safe no-ops while the motor board is absent.
        auto& v = core.vehicle();
        v.heartbeat();
        CHECK(!v.drive(+1));
        v.steerBy(3);
        v.changeSpeedSetting(+5);
        v.stop();
        CHECK_NEAR(core.vehicle().state().driveCommand, 0.0, 1e-9);
        std::string err;
        CHECK(!core.switchModel("does-not-exist", err));

        const auto t0 = rc::Clock::now();
        core.stop();
        const double dt = rc::secondsSince(t0);
        std::printf("  shutdown %.2f s\n", dt);
        CHECK(dt < 3.0);
    }

    // B) only GPS missing (synthetic camera, simulated drive): driving and frames work, GPS = NO_GPS
    {
        auto c = noHardwareConfig();
        c.camera.source = "synthetic";
        c.camera.fps = 30;
        c.drive.mode = "simulated";
        rc::AppCore core(c);
        core.start();
        std::this_thread::sleep_for(std::chrono::milliseconds(1500));
        auto& v = core.vehicle();
        v.heartbeat();
        CHECK(v.drive(+1));
        const auto s = core.snapshot();
        std::printf("  GPS=%s CAM=%s %.1f fps frames=%llu drive=%.0f%%\n", s.gps.label().c_str(),
                    rc::toString(s.camera.health.status), s.camera.fps, static_cast<unsigned long long>(s.camera.frames),
                    s.drive.vehicle.driveCommand);
        CHECK_EQ_STR(s.gps.label(), "NO_GPS");
        CHECK(s.camera.health.ok());
        CHECK(s.camera.frames > 20);
        CHECK(s.drive.health.ok());
        CHECK(!s.drive.vehicle.blocked);
        CHECK(s.drive.vehicle.driveCommand > 0);
        CHECK(core.frames()->latest().image != nullptr);
        core.stop();
        CHECK_NEAR(core.vehicle().state().driveCommand, 0.0, 1e-9);
    }

    // C) devices disabled in config report DISABLED
    {
        auto c = noHardwareConfig();
        c.gps.enabled = false;
        c.imu.enabled = false;
        c.drive.mode = "off";
        c.camera.source = "none";
        c.ai.enabled = false;
        rc::AppCore core(c);
        core.start();
        const auto s = core.snapshot();
        CHECK_EQ_STR(s.gps.label(), "DISABLED");
        CHECK(s.imu.health.status == rc::DeviceStatus::Disabled);
        CHECK(s.drive.health.status == rc::DeviceStatus::Disabled);
        CHECK(s.camera.health.status == rc::DeviceStatus::Disabled);
        CHECK(s.ai.health.status == rc::DeviceStatus::Disabled);
        core.stop();
    }
    return test::finish("test_no_hardware");
}
