// Moves the camera pan/tilt servos through RobotHat (bench check of channel mapping/direction/centre).
//   rc_mount_test [--pan ANGLE] [--tilt ANGLE] [--config PATH]
//   rc_mount_test --via-service      # exercise the DriveService path the UI uses: centre, then pan/tilt steps
// Only the axes given are written; the other servo channel is not touched. Motors stay stopped.
#include "app/AppConfig.h"
#include "devices/DriveService.h"
#include "hal/RobotHat.h"

#include <chrono>
#include <thread>

#include <cstdio>
#include <cstdlib>
#include <string>

int main(int argc, char** argv) {
    std::string cfgPath;
    bool hasPan = false, hasTilt = false;
    double pan = 0, tilt = 0;
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--via-service") {
            rc::AppConfig c;
            std::string e;
            std::string path = rc::findDefaultConfig(argv[0]);
            rc::loadAppConfig(path, c, e);
            rc::sanitizeConfig(c);
            c.drive.mode = "hardware";
            rc::DriveService drive(c.drive);
            drive.start();
            for (int w = 0; w < 50 && drive.snapshot().health.status != rc::DeviceStatus::Ok; ++w)
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            std::printf("motor board: %s (%s)\n", rc::toString(drive.snapshot().health.status), drive.snapshot().health.detail.c_str());
            auto show = [&](const char* what) {
                const auto m = drive.mount();
                std::printf("%-22s armed=%d pan=%.0f tilt=%.0f\n", what, m.armed, m.pan, m.tilt);
                std::this_thread::sleep_for(std::chrono::milliseconds(1500));
            };
            show("before any command");
            drive.mountCenter();           show("centre (front)");
            for (int k = 0; k < 5; ++k) drive.mountMove(-2.0 * c.drive.hat.panRightSign * -1, 0);   // 5 steps LEFT
            show("pan LEFT 5 steps");
            drive.mountCenter();           show("centre");
            for (int k = 0; k < 5; ++k) drive.mountMove(0, 2.0 * c.drive.hat.tiltUpSign * -1);      // 5 steps DOWN
            show("tilt DOWN 5 steps");
            drive.mountCenter();           show("centre");
            drive.stop();
            return 0;
        }
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--pan") { pan = std::atof(argv[i + 1]); hasPan = true; }
        else if (a == "--tilt") { tilt = std::atof(argv[i + 1]); hasTilt = true; }
        else if (a == "--config") cfgPath = argv[i + 1];
    }
    rc::AppConfig cfg;
    if (cfgPath.empty()) cfgPath = rc::findDefaultConfig(argv[0]);
    std::string err;
    if (!rc::loadAppConfig(cfgPath, cfg, err)) std::fprintf(stderr, "config: %s (defaults)\n", err.c_str());
    rc::sanitizeConfig(cfg);
    try {
        rc::hal::RobotHat hat(cfg.drive.hat);
        if (hasPan) { hat.setPan(pan); std::printf("pan  (channel P%d) -> %.1f  [limits %.0f..%.0f]\n", cfg.drive.hat.panChannel, pan, cfg.drive.hat.panMin, cfg.drive.hat.panMax); }
        if (hasTilt) { hat.setTilt(tilt); std::printf("tilt (channel P%d) -> %.1f  [limits %.0f..%.0f]\n", cfg.drive.hat.tiltChannel, tilt, cfg.drive.hat.tiltMin, cfg.drive.hat.tiltMax); }
        if (!hasPan && !hasTilt) std::puts("nothing to do (--pan / --tilt)");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;   // PWM registers keep their value: the servo holds the pose
}
