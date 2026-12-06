// Moves the camera pan/tilt servos through RobotHat (bench check of channel mapping/direction/centre).
//   rc_mount_test [--pan ANGLE] [--tilt ANGLE] [--config PATH]
// Only the axes given are written; the other servo channel is not touched. Motors stay stopped.
#include "app/AppConfig.h"
#include "hal/RobotHat.h"

#include <cstdio>
#include <cstdlib>
#include <string>

int main(int argc, char** argv) {
    std::string cfgPath;
    bool hasPan = false, hasTilt = false;
    double pan = 0, tilt = 0;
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
