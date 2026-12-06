// rc_headless: runs the full core (devices, GPS hot-plug, AI) without a GUI.
// Prints a status line every second; keyboard control when stdin is a terminal.
//   W/S or Up/Down: drive (hold)   A/D or Left/Right: steer   X: centre   Space: stop
//   +/-: speed setting   M: next AI model   Q: quit
#include "app/AppCore.h"
#include "core/Log.h"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <poll.h>
#include <sstream>
#include <termios.h>
#include <unistd.h>

namespace {

std::atomic<bool> g_stop{false};
void onSignal(int) { g_stop = true; }

// Raw terminal input; inactive (no throw) when stdin is not a tty.
class Keys {
public:
    Keys() {
        if (!::isatty(STDIN_FILENO) || ::tcgetattr(STDIN_FILENO, &orig_) != 0) return;
        termios raw = orig_;
        raw.c_lflag &= static_cast<tcflag_t>(~(ICANON | ECHO));
        raw.c_cc[VMIN] = 0;
        raw.c_cc[VTIME] = 0;
        active_ = ::tcsetattr(STDIN_FILENO, TCSANOW, &raw) == 0;
    }
    ~Keys() {
        if (active_) ::tcsetattr(STDIN_FILENO, TCSANOW, &orig_);
    }
    bool active() const { return active_; }
    // Returns key code, arrow keys mapped to 'w','s','a','d'; -1 if none.
    int read(int timeoutMs) {
        if (!active_) {
            ::usleep(static_cast<useconds_t>(timeoutMs) * 1000);
            return -1;
        }
        pollfd p{STDIN_FILENO, POLLIN, 0};
        if (::poll(&p, 1, timeoutMs) <= 0) return -1;
        unsigned char c;
        if (::read(STDIN_FILENO, &c, 1) != 1) return -1;
        if (c != 27) return c;
        unsigned char seq[2];
        pollfd q{STDIN_FILENO, POLLIN, 0};
        if (::poll(&q, 1, 20) <= 0 || ::read(STDIN_FILENO, &seq[0], 1) != 1) return 27;
        if (::poll(&q, 1, 20) <= 0 || ::read(STDIN_FILENO, &seq[1], 1) != 1) return 27;
        if (seq[0] != '[') return -1;
        switch (seq[1]) {
            case 'A': return 'w';
            case 'B': return 's';
            case 'C': return 'd';
            case 'D': return 'a';
            default: return -1;
        }
    }

private:
    termios orig_{};
    bool active_ = false;
};

void usage() {
    std::puts(
        "usage: rc_headless [--config PATH] [--model NAME] [--camera SOURCE] [--gps-off] [--imu-off]\n"
        "                   [--drive hardware|simulated|off] [--duration SEC] [--verbose]\n"
        "  SOURCE: libcamera | v4l2 | synthetic | file:PATH | none");
}

std::string statusLine(const rc::SystemSnapshot& s) {
    char buf[512];
    const auto& v = s.drive.vehicle;
    std::string gps = s.gps.label();
    if (s.gps.label() == "FIX") {
        char g[64];
        std::snprintf(g, sizeof(g), "FIX %.6f,%.6f sats=%d", s.gps.fix.lat, s.gps.fix.lon, s.gps.fix.satellites);
        gps = g;
    } else if (s.gps.health.ok()) {
        gps += " " + s.gps.device;
    }
    std::snprintf(buf, sizeof(buf),
                  "GPS[%s] IMU[%s%s] MOTOR[%s%s] CAM[%s %.0ffps] AI[%s %s %.0fms %.1ffps n=%zu] drive=%.0f%% steer=%.0f set=%.0f",
                  gps.c_str(), rc::toString(s.imu.health.status),
                  s.imu.sample.valid ? (" hdg=" + std::to_string(static_cast<int>(s.imu.sample.headingDeg))).c_str() : "",
                  rc::toString(s.drive.health.status), v.blocked ? " BLOCKED" : "", rc::toString(s.camera.health.status),
                  s.camera.fps, rc::toString(s.ai.health.status), s.activeModel.c_str(), s.ai.avgTotalMs, s.ai.fps,
                  s.ai.last.detections.size(), v.driveCommand, v.steering, v.speedSetting);
    return buf;
}

}  // namespace

int main(int argc, char** argv) {
    std::string configPath, model, camera, driveMode;
    bool gpsOff = false, imuOff = false;
    double duration = 0.0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](std::string& dst) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", a.c_str());
                std::exit(2);
            }
            dst = argv[++i];
        };
        if (a == "--config") next(configPath);
        else if (a == "--model") next(model);
        else if (a == "--camera") next(camera);
        else if (a == "--drive") next(driveMode);
        else if (a == "--gps-off") gpsOff = true;
        else if (a == "--imu-off") imuOff = true;
        else if (a == "--duration") { std::string d; next(d); duration = std::atof(d.c_str()); }
        else if (a == "--verbose") rc::setLogLevel(rc::LogLevel::Debug);
        else if (a == "-h" || a == "--help") { usage(); return 0; }
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); usage(); return 2; }
    }

    rc::AppConfig cfg;
    if (configPath.empty()) configPath = rc::findDefaultConfig(argv[0]);
    std::string err;
    if (!rc::loadAppConfig(configPath, cfg, err)) {
        // A broken/missing config file must not stop the car from being usable: run with defaults.
        rc::logWarn("Main", "config: " + err + " -> using built-in defaults");
    }
    if (!model.empty() && !rc::selectModel(cfg, model, err)) rc::logWarn("Main", err);
    if (!camera.empty()) cfg.camera.source = camera;
    if (!driveMode.empty()) cfg.drive.mode = driveMode;
    if (gpsOff) cfg.gps.enabled = false;
    if (imuOff) cfg.imu.enabled = false;

    struct sigaction sa{};
    sa.sa_handler = onSignal;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
    sigaction(SIGHUP, &sa, nullptr);
    std::signal(SIGPIPE, SIG_IGN);   // a closed stdout pipe must not kill the process (motors!)

    rc::AppCore core(cfg);
    core.start();
    Keys keys;
    if (keys.active()) std::puts("keys: W/S drive  A/D steer  X centre  SPACE stop  +/- speed  M model  Q quit");

    const auto t0 = rc::Clock::now();
    auto lastPrint = t0;
    auto& vehicle = core.vehicle();
    const auto models = core.modelNames();
    std::size_t modelIdx = 0;
    while (!g_stop.load()) {
        vehicle.heartbeat();
        const int k = keys.read(20);
        switch (k) {
            case 'w': case 'W': vehicle.drive(+1); break;
            case 's': case 'S': vehicle.drive(-1); break;
            case 'a': case 'A': vehicle.steerBy(-vehicle.config().steerStep); break;
            case 'd': case 'D': vehicle.steerBy(+vehicle.config().steerStep); break;
            case 'x': case 'X': vehicle.steerCenter(); break;
            case ' ': vehicle.stop(); break;
            case '+': case '=': vehicle.changeSpeedSetting(+vehicle.config().speedStep); break;
            case '-': case '_': vehicle.changeSpeedSetting(-vehicle.config().speedStep); break;
            case 'm': case 'M':
                if (!models.empty()) {
                    modelIdx = (modelIdx + 1) % models.size();
                    core.switchModel(models[modelIdx], err);
                }
                break;
            case 'q': case 'Q': g_stop = true; break;
            default: break;
        }
        if (rc::secondsSince(lastPrint) >= 1.0) {
            lastPrint = rc::Clock::now();
            std::printf("%s\n", statusLine(core.snapshot()).c_str());
            std::fflush(stdout);
        }
        if (duration > 0 && rc::secondsSince(t0) >= duration) break;
    }
    core.stop();
    return 0;
}
