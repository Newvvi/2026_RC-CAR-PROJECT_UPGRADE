// rc_headless: runs the full core (devices, GPS hot-plug, AI) without a GUI.
// Prints a status line every second; keyboard control when stdin is a terminal.
//   W/S or Up/Down: drive (hold)   A/D or Left/Right: steer   X: centre   Space: stop
//   +/-: speed setting   M: next AI model   Q: quit
// V3: 1/2/3 policy MANUAL / SAFETY_STOP / PERSON_FOLLOW   F: follow deadman (hold; autorepeat keeps it alive)
//   T: lock nearest person   U: unlock   R: ROI   C: CSV   V: video recording
#include "app/AppCore.h"
#include "core/Log.h"
#include "rt/CpuAffinity.h"
#include "telemetry/SysMonitor.h"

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
    std::puts(rc::v3Usage());
}

// V3 part of the status line: policy, AEB, tracks, target, end-to-end latency, CPU, temperature, throttling.
std::string statusLineV3(const rc::SystemSnapshot& s) {
    using rc::telemetry::Stage;
    char buf[384];
    const auto& w = s.world;
    std::string pfc = "off";
    if (s.pfc) {
        char t[160];
        const rc::fusion::TrackOut* tg = w.lockedId ? w.find(w.lockedId) : nullptr;
        char tgt[48] = "-";
        if (tg && (tg->flags & rc::fusion::kTrkGround)) std::snprintf(tgt, sizeof(tgt), "#%u %.1fm", tg->id, tg->range);
        else if (tg) std::snprintf(tgt, sizeof(tgt), "#%u", tg->id);
        std::snprintf(t, sizeof(t), "%s/%s aeb=%s trk=%d tgt=%s v=%.2f%s", rc::fusion::toString(w.policy),
                      rc::fusion::toString(w.follow), rc::fusion::toString(w.aeb), static_cast<int>(w.count), tgt,
                      static_cast<double>(w.ego.v), w.reason[0] ? (std::string(" \"") + w.reason + "\"").c_str() : "");
        pfc = t;
    }
    const auto& e2e = s.stages[static_cast<std::size_t>(Stage::E2ESensor)];
    std::string cpu;
    for (int i = 0; i < s.sys.nCpu; ++i)
        cpu += (i ? "/" : "") + std::to_string(static_cast<int>(s.sys.cpuPct[static_cast<std::size_t>(i)] + 0.5f));
    std::snprintf(buf, sizeof(buf), " PFC[%s] e2e=%.0fms CPU[%s] %.1fC THR[%s]%s%s", pfc.c_str(),
                  e2e.count ? static_cast<double>(e2e.ema) : 0.0, cpu.c_str(), static_cast<double>(s.sys.tempC),
                  rc::telemetry::describeThrottled(s.sys.throttled).c_str(), s.roi ? " ROI" : "",
                  s.telemetry.empty() ? "" : (" " + s.telemetry).c_str());
    return buf;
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
    std::string configPath, model, camera, driveMode, v3err;
    bool gpsOff = false, imuOff = false;
    double duration = 0.0;
    rc::V3Options v3;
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
        else if (rc::parseV3Option(argc, argv, i, v3, v3err)) {
            if (!v3err.empty()) { std::fprintf(stderr, "%s\n", v3err.c_str()); return 2; }
        }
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
    if (!rc::applyV3Options(cfg, v3, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 2;
    }
    rc::rt::bootstrap(cfg.runtime, "rc_headless");   // before any thread: later threads inherit the I/O core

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
    if (keys.active()) {
        std::puts("keys: W/S drive  A/D steer  X centre  SPACE stop  +/- speed  M model  Q quit");
        if (core.pfc())
            std::puts("V3:   1/2/3 MANUAL/SAFETY_STOP/PERSON_FOLLOW  F follow (hold)  T lock  U unlock  R ROI  G CSV  V REC");
    }
    rc::PfcLoop* pfc = core.pfc();
    // A terminal has no key-up. F renews the 400 ms deadman lease on every key (repeat), so the car stops within
    // ~0.4 s of release (the start may stutter until key repeat begins). W is the forward intent for the AEB
    // release rule; it is kept generous (1 s > initial repeat delay) so a key held through an AEB event never
    // reads as released.
    auto lastW = rc::Clock::time_point{};
    const auto keyHeld = [](rc::Clock::time_point t) { return t != rc::Clock::time_point{} && rc::secondsSince(t) < 1.0; };

    const auto t0 = rc::Clock::now();
    auto lastPrint = t0;
    auto& vehicle = core.vehicle();
    const auto models = core.modelNames();
    std::size_t modelIdx = 0;
    while (!g_stop.load()) {
        vehicle.heartbeat();
        const int k = keys.read(20);
        switch (k) {
            case 'w': case 'W': if (pfc) pfc->notifyManualInput(); lastW = rc::Clock::now(); vehicle.drive(+1); break;
            case 's': case 'S': if (pfc) pfc->notifyManualInput(); vehicle.drive(-1); break;
            case 'a': case 'A': if (pfc) pfc->notifyManualInput(); vehicle.steerBy(-vehicle.config().steerStep); break;
            case 'd': case 'D': if (pfc) pfc->notifyManualInput(); vehicle.steerBy(+vehicle.config().steerStep); break;
            case '1': if (pfc) pfc->requestPolicy(rc::fusion::PolicyMode::Manual); break;
            case '2': if (pfc) pfc->requestPolicy(rc::fusion::PolicyMode::SafetyStop); break;
            case '3': if (pfc) pfc->requestPolicy(rc::fusion::PolicyMode::PersonFollow); break;
            case 'f': case 'F': if (pfc) pfc->setDeadman(true); break;
            case 't': case 'T': if (pfc) pfc->lockNearest(); break;
            case 'u': case 'U': if (pfc) pfc->unlock(); break;
            case 'r': case 'R': core.setRoi(!core.roiEnabled()); break;
            case 'g': case 'G': core.telemetry().setCsv(!core.telemetry().csvOn()); break;
            case 'v': case 'V': core.telemetry().setRecording(!core.telemetry().recordingOn()); break;
            case 'x': case 'X': if (pfc) pfc->notifyManualInput(); vehicle.steerCenter(); break;
            case ' ': if (pfc) pfc->notifyManualInput(); vehicle.stop(); break;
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
        if (pfc) pfc->setForwardHeld(keyHeld(lastW));
        if (rc::secondsSince(lastPrint) >= 1.0) {
            lastPrint = rc::Clock::now();
            const rc::SystemSnapshot snap = core.snapshot();
            std::printf("%s%s\n", statusLine(snap).c_str(), statusLineV3(snap).c_str());
            std::fflush(stdout);
        }
        if (duration > 0 && rc::secondsSince(t0) >= duration) break;
    }
    core.stop();
    return 0;
}
