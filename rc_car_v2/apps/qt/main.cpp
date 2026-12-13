// rc_qt: native Qt6 Widgets UI. Same AppCore as rc_headless; every device may be absent.
//   rc_qt [--config PATH] [--model NAME] [--camera SOURCE] [--gps-off] [--imu-off]
//         [--drive hardware|simulated|off] [--fullscreen] [--screenshot FILE] [--duration SEC]
//         + the V3 options of rc_headless (--policy, --no-pin, --roi, --record, --csv, --no-pfc)
// Qt platform options (e.g. -platform offscreen) are passed through.
// V3 keys: 1/2/3 policy, F hold-to-follow, T lock nearest, U unlock, click a box to lock, R ROI, G CSV, V REC, N radar.
#include "MainWindow.h"

#include "core/Log.h"
#include "rt/CpuAffinity.h"

#include <QApplication>
#include <QTimer>
#include <algorithm>
#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>

namespace {
std::atomic<bool> g_stop{false};
void onSignal(int) {
    if (g_stop.exchange(true)) _exit(130);   // second signal: UI thread wedged -> leave now (motors stop via the 600 ms lease)
}
}  // namespace

int main(int argc, char** argv) {
    std::string configPath, model, camera, driveMode, shot;
    bool gpsOff = false, imuOff = false, fullscreen = false;
    double duration = 0;
    rc::V3Options v3;
    std::string v3err;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](std::string& dst) { if (i + 1 < argc) dst = argv[++i]; };
        if (a == "--config") next(configPath);
        else if (a == "--model") next(model);
        else if (a == "--camera") next(camera);
        else if (a == "--drive") next(driveMode);
        else if (a == "--screenshot") next(shot);
        else if (a == "--gps-off") gpsOff = true;
        else if (a == "--imu-off") imuOff = true;
        else if (a == "--fullscreen") fullscreen = true;
        else if (a == "--duration") { std::string d; next(d); duration = std::atof(d.c_str()); }
        else if (a == "-h" || a == "--help") {
            std::puts("usage: rc_qt [--config PATH] [--model NAME] [--camera SOURCE] [--gps-off] [--imu-off]\n"
                      "             [--drive hardware|simulated|off] [--fullscreen] [--screenshot FILE] [--duration SEC]");
            std::puts(rc::v3Usage());
            return 0;
        }
        else if (rc::parseV3Option(argc, argv, i, v3, v3err)) {
            if (!v3err.empty()) { std::fprintf(stderr, "%s\n", v3err.c_str()); return 2; }
        }
        // anything else is left to QApplication (Qt options)
    }

    rc::AppConfig cfg;
    if (configPath.empty()) configPath = rc::findDefaultConfig(argv[0]);
    std::string err;
    if (!rc::loadAppConfig(configPath, cfg, err)) rc::logWarn("Main", "config: " + err + " -> using built-in defaults");
    if (!model.empty() && !rc::selectModel(cfg, model, err)) rc::logWarn("Main", err);
    if (!camera.empty()) cfg.camera.source = camera;
    if (!driveMode.empty()) cfg.drive.mode = driveMode;
    if (gpsOff) cfg.gps.enabled = false;
    if (imuOff) cfg.imu.enabled = false;
    if (fullscreen) cfg.ui.fullscreen = true;
    if (!rc::applyV3Options(cfg, v3, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 2;
    }
    rc::rt::bootstrap(cfg.runtime, "rc_qt");   // before QApplication and AppCore start threads: they inherit the I/O core

    // Qt must not need a GL context: VNC sessions often have none.
    qputenv("QT_QUICK_BACKEND", "software");
    QApplication app(argc, argv);

    struct sigaction sa{};
    sa.sa_handler = onSignal;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
    sigaction(SIGHUP, &sa, nullptr);
    std::signal(SIGPIPE, SIG_IGN);

    rc::AppCore core(cfg);
    core.start();
    int code = 0;
    {
        MainWindow win(core);
        win.show();
        QTimer poll;   // signals -> clean close (motors stop in closeEvent / core.stop())
        QObject::connect(&poll, &QTimer::timeout, &app, [&] { if (g_stop.load()) win.close(); });
        poll.start(100);
        if (duration > 0) QTimer::singleShot(static_cast<int>(duration * 1000), &win, &QWidget::close);
        if (!shot.empty()) {
            QTimer::singleShot(std::max(0, static_cast<int>((duration > 0 ? std::min(duration, 4.0) : 4.0) * 1000) - 200), &win, [&] {
                if (!win.grab().save(QString::fromStdString(shot))) rc::logWarn("Main", "cannot write screenshot " + shot);
                if (duration <= 0) win.close();
            });
        }
        code = app.exec();
    }
    core.stop();
    return code;
}
