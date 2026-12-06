#include "MainWindow.h"

#include <QApplication>
#include <QCloseEvent>
#include <QComboBox>
#include <QFontDatabase>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QFocusEvent>
#include <QHideEvent>
#include <QKeyEvent>
#include <QLabel>
#include <QPushButton>
#include <QTimer>
#include <QVBoxLayout>
#include <algorithm>
#include <cmath>
#include <QResizeEvent>

using rc::DeviceStatus;

QColor MainWindow::colourOf(DeviceStatus s) {
    switch (s) {
        case DeviceStatus::Ok: return {60, 190, 90};
        case DeviceStatus::Fault: return {225, 70, 60};
        case DeviceStatus::Absent: return {230, 170, 40};
        case DeviceStatus::Disabled: return {110, 110, 110};
    }
    return {110, 110, 110};
}

QPushButton* MainWindow::makeButton(const QString& text, const QString& tip) {
    auto* b = new QPushButton(text);
    b->setFocusPolicy(Qt::NoFocus);   // keys always go to the window
    b->setToolTip(tip);
    return b;
}

MainWindow::MainWindow(rc::AppCore& core) : core_(core) {
    const auto& cfg = core.config();
    setWindowTitle("RC Car v2");
    latch_ = cfg.ui.latchDrive;
    resize(cfg.ui.width, cfg.ui.height);   // initial / restored size; the layout adapts to any size
    setMinimumSize(640, 480);
    if (cfg.ui.fullscreen) setWindowState(Qt::WindowFullScreen);
    else if (cfg.ui.maximized) setWindowState(Qt::WindowMaximized);
    setStyleSheet("QPushButton{min-height:2.1em;}");
    setFocusPolicy(Qt::StrongFocus);

    auto* root = new QWidget;
    setCentralWidget(root);
    auto* grid = new QGridLayout(root);
    grid_ = grid;
    grid->setContentsMargins(8, 8, 8, 8);
    grid->setSpacing(8);

    // --- lamps + model selector (top bar)
    auto* top = new QHBoxLayout;
    lampGps_ = new rcui::StatusLamp("GPS");
    lampImu_ = new rcui::StatusLamp("IMU");
    lampMotor_ = new rcui::StatusLamp("MOTOR");
    lampCam_ = new rcui::StatusLamp("CAMERA");
    lampAi_ = new rcui::StatusLamp("AI");
    for (auto* l : {lampGps_, lampImu_, lampMotor_, lampCam_, lampAi_}) top->addWidget(l);
    top->addStretch(1);
    top->addWidget(new QLabel("Model"));
    models_ = new QComboBox;
    models_->setFocusPolicy(Qt::NoFocus);
    for (const auto& n : core.modelNames()) models_->addItem(QString::fromStdString(n));
    models_->setCurrentText(QString::fromStdString(core.snapshot().activeModel));
    connect(models_, &QComboBox::activated, this, [this](int i) {
        std::string err;
        if (!core_.switchModel(models_->itemText(i).toStdString(), err)) banner_->setText("model switch failed: " + QString::fromStdString(err));
    });
    top->addWidget(models_);
    grid->addLayout(top, 0, 0, 1, 2);

    // --- left: camera + info text
    camera_ = new rcui::CameraView;
    // camera_/info_/map_/controls_ are placed by relayout()
    info_ = new QLabel;
    info_->setFont(QFontDatabase::systemFont(QFontDatabase::FixedFont));
    info_->setTextInteractionFlags(Qt::NoTextInteraction);
    info_->setAlignment(Qt::AlignTop | Qt::AlignLeft);

    // --- right: minimap, gauges, controls
    controls_ = new QWidget;
    auto* right = new QVBoxLayout(controls_);
    right->setContentsMargins(0, 0, 0, 0);
    map_ = new rcui::MiniMap;
    const auto& cal = cfg.calibration;
    if (!map_->loadMap(QString::fromStdString(cal.mapImage), cal.nwLat, cal.nwLon, cal.seLat, cal.seLon))
        map_->setToolTip("map image not found: " + QString::fromStdString(cal.mapImage));
    const auto& v = cfg.drive.vehicle;
    speedGauge_ = new rcui::BarGauge("Speed", -100, 100, 0, " %");
    steerGauge_ = new rcui::BarGauge("Steer", v.steerMin, v.steerMax, v.steerCenter, "");
    const auto& hat = cfg.drive.hat;
    panGauge_ = new rcui::BarGauge("Cam pan", hat.panMin, hat.panMax, hat.panCenter, "");
    tiltGauge_ = new rcui::BarGauge("Cam tilt", hat.tiltMin, hat.tiltMax, hat.tiltCenter, "");
    right->addWidget(speedGauge_);
    right->addWidget(steerGauge_);
    right->addWidget(panGauge_);
    right->addWidget(tiltGauge_);

    auto* pad = new QGridLayout;
    fwd_ = makeButton("▲ FWD (W)", "click: run forward until STOP (latch mode)");
    rev_ = makeButton("▼ REV (S)", "click: run backward until STOP (latch mode)");
    auto* left_ = makeButton("◀ (A)");
    auto* right_ = makeButton("▶ (D)");
    auto* centre = makeButton("Centre (X)");
    auto* stop = makeButton("STOP (Space)");
    stop->setStyleSheet("QPushButton{background:#c0392b;color:white;font-weight:bold;}");
    auto* slower = makeButton("Speed − ");
    auto* faster = makeButton("Speed + ");
    pad->addWidget(fwd_, 0, 1);
    pad->addWidget(left_, 1, 0);
    pad->addWidget(centre, 1, 1);
    pad->addWidget(right_, 1, 2);
    pad->addWidget(rev_, 2, 1);
    pad->addWidget(slower, 0, 0);
    pad->addWidget(faster, 0, 2);
    pad->addWidget(stop, 2, 0, 1, 1);
    right->addLayout(pad);
    auto* mount = new QHBoxLayout;
    auto* panL = makeButton("Cam ◀ (J)", "pan one step left");
    auto* panR = makeButton("Cam ▶ (L)", "pan one step right");
    auto* tiltU = makeButton("Cam ▲ (I)", "tilt one step up");
    auto* tiltD = makeButton("Cam ▼ (K)", "tilt one step down");
    auto* camCentre = makeButton("Cam centre (C)", "centre pan and tilt; also arms the camera servos");
    for (auto* b : {panL, panR, tiltU, tiltD, camCentre}) mount->addWidget(b);
    right->addLayout(mount);
    connect(panL, &QPushButton::clicked, this, [this] { moveMount(-1, 0); });
    connect(panR, &QPushButton::clicked, this, [this] { moveMount(+1, 0); });
    connect(tiltU, &QPushButton::clicked, this, [this] { moveMount(0, +1); });
    connect(tiltD, &QPushButton::clicked, this, [this] { moveMount(0, -1); });
    connect(camCentre, &QPushButton::clicked, this, [this] { core_.drive().mountCenter(); });
    banner_ = new QLabel;
    banner_->setStyleSheet("color:#e6a020;");
    right->addWidget(banner_);
    grid->addWidget(camera_, 1, 0);
    grid->addWidget(map_, 1, 1);
    grid->addWidget(info_, 2, 0);
    grid->addWidget(controls_, 2, 1);
    relayout();

    auto& vehicle = core_.vehicle();
    if (latch_) {
        connect(fwd_, &QPushButton::clicked, this, [this] { toggleDrive(+1); });
        connect(rev_, &QPushButton::clicked, this, [this] { toggleDrive(-1); });
    } else {
        connect(fwd_, &QPushButton::pressed, this, [this] { setHeld(+1, true); heldButton_ = fwd_; });
        connect(fwd_, &QPushButton::released, this, [this] { setHeld(+1, false); });
        connect(rev_, &QPushButton::pressed, this, [this] { setHeld(-1, true); heldButton_ = rev_; });
        connect(rev_, &QPushButton::released, this, [this] { setHeld(-1, false); });
    }
    connect(left_, &QPushButton::clicked, this, [&vehicle] { vehicle.steerBy(-vehicle.config().steerStep); });
    connect(right_, &QPushButton::clicked, this, [&vehicle] { vehicle.steerBy(+vehicle.config().steerStep); });
    connect(centre, &QPushButton::clicked, this, [&vehicle] { vehicle.steerCenter(); });
    connect(stop, &QPushButton::clicked, this, [this] { releaseAll(); });
    connect(slower, &QPushButton::clicked, this, [&vehicle] { vehicle.changeSpeedSetting(-vehicle.config().speedStep); });
    connect(faster, &QPushButton::clicked, this, [&vehicle] { vehicle.changeSpeedSetting(+vehicle.config().speedStep); });

    lastInput_ = std::chrono::steady_clock::now();
    qApp->installEventFilter(this);
    controlTimer_ = new QTimer(this);
    controlTimer_->setTimerType(Qt::PreciseTimer);
    connect(controlTimer_, &QTimer::timeout, this, [this] { controlTick(); });
    controlTimer_->start(50);
    refreshTimer_ = new QTimer(this);
    connect(refreshTimer_, &QTimer::timeout, this, [this] { refresh(); });
    refreshTimer_->start(std::max(1, 1000 / std::max(1, cfg.ui.repaintHz)));
    refresh();
}

// ---------------------------------------------------------------- control
void MainWindow::controlTick() {
    auto& vehicle = core_.vehicle();
    vehicle.heartbeat();   // if this thread stalls, the vehicle watchdog stops the motors
    const auto now = std::chrono::steady_clock::now();
    if (releaseDir_ != 0 && now >= releaseAt_) {   // key release survived the debounce window
        const int d = releaseDir_;
        releaseDir_ = 0;
        setHeld(d, false);
    }
    if (held_ != 0) {
        if (heldButton_) {
            if (heldButton_->isDown()) holdUntil_ = now + std::chrono::milliseconds(300);
            else { releaseAll(); return; }   // mouse released outside the button / lost release
        }
        // Dead-man: a lost key-up (VNC drop, swallowed event) must not keep the lease renewed forever.
        if (now > holdUntil_) { releaseAll(); return; }
        const double idle = core_.config().ui.idleStopS;
        if (latch_ && idle > 0 && std::chrono::duration<double>(now - lastInput_).count() > idle) {
            // Latch mode has no key-release safety net: no input for a while (e.g. VNC dropped) -> stop.
            note_ = QString("STOPPED: no input for %1 s").arg(idle, 0, 'f', 0);
            noteUntil_ = now + std::chrono::seconds(8);
            releaseAll();
            return;
        }
        if (!vehicle.drive(held_)) held_ = 0;   // blocked: require a fresh press after the block clears
    }
}

void MainWindow::setHeld(int direction, bool on) {
    if (on) {
        if (releaseDir_ == direction) releaseDir_ = 0;   // press cancels its pending release
        held_ = direction;
        holdUntil_ = std::chrono::steady_clock::now() + std::chrono::milliseconds(800);   // > X11 initial repeat delay
    } else if (held_ == direction) {
        held_ = 0;
        heldButton_ = nullptr;
        core_.vehicle().stop();
    }
}

void MainWindow::relayout() {
    // Widgets sit in a fixed 2x2 grid (camera | map over info | controls); only the weights change with the shape.
    const int mode = width() >= static_cast<int>(1.55 * height()) ? 0 : 1;
    if (mode == layoutMode_) return;
    layoutMode_ = mode;
    if (mode == 0) {   // wide: map takes the free height, controls/info keep their natural height
        grid_->setRowStretch(1, 1);
        grid_->setRowStretch(2, 0);
        grid_->setColumnStretch(0, 5);
        grid_->setColumnStretch(1, 4);
    } else {           // tall / square: the top row (camera + map) gets 60 % of the height
        grid_->setRowStretch(1, 3);
        grid_->setRowStretch(2, 2);
        grid_->setColumnStretch(0, 3);
        grid_->setColumnStretch(1, 2);
    }
}

void MainWindow::resizeEvent(QResizeEvent* e) {
    QMainWindow::resizeEvent(e);
    // Scale the UI font with the window so text, gauges and buttons fill larger screens.
    const double scale = std::sqrt((width() / 1280.0) * (height() / 720.0));   // geometric mean: follows both axes
    const double pt = std::clamp(10.0 * scale, 10.0, 26.0);
    if (std::abs(pt - fontPt_) > 0.4) {
        fontPt_ = pt;
        // A style sheet is used on purpose: widgets under a style sheet ignore QApplication::setFont.
        setStyleSheet(QString("QWidget{font-size:%1pt;} QPushButton{min-height:2.1em;}").arg(pt, 0, 'f', 1));
    }
    relayout();
}

void MainWindow::moveMount(double dPan, double dTilt) {
    // dPan: +1 = right, dTilt: +1 = up (screen directions); the signs map them to servo angle space.
    const auto& hat = core_.config().drive.hat;
    const double step = core_.drive().mountStep();
    core_.drive().mountMove(dPan * step * hat.panRightSign, dTilt * step * hat.tiltUpSign);
}

bool MainWindow::eventFilter(QObject* obj, QEvent* e) {
    switch (e->type()) {
        case QEvent::KeyPress: case QEvent::MouseButtonPress: case QEvent::MouseMove: case QEvent::Wheel:
        case QEvent::TouchBegin: case QEvent::HoverMove:
            lastInput_ = std::chrono::steady_clock::now();
            break;
        default: break;
    }
    return QMainWindow::eventFilter(obj, e);
}

void MainWindow::toggleDrive(int direction) {
    if (held_ != 0) {   // already running: same key = stop, opposite key = brake (press again to reverse)
        releaseAll();
        return;
    }
    held_ = direction;
    heldButton_ = nullptr;
    holdUntil_ = std::chrono::steady_clock::time_point::max();   // no dead-man: runs until Space/STOP/S/W
}

void MainWindow::releaseAll() {
    held_ = 0;
    heldButton_ = nullptr;
    releaseDir_ = 0;
    core_.vehicle().stop();
}

void MainWindow::keyPressEvent(QKeyEvent* e) {
    auto& v = core_.vehicle();
    const bool repeat = e->isAutoRepeat();
    switch (e->key()) {
        case Qt::Key_W: case Qt::Key_Up:   // hold mode: repeats refresh the dead-man deadline
            if (!latch_) setHeld(+1, true); else if (!repeat) toggleDrive(+1);
            break;
        case Qt::Key_S: case Qt::Key_Down:
            if (!latch_) setHeld(-1, true); else if (!repeat) toggleDrive(-1);
            break;
        case Qt::Key_A: case Qt::Key_Left: v.steerBy(-v.config().steerStep); break;
        case Qt::Key_D: case Qt::Key_Right: v.steerBy(+v.config().steerStep); break;
        case Qt::Key_X: if (!repeat) v.steerCenter(); break;
        case Qt::Key_J: moveMount(-1, 0); break;
        case Qt::Key_L: moveMount(+1, 0); break;
        case Qt::Key_I: moveMount(0, +1); break;
        case Qt::Key_K: moveMount(0, -1); break;
        case Qt::Key_C: if (!repeat) core_.drive().mountCenter(); break;
        case Qt::Key_Space: if (!repeat) releaseAll(); break;
        case Qt::Key_Plus: case Qt::Key_Equal: if (!repeat) v.changeSpeedSetting(+v.config().speedStep); break;
        case Qt::Key_Minus: case Qt::Key_Underscore: if (!repeat) v.changeSpeedSetting(-v.config().speedStep); break;
        case Qt::Key_M:
            if (!repeat && models_->count() > 0) {
                const int i = (models_->currentIndex() + 1) % models_->count();
                models_->setCurrentIndex(i);
                std::string err;
                core_.switchModel(models_->itemText(i).toStdString(), err);
            }
            break;
        case Qt::Key_Q: case Qt::Key_Escape: if (!repeat) close(); break;
        default: QMainWindow::keyPressEvent(e); return;
    }
}

void MainWindow::keyReleaseEvent(QKeyEvent* e) {
    if (e->isAutoRepeat() || latch_) return;   // latch mode ignores releases; X11 sends release+press pairs while repeating
    switch (e->key()) {
        // Debounced: some VNC stacks send unflagged release+press pairs while a key repeats.
        case Qt::Key_W: case Qt::Key_Up: if (held_ == +1) { releaseDir_ = +1; releaseAt_ = std::chrono::steady_clock::now() + std::chrono::milliseconds(60); } break;
        case Qt::Key_S: case Qt::Key_Down: if (held_ == -1) { releaseDir_ = -1; releaseAt_ = std::chrono::steady_clock::now() + std::chrono::milliseconds(60); } break;
        default: QMainWindow::keyReleaseEvent(e);
    }
}

void MainWindow::changeEvent(QEvent* e) {
    if ((e->type() == QEvent::ActivationChange && !isActiveWindow()) || e->type() == QEvent::WindowDeactivate ||
        e->type() == QEvent::WindowBlocked)
        releaseAll();   // lost focus -> stop
    QMainWindow::changeEvent(e);
}

void MainWindow::focusOutEvent(QFocusEvent* e) {
    releaseAll();
    QMainWindow::focusOutEvent(e);
}

void MainWindow::hideEvent(QHideEvent* e) {
    releaseAll();
    QMainWindow::hideEvent(e);
}

void MainWindow::closeEvent(QCloseEvent* e) {
    controlTimer_->stop();
    releaseAll();
    QMainWindow::closeEvent(e);
}

// ---------------------------------------------------------------- view
void MainWindow::refresh() {
    const auto s = core_.snapshot();

    // lamps
    const auto g = s.gps.label();
    QColor gc = colourOf(s.gps.health.status);
    if (g == "NO_FIX") gc = {230, 170, 40};
    else if (g == "FIX") gc = {60, 190, 90};
    lampGps_->setState(gc, QString::fromStdString(g), QString::fromStdString(s.gps.health.detail + " " + s.gps.health.endpoint));
    auto lamp = [](rcui::StatusLamp* l, const rc::DeviceHealth& h, const QString& text) {
        l->setState(colourOf(h.status), text, QString::fromStdString(h.detail + " " + h.endpoint));
    };
    lamp(lampImu_, s.imu.health, rc::toString(s.imu.health.status));
    lamp(lampMotor_, s.drive.health, rc::toString(s.drive.health.status));
    lamp(lampCam_, s.camera.health, rc::toString(s.camera.health.status));
    lamp(lampAi_, s.ai.health, rc::toString(s.ai.health.status));

    // camera
    const auto pkt = core_.frames()->latest();
    if (pkt.id != 0 && pkt.id != shownFrame_) {
        shownFrame_ = pkt.id;
        camera_->setFrame(pkt.image);
    }
    camera_->setMessage(s.camera.health.ok() ? "waiting for frame..." : QString("CAMERA ") + rc::toString(s.camera.health.status) + "\n" + QString::fromStdString(s.camera.health.detail));
    // Ground distances are calibrated for the centred camera: hide them while pan/tilt is off-centre.
    const bool distValid = !s.drive.mount.armed || s.drive.mount.atCenter();
    camera_->setDetections(s.ai.last, s.ai.health.ok(), distValid);
    camera_->setOverlay(distValid ? QString() : QStringLiteral("camera off-centre: distances hidden"));
    camera_->update();

    // map
    const double heading = s.imu.headingTrusted() ? s.imu.sample.headingDeg
                           : (s.gps.fix.hasCourse && s.gps.fix.hasSpeed && s.gps.fix.speedMps > 0.5) ? s.gps.fix.courseDeg : -1.0;
    map_->setState(s.gps.fixFresh, s.gps.fix.lat, s.gps.fix.lon, heading, distValid ? s.ai.last.groundMeters : std::vector<cv::Point2f>{}, QString::fromStdString(g));
    map_->update();

    // gauges
    const auto& v = s.drive.vehicle;
    speedGauge_->setValue(v.driveCommand, held_ != 0 ? held_ * v.speedSetting : v.speedSetting);
    steerGauge_->setValue(v.steering);
    const auto& m = s.drive.mount;
    panGauge_->setTitle(m.armed ? "Cam pan" : "Cam pan (not commanded)");
    tiltGauge_->setTitle(m.armed ? "Cam tilt" : "Cam tilt (not commanded)");
    panGauge_->setValue(m.pan);
    tiltGauge_->setValue(m.tilt);
    const bool canDrive = !v.blocked;
    fwd_->setStyleSheet(held_ == +1 ? "background:#2e8b57;color:white;font-weight:bold;" : "");
    rev_->setStyleSheet(held_ == -1 ? "background:#2e8b57;color:white;font-weight:bold;" : "");
    fwd_->setEnabled(canDrive);
    rev_->setEnabled(canDrive);
    const auto nowTp = std::chrono::steady_clock::now();
    const double idleS = core_.config().ui.idleStopS;
    const double idleLeft = idleS - std::chrono::duration<double>(nowTp - lastInput_).count();
    if (nowTp < noteUntil_) banner_->setText(note_);
    else if (latch_ && held_ != 0 && idleS > 0 && idleLeft < 5.0)
        banner_->setText(QString("no input - stopping in %1 s (press any key)").arg(std::max(0.0, idleLeft), 0, 'f', 0));
    else banner_->setText(v.blocked ? "DRIVE BLOCKED: " + QString::fromStdString(v.blockReason)
                          : v.outputError ? "motor output error" : QString::fromStdString(v.lastEvent));

    // info text
    QString t;
    if (s.gps.health.ok()) {
        t += QString("GPS  %1 @%2  %3  sats %4/%5  hdop %6\n")
                 .arg(QString::fromStdString(s.gps.device)).arg(s.gps.baud).arg(QString::fromStdString(g))
                 .arg(s.gps.fix.satellites).arg(s.gps.satellitesInView).arg(s.gps.fix.hdop, 0, 'f', 1);
        if (s.gps.fixFresh)
            t += QString("     %1, %2   %3 m/s\n").arg(s.gps.fix.lat, 0, 'f', 6).arg(s.gps.fix.lon, 0, 'f', 6).arg(s.gps.fix.hasSpeed ? s.gps.fix.speedMps : 0.0, 0, 'f', 1);
        else t += "     waiting for fix\n";
    } else {
        t += "GPS  " + QString::fromStdString(g + " - " + s.gps.health.detail) + "\n     (hot-plug: plug a USB receiver any time)\n";
    }
    t += QString("IMU  %1").arg(rc::toString(s.imu.health.status));
    if (s.imu.sample.valid) t += QString("  heading %1°  cal %2/3").arg(s.imu.sample.headingDeg, 0, 'f', 0).arg(s.imu.sample.calMag);
    t += "\n";
    t += m.armed ? QString("MNT  pan %1  tilt %2%3\n").arg(m.pan, 0, 'f', 0).arg(m.tilt, 0, 'f', 0).arg(m.atCenter() ? "" : "  (off-centre)")
                 : QString("MNT  not commanded (camera as set by hand; press C to centre)\n");
    t += QString("CAM  %1  %2 fps  %3x%4\n").arg(rc::toString(s.camera.health.status)).arg(s.camera.fps, 0, 'f', 0).arg(s.camera.size.width).arg(s.camera.size.height);
    t += QString("AI   %1  %2  infer %3 ms  %4 fps  people %5\n")
             .arg(rc::toString(s.ai.health.status)).arg(QString::fromStdString(s.ai.modelName)).arg(s.ai.avgInferMs, 0, 'f', 0)
             .arg(s.ai.fps, 0, 'f', 1).arg(s.ai.last.detections.size());
    for (std::size_t i = 0; i < s.ai.last.groundMeters.size() && i < 3; ++i)
        t += QString("       #%1 fwd %2 m  right %3 m\n").arg(i + 1).arg(s.ai.last.groundMeters[i].x, 0, 'f', 1).arg(s.ai.last.groundMeters[i].y, 0, 'f', 1);
    info_->setText(t);
}
