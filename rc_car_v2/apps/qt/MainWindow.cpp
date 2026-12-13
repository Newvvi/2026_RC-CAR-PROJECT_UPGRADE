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
#include <QStatusBar>
#include <QTimer>
#include <QVBoxLayout>
#include <QAbstractItemView>
#include <algorithm>
#include <cmath>
#include <QResizeEvent>

using rc::DeviceStatus;
using rc::fusion::PolicyMode;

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
    if (rc::PfcLoop* pf = core_.pfc()) {   // V3 controls
        auto* row1 = new QHBoxLayout;
        policy_ = new QComboBox;
        policy_->setFocusPolicy(Qt::NoFocus);
        policy_->addItems({"MANUAL", "SAFETY_STOP", "PERSON_FOLLOW"});   // index = PolicyMode
        policy_->setToolTip("1 MANUAL  2 SAFETY_STOP (AEB)  3 PERSON_FOLLOW (needs a locked target and F held)");
        connect(policy_, &QComboBox::activated, this, [this](int i) { setPolicy(static_cast<PolicyMode>(i)); });
        followBtn_ = makeButton("HOLD TO FOLLOW (F)", "PERSON_FOLLOW deadman: the car follows only while this is held");
        auto* lock = makeButton("Lock (T)", "lock the nearest confirmed person ahead (or click a box in the camera view)");
        auto* unlock = makeButton("Unlock (U)");
        row1->addWidget(new QLabel("Policy"));
        row1->addWidget(policy_, 1);
        row1->addWidget(followBtn_, 2);
        row1->addWidget(lock);
        row1->addWidget(unlock);
        right->addLayout(row1);
        auto* row2 = new QHBoxLayout;
        roiBtn_ = makeButton("ROI (R)", "high-resolution crop around the locked target on some frames");
        csvBtn_ = makeButton("CSV (G)", "telemetry CSV to ~/rc_logs/<session>/telemetry.csv");
        recBtn_ = makeButton("REC (V)", "record the camera to ~/rc_logs/<session>/video.mkv");
        radarBtn_ = makeButton("Radar (N)", "ego-centred radar view instead of the map");
        for (auto* b : {roiBtn_, csvBtn_, recBtn_, radarBtn_}) {
            b->setCheckable(true);
            row2->addWidget(b);
        }
        right->addLayout(row2);
        mode_ = new QLabel;
        mode_->setWordWrap(true);
        right->addWidget(mode_);
        // A click that only activates the window does not arm the deadman (press again once it is active).
        connect(followBtn_, &QPushButton::pressed, this, [this] { followBtnArmed_ = isActiveWindow(); });
        connect(followBtn_, &QPushButton::released, this, [this] { followBtnArmed_ = false; });
        connect(lock, &QPushButton::clicked, this, [pf] { pf->lockNearest(); });
        connect(unlock, &QPushButton::clicked, this, [pf] { pf->unlock(); });
        connect(roiBtn_, &QPushButton::clicked, this, [this](bool on) { core_.setRoi(on); });
        connect(csvBtn_, &QPushButton::clicked, this, [this](bool on) { core_.telemetry().setCsv(on); });
        connect(recBtn_, &QPushButton::clicked, this, [this](bool on) { core_.telemetry().setRecording(on); });
        connect(radarBtn_, &QPushButton::clicked, this, [this](bool on) {
            map_->setRadar(on);
            map_->update();
        });
        camera_->onClick = [this](QPointF px) { lockAt(px); };
    }
    camera_->onPainted = [this](float ms) { core_.profiler()->record(rc::telemetry::Stage::Gui, ms); };
    stats_ = new QLabel;
    stats_->setFont(QFontDatabase::systemFont(QFontDatabase::FixedFont));
    statusBar()->addPermanentWidget(stats_, 1);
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
        connect(fwd_, &QPushButton::clicked, this, [this] { notifyManual(); toggleDrive(+1); });
        connect(rev_, &QPushButton::clicked, this, [this] { notifyManual(); toggleDrive(-1); });
    } else {
        connect(fwd_, &QPushButton::pressed, this, [this] { notifyManual(); setHeld(+1, true); heldButton_ = fwd_; });
        connect(fwd_, &QPushButton::released, this, [this] { setHeld(+1, false); });
        connect(rev_, &QPushButton::pressed, this, [this] { notifyManual(); setHeld(-1, true); heldButton_ = rev_; });
        connect(rev_, &QPushButton::released, this, [this] { setHeld(-1, false); });
    }
    connect(left_, &QPushButton::clicked, this, [this, &vehicle] { notifyManual(); vehicle.steerBy(-vehicle.config().steerStep); });
    connect(right_, &QPushButton::clicked, this, [this, &vehicle] { notifyManual(); vehicle.steerBy(+vehicle.config().steerStep); });
    connect(centre, &QPushButton::clicked, this, [this, &vehicle] { notifyManual(); vehicle.steerCenter(); });
    connect(stop, &QPushButton::clicked, this, [this] { notifyManual(); releaseAll(); });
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
    if (rc::PfcLoop* pf = core_.pfc()) {   // V3: follow deadman and forward intent for the AEB
        if (followReleasePending_ && now >= followReleaseAt_) {
            followReleasePending_ = false;
            followKey_ = false;
        }
        if (followKey_ && now > followUntil_) followKey_ = false;   // lost key-up (VNC drop, swallowed event)
        const double idle = core_.config().ui.idleStopS;
        if (followBtnArmed_ && idle > 0 && std::chrono::duration<double>(now - lastInput_).count() > idle) {
            followBtnArmed_ = false;   // a held mouse button sends nothing: a dropped VNC session must not keep it held
            note_ = QString("FOLLOW released: no input for %1 s (move the mouse while holding)").arg(idle, 0, 'f', 0);
            noteUntil_ = now + std::chrono::seconds(8);
        }
        pf->setDeadman(followKey_ || (followBtnArmed_ && followBtn_->isDown()));
        if (fwdKeyReleasePending_ && now >= fwdKeyReleaseAt_) {
            fwdKeyReleasePending_ = false;
            fwdKey_ = false;
        }
        if (fwdKey_ && now > fwdKeyUntil_) fwdKey_ = false;   // lost key-up
        // The AEB re-arms only after forward was released. That must follow the physical key/button: held_ drops
        // when a blocked drive fails, and a key held through an AEB event must never restart the car.
        pf->setForwardHeld(latch_ ? held_ == +1 : (fwdKey_ || fwd_->isDown()));
    }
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

void MainWindow::notifyManual() {
    if (rc::PfcLoop* pf = core_.pfc()) pf->notifyManualInput();
}

void MainWindow::setPolicy(PolicyMode m) {
    if (rc::PfcLoop* pf = core_.pfc()) pf->requestPolicy(m);
}

void MainWindow::lockAt(QPointF px) {
    rc::PfcLoop* pf = core_.pfc();
    if (!pf) return;
    const rc::fusion::TrackOut* best = nullptr;   // the smallest confirmed box under the click
    for (int i = 0; i < world_.count; ++i) {
        const auto& t = world_.tracks[static_cast<std::size_t>(i)];
        if (!(t.flags & rc::fusion::kTrkConfirmed) || px.x() < t.x1 || px.x() > t.x2 || px.y() < t.y1 || px.y() > t.y2) continue;
        if (!best || (t.x2 - t.x1) * (t.y2 - t.y1) < (best->x2 - best->x1) * (best->y2 - best->y1)) best = &t;
    }
    if (best) {
        pf->lockTrack(best->id);
    } else {
        note_ = "click: no confirmed person there";
        noteUntil_ = std::chrono::steady_clock::now() + std::chrono::seconds(3);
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
    followKey_ = false;   // focus loss, Space, STOP, close: the follow deadman drops too
    followReleasePending_ = false;
    followBtnArmed_ = false;
    fwdKey_ = false;
    fwdKeyReleasePending_ = false;
    if (rc::PfcLoop* pf = core_.pfc()) {   // now, not at the next control tick (none after closeEvent)
        pf->setDeadman(false);
        pf->setForwardHeld(false);
    }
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
            notifyManual();
            fwdKey_ = true;
            fwdKeyReleasePending_ = false;
            // lost key-up only: longer than any initial key-repeat delay, so AEB never sees a release while held
            fwdKeyUntil_ = std::chrono::steady_clock::now() + std::chrono::milliseconds(1200);
            if (!latch_) setHeld(+1, true); else if (!repeat) toggleDrive(+1);
            break;
        case Qt::Key_S: case Qt::Key_Down:
            notifyManual();
            if (!latch_) setHeld(-1, true); else if (!repeat) toggleDrive(-1);
            break;
        case Qt::Key_A: case Qt::Key_Left: notifyManual(); v.steerBy(-v.config().steerStep); break;
        case Qt::Key_D: case Qt::Key_Right: notifyManual(); v.steerBy(+v.config().steerStep); break;
        case Qt::Key_X: if (!repeat) { notifyManual(); v.steerCenter(); } break;
        case Qt::Key_J: moveMount(-1, 0); break;
        case Qt::Key_L: moveMount(+1, 0); break;
        case Qt::Key_I: moveMount(0, +1); break;
        case Qt::Key_K: moveMount(0, -1); break;
        case Qt::Key_C: if (!repeat) core_.drive().mountCenter(); break;
        case Qt::Key_Space: if (!repeat) { notifyManual(); releaseAll(); } break;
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
        // ---- V3
        case Qt::Key_F:   // follow deadman: held (auto-repeat refreshes it), released with the same debounce
            followKey_ = true;
            followReleasePending_ = false;
            followUntil_ = std::chrono::steady_clock::now() + std::chrono::milliseconds(800);
            break;
        case Qt::Key_1: if (!repeat) setPolicy(PolicyMode::Manual); break;
        case Qt::Key_2: if (!repeat) setPolicy(PolicyMode::SafetyStop); break;
        case Qt::Key_3: if (!repeat) setPolicy(PolicyMode::PersonFollow); break;
        case Qt::Key_T: if (!repeat && core_.pfc()) core_.pfc()->lockNearest(); break;
        case Qt::Key_U: if (!repeat && core_.pfc()) core_.pfc()->unlock(); break;
        case Qt::Key_R: if (!repeat) core_.setRoi(!core_.roiEnabled()); break;
        case Qt::Key_G: if (!repeat) core_.telemetry().setCsv(!core_.telemetry().csvOn()); break;
        case Qt::Key_V: if (!repeat) core_.telemetry().setRecording(!core_.telemetry().recordingOn()); break;
        case Qt::Key_N:
            if (!repeat) {
                map_->setRadar(!map_->radarForced());
                if (radarBtn_) radarBtn_->setChecked(map_->radarForced());
                map_->update();
            }
            break;
        default: QMainWindow::keyPressEvent(e); return;
    }
}

void MainWindow::keyReleaseEvent(QKeyEvent* e) {
    if (e->key() == Qt::Key_F) {   // V3 follow deadman: hold semantics in both drive modes
        if (!e->isAutoRepeat()) {
            followReleasePending_ = true;
            followReleaseAt_ = std::chrono::steady_clock::now() + std::chrono::milliseconds(60);
        }
        return;
    }
    if (e->isAutoRepeat() || latch_) return;   // latch mode ignores releases; X11 sends release+press pairs while repeating
    switch (e->key()) {
        // Debounced: some VNC stacks send unflagged release+press pairs while a key repeats.
        case Qt::Key_W: case Qt::Key_Up:
            fwdKeyReleasePending_ = true;
            fwdKeyReleaseAt_ = std::chrono::steady_clock::now() + std::chrono::milliseconds(60);
            if (held_ == +1) { releaseDir_ = +1; releaseAt_ = std::chrono::steady_clock::now() + std::chrono::milliseconds(60); }
            break;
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
    if (!s.pfc)
        for (std::size_t i = 0; i < s.ai.last.groundMeters.size() && i < 3; ++i)
            t += QString("       #%1 fwd %2 m  right %3 m\n").arg(i + 1).arg(s.ai.last.groundMeters[i].x, 0, 'f', 1).arg(s.ai.last.groundMeters[i].y, 0, 'f', 1);
    refreshV3(s, distValid, t);
    info_->setText(t);
}

void MainWindow::refreshV3(const rc::SystemSnapshot& s, bool distValid, QString& t) {
    using rc::telemetry::Stage;
    namespace fu = rc::fusion;
    auto st = [&](Stage k) {
        const auto& x = s.stages[static_cast<std::size_t>(k)];
        return x.count ? QString::number(x.ema, 'f', x.ema < 1.f ? 2 : (x.ema < 10.f ? 1 : 0)) : QStringLiteral("-");
    };
    QString cpu;
    for (int i = 0; i < s.sys.nCpu; ++i) cpu += (i ? "/" : "") + QString::number(qRound(s.sys.cpuPct[static_cast<std::size_t>(i)]));
    stats_->setText(QString("Cap %1 | Age %2 | Pre %3 | Inf %4 | Post %5 | Trk %6 | Ctl %7 | E2E %8 ms | AI %9 Hz | CPU %10% | %11\u00b0C | THR %12%13")
                        .arg(st(Stage::Cap), st(Stage::Age), st(Stage::Pre), st(Stage::Infer), st(Stage::Post), st(Stage::Track),
                             st(Stage::Ctrl), st(Stage::E2ESensor))
                        .arg(s.ai.fps, 0, 'f', 1)
                        .arg(cpu.isEmpty() ? QStringLiteral("-") : cpu)
                        .arg(s.sys.tempC >= 0.f ? QString::number(s.sys.tempC, 'f', 1) : QStringLiteral("-"))
                        .arg(QString::fromStdString(rc::telemetry::describeThrottled(s.sys.throttled)))
                        .arg(s.telemetry.empty() ? QString() : "  |  " + QString::fromStdString(s.telemetry)));
    if (!s.pfc || !policy_) {   // no rc-pfc: V2 view
        camera_->clearTracks();
        return;
    }
    world_ = s.world;
    const fu::WorldState& w = s.world;

    // camera overlay: AEB corridor and ground velocity arrows through the calibration (frame px)
    std::vector<QPointF> corridor;
    std::vector<rcui::CameraView::Arrow> arrows;
    const auto& proj = core_.projector();
    const cv::Size fs(w.frameW, w.frameH);
    if (distValid && w.calibValid && proj.ready() && fs.width > 0) {
        const float hw = w.corridorHalfWidth, len = w.corridorLength;
        const float pts[4][2] = {{0.3f, -hw}, {len, -hw}, {len, hw}, {0.3f, hw}};
        for (const auto& q : pts) {
            float u = 0.f, v = 0.f;
            if (proj.toPixel(q[0], q[1], fs, u, v)) corridor.emplace_back(u, v);
        }
        if (corridor.size() != 4) corridor.clear();
        for (int i = 0; i < w.count; ++i) {
            const auto& k = w.tracks[static_cast<std::size_t>(i)];
            if (!(k.flags & fu::kTrkGround) || !(k.flags & fu::kTrkConfirmed) || std::hypot(k.gvx, k.gvy) < 0.15f) continue;
            float u0 = 0.f, v0 = 0.f, u1 = 0.f, v1 = 0.f;
            if (proj.toPixel(k.gx, k.gy, fs, u0, v0) && proj.toPixel(k.gx + k.gvx, k.gy + k.gvy, fs, u1, v1))
                arrows.push_back({QPointF(u0, v0), QPointF(u1, v1)});
        }
    }
    camera_->setTracks(w, std::move(corridor), std::move(arrows), distValid);

    // radar: path curvature from the servo angle (pure-pursuit inverse), straight when uncalibrated
    const auto& pc = core_.config().pfc.pursuit;
    double curvature = 0.0;
    if (pc.wheelbase > 0.0 && pc.gainDegPerRad > 0.0)
        curvature = std::tan((s.drive.vehicle.steering - pc.center) / pc.gainDegPerRad) / pc.wheelbase;
    map_->setWorld(w, curvature, true);

    // mode line, controls
    QString m = fu::toString(w.policy);
    if (w.policy == PolicyMode::PersonFollow) m += QString(" \u00b7 %1").arg(fu::toString(w.follow));
    if (w.aeb != fu::AebState::Off) m += QString(" \u00b7 AEB %1").arg(fu::toString(w.aeb));
    if (w.requested != w.policy) m += QString("  (requested %1)").arg(fu::toString(w.requested));
    if (w.reason[0]) m += "\n" + QString::fromUtf8(w.reason);
    const char* colour = w.aeb == fu::AebState::Braking ? "#e0453a"
                         : w.policy == PolicyMode::PersonFollow ? "#3aa0ff"
                         : w.policy == PolicyMode::SafetyStop ? "#3cc46e" : "#b0b0b0";
    mode_->setText(m);
    mode_->setStyleSheet(QString("font-weight:bold;color:%1;").arg(colour));
    const int idx = static_cast<int>(w.requested);
    if (policy_->currentIndex() != idx && !policy_->view()->isVisible()) policy_->setCurrentIndex(idx);
    followBtn_->setStyleSheet(w.deadman ? "background:#1f6fd1;color:white;font-weight:bold;" : "");
    roiBtn_->setChecked(s.roi);
    csvBtn_->setChecked(s.csv);
    recBtn_->setChecked(s.recording);

    // info text
    t += QString("PFC  %1  AEB %2  d_stop %3 m  v %4\u00b1%5 m/s%6\n")
             .arg(fu::toString(w.policy), fu::toString(w.aeb))
             .arg(w.dStop, 0, 'f', 2)
             .arg(w.ego.v, 0, 'f', 2)
             .arg(w.ego.sigmaV, 0, 'f', 2)
             .arg(w.ego.imuOk ? "" : "  (no IMU)");
    const fu::TrackOut* tg = w.lockedId ? w.find(w.lockedId) : nullptr;
    if (tg && (tg->flags & fu::kTrkGround) && distValid)
        t += QString("TGT  #%1  %2 m \u00b1%3  bearing %4\u00b0  r' %5 m/s%6\n")
                 .arg(tg->id)
                 .arg(tg->range, 0, 'f', 2)
                 .arg(tg->sigmaRange, 0, 'f', 2)
                 .arg(tg->bearingDeg, 0, 'f', 0)
                 .arg(tg->rangeRate, 0, 'f', 2)
                 .arg(tg->ttc > 0.f ? QString("  TTC %1 s").arg(tg->ttc, 0, 'f', 1) : QString());
    else if (tg)
        t += QString("TGT  #%1  (no ground position)\n").arg(tg->id);
    int confirmed = 0;
    for (int i = 0; i < w.count; ++i) confirmed += (w.tracks[static_cast<std::size_t>(i)].flags & fu::kTrkConfirmed) ? 1 : 0;
    t += QString("TRK  %1 tracks, %2 confirmed   AI age %3 ms\n")
             .arg(w.count)
             .arg(confirmed)
             .arg(w.perceptionAgeMs >= 0.f ? QString::number(w.perceptionAgeMs, 'f', 0) : QStringLiteral("-"));
}
