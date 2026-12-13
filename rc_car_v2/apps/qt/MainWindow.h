#pragma once
#include "Widgets.h"
#include "app/AppCore.h"

#include <QMainWindow>
#include <chrono>

class QComboBox;
class QGridLayout;
class QLabel;
class QPushButton;
class QTimer;

class MainWindow : public QMainWindow {
public:
    explicit MainWindow(rc::AppCore& core);

protected:
    void keyPressEvent(QKeyEvent* e) override;
    void keyReleaseEvent(QKeyEvent* e) override;
    void changeEvent(QEvent* e) override;
    void focusOutEvent(QFocusEvent* e) override;
    void hideEvent(QHideEvent* e) override;
    void resizeEvent(QResizeEvent* e) override;
    bool eventFilter(QObject* obj, QEvent* e) override;   // any user input refreshes the idle-stop timer
    void closeEvent(QCloseEvent* e) override;

private:
    void controlTick();   // 50 ms: heartbeat + hold-to-drive
    void refresh();       // repaintHz: snapshot -> widgets
    void releaseAll();    // drop held direction + stop (focus loss, Space, close)
    void setHeld(int direction, bool on);
    void toggleDrive(int direction);   // latch mode: same/opposite key stops, otherwise start running
    QPushButton* makeButton(const QString& text, const QString& tip = {});
    static QColor colourOf(rc::DeviceStatus s);

    rc::AppCore& core_;
    using Tp = std::chrono::steady_clock::time_point;
    bool latch_ = true;
    Tp lastInput_{};               // last user input (key/mouse) - VNC-drop guard for latch mode
    QString note_;                 // transient banner message (e.g. idle stop)
    Tp noteUntil_{};
    void moveMount(double dPan, double dTilt);
    void relayout();   // row/column weights for wide vs tall windows
    QGridLayout* grid_ = nullptr;
    QWidget* controls_ = nullptr;
    int layoutMode_ = -1;   // 0 wide, 1 tall
    double fontPt_ = 0;
    rcui::BarGauge *panGauge_, *tiltGauge_;
    int held_ = 0;                 // +1 forward, -1 reverse, 0 none (last pressed wins)
    QPushButton* heldButton_ = nullptr;   // non-null while the hold comes from a mouse button
    Tp holdUntil_{};               // dead-man deadline: refreshed by key presses/auto-repeat, or while the button is down
    Tp releaseAt_{};               // debounced key release (release+press pairs while repeating)
    int releaseDir_ = 0;
    std::uint64_t shownFrame_ = 0;

    rcui::CameraView* camera_;
    rcui::MiniMap* map_;
    rcui::StatusLamp *lampGps_, *lampImu_, *lampMotor_, *lampCam_, *lampAi_;
    rcui::BarGauge *speedGauge_, *steerGauge_;
    QLabel *info_, *banner_;
    QComboBox* models_;
    QPushButton *fwd_, *rev_;
    QTimer *controlTimer_, *refreshTimer_;

    // ---- V3: policy, follow deadman, target lock, ROI/CSV/REC toggles, stage status bar
    void notifyManual();   // manual drive/steer input: ends (or cancels) PERSON_FOLLOW
    void setPolicy(rc::fusion::PolicyMode m);
    void lockAt(QPointF framePx);
    void refreshV3(const rc::SystemSnapshot& s, bool distValid, QString& info);
    QComboBox* policy_ = nullptr;
    QPushButton *followBtn_ = nullptr, *roiBtn_ = nullptr, *csvBtn_ = nullptr, *recBtn_ = nullptr, *radarBtn_ = nullptr;
    QLabel *mode_ = nullptr, *stats_ = nullptr;
    bool followKey_ = false, followReleasePending_ = false;   // F held (same debounce as hold-to-drive)
    bool followBtnArmed_ = false;   // pressed while the window was active; releaseAll() disarms it
    Tp followUntil_{}, followReleaseAt_{};
    // Physical forward key (hold mode) for the AEB release rule. Not held_: that drops when a blocked drive fails.
    bool fwdKey_ = false, fwdKeyReleasePending_ = false;
    Tp fwdKeyUntil_{}, fwdKeyReleaseAt_{};
    rc::fusion::WorldState world_;   // last refresh, for click-to-lock
};
