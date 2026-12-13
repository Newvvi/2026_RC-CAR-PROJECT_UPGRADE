#pragma once
// Small custom widgets for rc_qt. Plain QPainter only (no OpenGL, no QML) so it stays light over VNC.
#include "ai/AiService.h"
#include "fusion/WorldState.h"

#include <QImage>
#include <QPixmap>
#include <QPointF>
#include <QWidget>
#include <functional>
#include <memory>
#include <opencv2/core.hpp>
#include <vector>

namespace rcui {

// Round lamp + caption. Colour is set by the caller (green/amber/red/grey).
class StatusLamp : public QWidget {
public:
    explicit StatusLamp(const QString& name, QWidget* parent = nullptr);
    void setState(const QColor& colour, const QString& text, const QString& tooltip);
    QSize sizeHint() const override;
    QSize minimumSizeHint() const override;

protected:
    void paintEvent(QPaintEvent*) override;

private:
    QString name_, text_;
    QColor colour_{90, 90, 90};
};

// Horizontal bar for a value in [min,max] with a marker at `zero` (speed: 0, steering: centre).
class BarGauge : public QWidget {
public:
    BarGauge(const QString& title, double min, double max, double zero, const QString& unit, QWidget* parent = nullptr);
    void setValue(double v, double setpoint = qQNaN());
    void setRange(double min, double max, double zero);
    void setTitle(const QString& t) { if (t != title_) { title_ = t; update(); } }
    QSize sizeHint() const override;
    QSize minimumSizeHint() const override;

protected:
    void paintEvent(QPaintEvent*) override;

private:
    QString title_, unit_;
    double min_, max_, zero_, value_ = 0, set_ = qQNaN();
};

// Latest camera frame + detection boxes (scaled to the widget, aspect preserved).
// V3: with rc-pfc the tracks are drawn instead of the raw detections (ID, r +- sigma, TTC, ground velocity arrow,
// lock marker) together with the AEB corridor; a left click reports the frame pixel (target lock).
class CameraView : public QWidget {
public:
    struct Arrow {
        QPointF from, to;   // frame px
    };
    explicit CameraView(QWidget* parent = nullptr);
    void setFrame(std::shared_ptr<const cv::Mat> frame);
    void setDetections(const rc::ai::AiResult& result, bool aiOk, bool showDistance = true);
    void setOverlay(const QString& text) { overlay_ = text; }   // small caption at the bottom-left
    void setMessage(const QString& msg) { message_ = msg; }
    // V3: corridor polygon and velocity arrows in frame px (empty = not drawn).
    void setTracks(const rc::fusion::WorldState& w, std::vector<QPointF> corridor, std::vector<Arrow> arrows,
                   bool showDistance);
    void clearTracks() { tracks_ = false; }
    std::function<void(QPointF framePx)> onClick;   // left click on the image
    std::function<void(float ms)> onPainted;        // paint time (Profiler GUI stage)

protected:
    void paintEvent(QPaintEvent*) override;
    void mousePressEvent(QMouseEvent* e) override;

private:
    QRectF imageRect() const;
    void paintTracks(QPainter& p, const QRectF& dst);

    std::shared_ptr<const cv::Mat> frame_;
    QImage image_;
    rc::ai::AiResult result_;
    bool aiOk_ = false, showDistance_ = true;
    QString message_, overlay_;
    bool tracks_ = false;
    rc::fusion::WorldState world_;
    std::vector<QPointF> corridor_;
    std::vector<Arrow> arrows_;
};

// Static map image with the car (GPS + heading) and detections projected from camera ground metres.
class MiniMap : public QWidget {
public:
    explicit MiniMap(QWidget* parent = nullptr);
    bool loadMap(const QString& path, double nwLat, double nwLon, double seLat, double seLon);
    // headingDeg < 0: unknown (arrow replaced by a dot).
    void setState(bool fix, double lat, double lon, double headingDeg, const std::vector<cv::Point2f>& groundMeters,
                  const QString& gpsLabel);
    // V3 RADAR view (ego-centred: range rings 1/2/3/5 m, tracks with velocity, AEB corridor, predicted path arc).
    // Shown when forced, or automatically without a GPS fix while rc-pfc runs. curvature: 1/m, + = right.
    void setWorld(const rc::fusion::WorldState& w, double curvature, bool valid);
    void setRadar(bool forced) { radarForced_ = forced; }
    bool radarForced() const { return radarForced_; }

protected:
    void paintEvent(QPaintEvent*) override;

private:
    QPointF toPixel(double lat, double lon, const QRectF& area) const;
    void paintRadar(QPainter& p);
    rc::fusion::WorldState world_;
    double curvature_ = 0.0;
    bool worldValid_ = false, radarForced_ = false;
    QPixmap map_;
    double nwLat_ = 0, nwLon_ = 0, seLat_ = 0, seLon_ = 0;
    bool fix_ = false;
    double lat_ = 0, lon_ = 0, heading_ = -1;
    std::vector<cv::Point2f> people_;
    QString label_;
};

}  // namespace rcui
