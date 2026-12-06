#pragma once
// Small custom widgets for rc_qt. Plain QPainter only (no OpenGL, no QML) so it stays light over VNC.
#include "ai/AiService.h"

#include <QImage>
#include <QPixmap>
#include <QWidget>
#include <memory>
#include <opencv2/core.hpp>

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
class CameraView : public QWidget {
public:
    explicit CameraView(QWidget* parent = nullptr);
    void setFrame(std::shared_ptr<const cv::Mat> frame);
    void setDetections(const rc::ai::AiResult& result, bool aiOk, bool showDistance = true);
    void setOverlay(const QString& text) { overlay_ = text; }   // small caption at the bottom-left
    void setMessage(const QString& msg) { message_ = msg; }

protected:
    void paintEvent(QPaintEvent*) override;

private:
    std::shared_ptr<const cv::Mat> frame_;
    QImage image_;
    rc::ai::AiResult result_;
    bool aiOk_ = false, showDistance_ = true;
    QString message_, overlay_;
};

// Static map image with the car (GPS + heading) and detections projected from camera ground metres.
class MiniMap : public QWidget {
public:
    explicit MiniMap(QWidget* parent = nullptr);
    bool loadMap(const QString& path, double nwLat, double nwLon, double seLat, double seLon);
    // headingDeg < 0: unknown (arrow replaced by a dot).
    void setState(bool fix, double lat, double lon, double headingDeg, const std::vector<cv::Point2f>& groundMeters,
                  const QString& gpsLabel);

protected:
    void paintEvent(QPaintEvent*) override;

private:
    QPointF toPixel(double lat, double lon, const QRectF& area) const;
    QPixmap map_;
    double nwLat_ = 0, nwLon_ = 0, seLat_ = 0, seLon_ = 0;
    bool fix_ = false;
    double lat_ = 0, lon_ = 0, heading_ = -1;
    std::vector<cv::Point2f> people_;
    QString label_;
};

}  // namespace rcui
