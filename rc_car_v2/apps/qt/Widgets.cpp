#include "Widgets.h"

#include <QPainter>
#include <QPainterPath>
#include <algorithm>
#include <cmath>

namespace rcui {

// ---------------------------------------------------------------- StatusLamp
StatusLamp::StatusLamp(const QString& name, QWidget* parent) : QWidget(parent), name_(name) {}

QSize StatusLamp::minimumSizeHint() const {
    const QFontMetrics fm(font());
    return {fm.horizontalAdvance(name_ + QStringLiteral("  DISABLED")) + fm.height() * 2, fm.height() * 2};
}
QSize StatusLamp::sizeHint() const { return minimumSizeHint(); }

void StatusLamp::setState(const QColor& colour, const QString& text, const QString& tooltip) {
    if (colour == colour_ && text == text_ && tooltip == toolTip()) return;
    colour_ = colour;
    text_ = text;
    setToolTip(tooltip);
    update();
}

void StatusLamp::paintEvent(QPaintEvent*) {
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing);
    const int d = fontMetrics().height(), cy = height() / 2;   // everything scales with the font
    p.setPen(QPen(colour_.darker(160), 1.5));
    p.setBrush(colour_);
    p.drawEllipse(QPoint(d, cy), d * 45 / 100, d * 45 / 100);
    QFont f = font();
    f.setBold(true);
    p.setFont(f);
    p.setPen(palette().text().color());
    p.drawText(QRect(d * 2, 0, width() - d * 2, height()), Qt::AlignVCenter | Qt::AlignLeft,
               name_ + "  " + text_);
}

// ---------------------------------------------------------------- BarGauge
BarGauge::BarGauge(const QString& title, double min, double max, double zero, const QString& unit, QWidget* parent)
    : QWidget(parent), title_(title), unit_(unit), min_(min), max_(max), zero_(zero) {
}

QSize BarGauge::minimumSizeHint() const { return {120, static_cast<int>(fontMetrics().height() * 2.4)}; }
QSize BarGauge::sizeHint() const { return {300, static_cast<int>(fontMetrics().height() * 2.6)}; }

void BarGauge::setValue(double v, double setpoint) {
    if (v == value_ && ((std::isnan(setpoint) && std::isnan(set_)) || setpoint == set_)) return;
    value_ = v;
    set_ = setpoint;
    update();
}

void BarGauge::setRange(double min, double max, double zero) {
    min_ = min;
    max_ = max;
    zero_ = zero;
    update();
}

void BarGauge::paintEvent(QPaintEvent*) {
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing);
    const int th = fontMetrics().height() + 2;
    const QRectF bar(4, th, width() - 8, std::max(8.0, height() - th - 4.0));
    auto xOf = [&](double v) {
        const double span = std::max(1e-9, max_ - min_);
        return bar.left() + bar.width() * std::clamp((v - min_) / span, 0.0, 1.0);
    };
    p.setPen(Qt::NoPen);
    p.setBrush(palette().alternateBase().color().darker(115));
    p.drawRoundedRect(bar, 4, 4);
    const double x0 = xOf(zero_), x1 = xOf(value_);
    p.setBrush(QColor(60, 160, 90));
    p.drawRect(QRectF(std::min(x0, x1), bar.top(), std::abs(x1 - x0), bar.height()));
    p.setPen(QPen(palette().text().color(), 1));
    p.drawLine(QPointF(x0, bar.top() - 3), QPointF(x0, bar.bottom() + 3));
    if (!std::isnan(set_)) {   // setpoint tick
        p.setPen(QPen(QColor(230, 160, 30), 2));
        p.drawLine(QPointF(xOf(set_), bar.top() - 3), QPointF(xOf(set_), bar.bottom() + 3));
    }
    p.setPen(palette().text().color());
    p.drawText(QRectF(4, 0, width() - 8, th), Qt::AlignVCenter | Qt::AlignLeft, title_);
    p.drawText(QRectF(4, 0, width() - 8, th), Qt::AlignVCenter | Qt::AlignRight,
               QString::number(value_, 'f', 0) + unit_);
}

// ---------------------------------------------------------------- CameraView
CameraView::CameraView(QWidget* parent) : QWidget(parent) {
    setMinimumSize(200, 150);
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
    setAttribute(Qt::WA_OpaquePaintEvent);
}

void CameraView::setFrame(std::shared_ptr<const cv::Mat> frame) {
    if (!frame || frame->empty() || frame->type() != CV_8UC3) return;
    frame_ = std::move(frame);   // keeps the pixels alive for the QImage that wraps them
    image_ = QImage(frame_->data, frame_->cols, frame_->rows, static_cast<qsizetype>(frame_->step),
                    QImage::Format_BGR888);
}

void CameraView::setDetections(const rc::ai::AiResult& result, bool aiOk, bool showDistance) {
    result_ = result;
    aiOk_ = aiOk;
    showDistance_ = showDistance;
}

void CameraView::paintEvent(QPaintEvent*) {
    QPainter p(this);
    p.fillRect(rect(), Qt::black);
    if (image_.isNull()) {
        p.setPen(QColor(200, 200, 200));
        p.drawText(rect(), Qt::AlignCenter, message_.isEmpty() ? QStringLiteral("NO CAMERA FRAME") : message_);
        return;
    }
    const QSizeF target = QSizeF(image_.size()).scaled(size(), Qt::KeepAspectRatio);
    const QRectF dst((width() - target.width()) / 2, (height() - target.height()) / 2, target.width(), target.height());
    p.drawImage(dst, image_);
    if (!overlay_.isEmpty()) {
        const QRectF r(dst.left() + 6, dst.bottom() - 26, p.fontMetrics().horizontalAdvance(overlay_) + 12, 20);
        p.fillRect(r, QColor(0, 0, 0, 170));
        p.setPen(QColor(240, 200, 80));
        p.drawText(r, Qt::AlignCenter, overlay_);
    }
    if (!aiOk_ || result_.frameSize.width <= 0) return;
    const double sx = dst.width() / result_.frameSize.width, sy = dst.height() / result_.frameSize.height;
    QFont f = font();
    f.setBold(true);
    p.setFont(f);
    for (std::size_t i = 0; i < result_.detections.size(); ++i) {
        const auto& d = result_.detections[i];
        const QRectF r(dst.left() + d.box.x * sx, dst.top() + d.box.y * sy, d.box.width * sx, d.box.height * sy);
        p.setPen(QPen(QColor(255, 80, 60), 2));
        p.setBrush(Qt::NoBrush);
        p.drawRect(r);
        QString label = QString::number(d.score, 'f', 2);
        if (showDistance_ && i < result_.groundMeters.size())
            label += QString("  %1 m").arg(std::hypot(result_.groundMeters[i].x, result_.groundMeters[i].y), 0, 'f', 1);
        const QRectF tag(r.left(), std::max(dst.top(), r.top() - 18), p.fontMetrics().horizontalAdvance(label) + 8, 18);
        p.fillRect(tag, QColor(255, 80, 60));
        p.setPen(Qt::white);
        p.drawText(tag, Qt::AlignCenter, label);
    }
}

// ---------------------------------------------------------------- MiniMap
MiniMap::MiniMap(QWidget* parent) : QWidget(parent) {
    setMinimumSize(200, 150);
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
}

bool MiniMap::loadMap(const QString& path, double nwLat, double nwLon, double seLat, double seLon) {
    nwLat_ = nwLat;
    nwLon_ = nwLon;
    seLat_ = seLat;
    seLon_ = seLon;
    return map_.load(path);
}

void MiniMap::setState(bool fix, double lat, double lon, double headingDeg, const std::vector<cv::Point2f>& groundMeters,
                       const QString& gpsLabel) {
    fix_ = fix;
    lat_ = lat;
    lon_ = lon;
    heading_ = headingDeg;
    people_ = groundMeters;
    label_ = gpsLabel;
}

QPointF MiniMap::toPixel(double lat, double lon, const QRectF& a) const {
    const double fx = (lon - nwLon_) / (seLon_ - nwLon_), fy = (nwLat_ - lat) / (nwLat_ - seLat_);
    return {a.left() + a.width() * fx, a.top() + a.height() * fy};
}

void MiniMap::paintEvent(QPaintEvent*) {
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing);
    p.fillRect(rect(), QColor(30, 30, 34));
    QRectF area = rect();
    if (!map_.isNull()) {
        const QSizeF t = QSizeF(map_.size()).scaled(size(), Qt::KeepAspectRatio);
        area = QRectF((width() - t.width()) / 2, (height() - t.height()) / 2, t.width(), t.height());
        p.drawPixmap(area, map_, QRectF(map_.rect()));
    }
    const bool inBounds = fix_ && lat_ <= nwLat_ + 0.002 && lat_ >= seLat_ - 0.002 && lon_ >= nwLon_ - 0.002 &&
                          lon_ <= seLon_ + 0.002;
    if (!fix_) {
        p.fillRect(QRectF(area.left(), area.bottom() - 28, area.width(), 28), QColor(0, 0, 0, 170));
        p.setPen(QColor(240, 200, 80));
        p.drawText(QRectF(area.left(), area.bottom() - 28, area.width(), 28), Qt::AlignCenter,
                   label_ == "NO_GPS" ? "NO_GPS - plug in a USB GPS receiver" : "GPS " + label_);
        return;
    }
    const QPointF c = toPixel(lat_, lon_, area);
    // detections: x forward, y right (metres) -> N/E offsets -> degrees -> pixels
    if (heading_ >= 0) {
        const double h = heading_ * M_PI / 180.0, mLat = 111320.0, mLon = 111320.0 * std::cos(lat_ * M_PI / 180.0);
        for (const auto& g : people_) {
            const double north = g.x * std::cos(h) - g.y * std::sin(h), east = g.x * std::sin(h) + g.y * std::cos(h);
            const QPointF q = toPixel(lat_ + north / mLat, lon_ + east / mLon, area);
            p.setPen(QPen(Qt::white, 1));
            p.setBrush(QColor(255, 80, 60));
            p.drawEllipse(q, 5, 5);
        }
    }
    p.setPen(QPen(Qt::white, 2));
    p.setBrush(QColor(40, 140, 255));
    if (heading_ >= 0) {
        p.save();
        p.translate(c);
        p.rotate(heading_);
        QPainterPath arrow;
        arrow.moveTo(0, -13);
        arrow.lineTo(8, 9);
        arrow.lineTo(0, 4);
        arrow.lineTo(-8, 9);
        arrow.closeSubpath();
        p.drawPath(arrow);
        p.restore();
    } else {
        p.drawEllipse(c, 7, 7);
    }
    if (!inBounds) {
        p.setPen(QColor(240, 200, 80));
        p.drawText(QRectF(area.left(), area.top(), area.width(), 24), Qt::AlignCenter, "position outside the map area");
    }
}

}  // namespace rcui
