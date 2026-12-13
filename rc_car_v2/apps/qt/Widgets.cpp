#include "Widgets.h"

#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QPolygonF>
#include <algorithm>
#include <chrono>
#include <cmath>

namespace rcui {
namespace {

using rc::fusion::AebState;

QColor aebColour(AebState a) {
    switch (a) {
        case AebState::Braking: return {230, 50, 40};
        case AebState::Hold: return {240, 170, 40};
        case AebState::Armed: return {60, 200, 110};
        case AebState::Off: break;
    }
    return {120, 120, 120};
}

QColor trackColour(const rc::fusion::TrackOut& t) {
    QColor c = (t.flags & rc::fusion::kTrkLocked)       ? QColor(40, 170, 255)
               : (t.flags & rc::fusion::kTrkInCorridor) ? QColor(255, 80, 60)
               : (t.flags & rc::fusion::kTrkConfirmed)  ? QColor(255, 200, 60)
                                                        : QColor(200, 200, 200);
    if (!(t.flags & rc::fusion::kTrkFresh)) c.setAlpha(110);   // coasting (no measurement within 300 ms)
    return c;
}

}  // namespace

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

void CameraView::setTracks(const rc::fusion::WorldState& w, std::vector<QPointF> corridor, std::vector<Arrow> arrows,
                           bool showDistance) {
    tracks_ = true;
    world_ = w;
    corridor_ = std::move(corridor);
    arrows_ = std::move(arrows);
    showDistance_ = showDistance;
}

QRectF CameraView::imageRect() const {
    const QSizeF target = QSizeF(image_.size()).scaled(size(), Qt::KeepAspectRatio);
    return {(width() - target.width()) / 2, (height() - target.height()) / 2, target.width(), target.height()};
}

void CameraView::mousePressEvent(QMouseEvent* e) {
    if (e->button() != Qt::LeftButton || !onClick || image_.isNull() || !tracks_ || world_.frameW == 0) {
        QWidget::mousePressEvent(e);
        return;
    }
    const QRectF dst = imageRect();
    const QPointF pos = e->position();
    if (!dst.contains(pos)) return;
    onClick(QPointF((pos.x() - dst.left()) * world_.frameW / dst.width(), (pos.y() - dst.top()) * world_.frameH / dst.height()));
}

void CameraView::paintTracks(QPainter& p, const QRectF& dst) {
    const auto& w = world_;
    if (w.frameW == 0 || w.frameH == 0) return;
    const double sx = dst.width() / w.frameW, sy = dst.height() / w.frameH;
    auto map = [&](double x, double y) { return QPointF(dst.left() + x * sx, dst.top() + y * sy); };
    p.save();
    p.setClipRect(dst);
    p.setRenderHint(QPainter::Antialiasing);
    if (corridor_.size() >= 3 && w.aeb != AebState::Off) {   // AEB corridor on the ground
        QPolygonF poly;
        for (const QPointF& c : corridor_) poly << map(c.x(), c.y());
        const QColor col = aebColour(w.aeb);
        QColor fill = col;
        fill.setAlpha(w.aeb == AebState::Braking ? 90 : 30);
        p.setPen(QPen(col, 2, Qt::DashLine));
        p.setBrush(fill);
        p.drawPolygon(poly);
    }
    for (const Arrow& a : arrows_) {   // ground velocity (1 s) from the foot point
        p.setPen(QPen(QColor(120, 230, 255), 2));
        p.drawLine(map(a.from.x(), a.from.y()), map(a.to.x(), a.to.y()));
    }
    QFont f = font();
    f.setBold(true);
    p.setFont(f);
    for (int i = 0; i < w.count; ++i) {
        const auto& t = w.tracks[static_cast<std::size_t>(i)];
        const bool confirmed = t.flags & rc::fusion::kTrkConfirmed, locked = t.flags & rc::fusion::kTrkLocked;
        if (!confirmed && !(t.flags & rc::fusion::kTrkFresh)) continue;
        const QColor col = trackColour(t);
        const QRectF r(map(t.x1, t.y1), map(t.x2, t.y2));
        p.setBrush(Qt::NoBrush);
        p.setPen(QPen(col, locked ? 3 : 2, confirmed ? Qt::SolidLine : Qt::DashLine));
        p.drawRect(r);
        QString label = QString("#%1").arg(t.id);
        if (locked) label = "LOCK " + label;
        if (showDistance_ && (t.flags & rc::fusion::kTrkGround)) {
            label += QString(" %1±%2 m").arg(t.range, 0, 'f', 1).arg(t.sigmaRange, 0, 'f', 1);
            if (t.ttc > 0.f && t.ttc < 10.f) label += QString(" TTC %1 s").arg(t.ttc, 0, 'f', 1);
        } else if (t.flags & rc::fusion::kTrkTruncated) {
            label += " CLOSE";
        }
        const QRectF tag(r.left(), std::max(dst.top(), r.top() - 18), p.fontMetrics().horizontalAdvance(label) + 8, 18);
        QColor bg = col;
        bg.setAlpha(std::min(220, col.alpha() + 60));
        p.fillRect(tag, bg);
        p.setPen(locked || (t.flags & rc::fusion::kTrkInCorridor) ? Qt::white : Qt::black);
        p.drawText(tag, Qt::AlignCenter, label);
    }
    p.restore();
}

void CameraView::paintEvent(QPaintEvent*) {
    const auto t0 = std::chrono::steady_clock::now();
    QPainter p(this);
    p.fillRect(rect(), Qt::black);
    if (image_.isNull()) {
        p.setPen(QColor(200, 200, 200));
        p.drawText(rect(), Qt::AlignCenter, message_.isEmpty() ? QStringLiteral("NO CAMERA FRAME") : message_);
        return;
    }
    const QRectF dst = imageRect();
    p.drawImage(dst, image_);
    if (tracks_) {
        paintTracks(p, dst);
        if (onPainted) onPainted(std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    if (!overlay_.isEmpty()) {
        const QRectF r(dst.left() + 6, dst.bottom() - 26, p.fontMetrics().horizontalAdvance(overlay_) + 12, 20);
        p.fillRect(r, QColor(0, 0, 0, 170));
        p.setPen(QColor(240, 200, 80));
        p.drawText(r, Qt::AlignCenter, overlay_);
    }
    if (tracks_ || !aiOk_ || result_.frameSize.width <= 0) return;   // V3: tracks replace the raw detections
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

void MiniMap::setWorld(const rc::fusion::WorldState& w, double curvature, bool valid) {
    world_ = w;
    curvature_ = std::isfinite(curvature) ? curvature : 0.0;
    worldValid_ = valid;
}

void MiniMap::paintRadar(QPainter& p) {
    p.fillRect(rect(), QColor(18, 22, 26));
    const double scale = std::max(1.0, std::min((height() - 30.0) / 6.0, width() / 7.0));   // px per metre: 6 m ahead
    const QPointF ego(width() / 2.0, height() - 16.0);
    auto at = [&](double x, double y) { return QPointF(ego.x() + y * scale, ego.y() - x * scale); };   // x fwd, y right
    p.setBrush(Qt::NoBrush);
    for (const double r : {1.0, 2.0, 3.0, 5.0}) {
        p.setPen(QPen(QColor(70, 80, 92), 1));
        p.drawEllipse(ego, r * scale, r * scale);
        p.setPen(QColor(130, 140, 150));
        p.drawText(at(r, 0.0) + QPointF(4, 12), QString("%1 m").arg(r, 0, 'f', 0));
    }
    if (world_.aeb != AebState::Off) {
        const QColor col = aebColour(world_.aeb);
        QColor fill = col;
        fill.setAlpha(world_.aeb == AebState::Braking ? 90 : 30);
        p.setPen(QPen(col, 1, Qt::DashLine));
        p.setBrush(fill);
        p.drawRect(QRectF(at(world_.corridorLength, -world_.corridorHalfWidth), at(0.0, world_.corridorHalfWidth)).normalized());
        p.setBrush(Qt::NoBrush);
    }
    {   // predicted path: 2 s at the current speed (at least 1 m), constant curvature
        const double len = std::max(1.0, std::abs(static_cast<double>(world_.ego.v)) * 2.0), k = curvature_;
        QPainterPath path(ego);
        for (int i = 1; i <= 24; ++i) {
            const double s = len * i / 24.0;
            const double x = std::abs(k) < 1e-4 ? s : std::sin(k * s) / k;
            const double y = std::abs(k) < 1e-4 ? 0.0 : (1.0 - std::cos(k * s)) / k;
            path.lineTo(at(x, y));
        }
        p.setPen(QPen(QColor(80, 170, 255), 2, Qt::DashLine));
        p.drawPath(path);
    }
    for (int i = 0; i < world_.count; ++i) {
        const auto& t = world_.tracks[static_cast<std::size_t>(i)];
        if (!(t.flags & rc::fusion::kTrkGround)) continue;
        const QPointF q = at(t.gx, t.gy);
        const QColor col = trackColour(t);
        p.setPen(QPen(col, 2));
        p.drawLine(q, at(t.gx + t.gvx, t.gy + t.gvy));
        p.setBrush(col);
        p.drawEllipse(q, 5, 5);
        p.setBrush(Qt::NoBrush);
        if (t.flags & rc::fusion::kTrkLocked) p.drawEllipse(q, 10, 10);
        p.drawText(q + QPointF(8, -6), QString("#%1").arg(t.id));
    }
    QPainterPath car;   // ego
    car.moveTo(ego + QPointF(0, -12));
    car.lineTo(ego + QPointF(8, 6));
    car.lineTo(ego + QPointF(-8, 6));
    car.closeSubpath();
    p.setPen(QPen(Qt::white, 1));
    p.setBrush(QColor(40, 140, 255));
    p.drawPath(car);
    p.setPen(QColor(230, 230, 230));
    p.drawText(QRectF(6, 4, width() - 12, 20), Qt::AlignLeft | Qt::AlignVCenter,
               QString("RADAR  v %1 m/s  %2").arg(world_.ego.v, 0, 'f', 2).arg(label_.isEmpty() ? QString() : "GPS " + label_));
}

void MiniMap::paintEvent(QPaintEvent*) {
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing);
    if (worldValid_ && (radarForced_ || !fix_)) {
        paintRadar(p);
        return;
    }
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
