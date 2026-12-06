#include "MapManager.h"

#include <algorithm>
#include <cmath>
#include <iostream>

namespace {
// 현장에서 손으로 맞춘 지도 오프셋(원본 픽셀 기준). 지도 경계값이 조금 어긋난 것을 보정하던 값.
constexpr int kOffsetX = -7;
constexpr int kOffsetY = 28;
constexpr double kMetersPerDegLat = 111139.0;
}  // namespace

bool MapManager::loadMap(const std::string& mapPath, int maxHeight) {
    cv::Mat img = cv::imread(mapPath);
    if (img.empty()) {
        std::cerr << "[Map] failed to load map image: " << mapPath << std::endl;
        return false;
    }
    scale_ = 1.0;
    if (maxHeight > 0 && img.rows > maxHeight) {
        scale_ = static_cast<double>(maxHeight) / img.rows;
        cv::resize(img, base_, cv::Size(), scale_, scale_, cv::INTER_AREA);
    } else {
        base_ = img;
    }
    trajectory_.clear();
    return true;
}

void MapManager::setMapGeoBounds(GeoPoint topLeft, GeoPoint bottomRight) {
    topLeft_ = topLeft;
    bottomRight_ = bottomRight;
}

bool MapManager::calibrateCameraToMeters(const std::vector<cv::Point2f>& camPoints,
                                         const std::vector<cv::Point2f>& groundMeterPoints) {
    if (camPoints.size() < 4 || camPoints.size() != groundMeterPoints.size()) {
        std::cerr << "[Map] homography needs at least 4 matching point pairs" << std::endl;
        return false;
    }
    H_ = cv::findHomography(camPoints, groundMeterPoints);
    calibrated_ = !H_.empty();
    if (!calibrated_) std::cerr << "[Map] homography computation failed" << std::endl;
    return calibrated_;
}

cv::Point2f MapManager::transformToRelativeMeters(const cv::Point2f& camPixel) const {
    if (!calibrated_) return {0.0f, 0.0f};
    std::vector<cv::Point2f> src{camPixel}, dst;
    cv::perspectiveTransform(src, dst, H_);
    return dst.empty() ? cv::Point2f(0.0f, 0.0f) : dst[0];
}

MapManager::GeoPoint MapManager::calculateTargetGeo(const GeoPoint& car, double headingDeg, const cv::Point2f& rel) {
    const double h = headingDeg * M_PI / 180.0;
    const double forward = rel.x, right = rel.y;
    const double dN = forward * std::cos(h) - right * std::sin(h);
    const double dE = forward * std::sin(h) + right * std::cos(h);
    return {car.lat + dN / kMetersPerDegLat,
            car.lon + dE / (kMetersPerDegLat * std::cos(car.lat * M_PI / 180.0))};
}

cv::Point MapManager::geoToMapPixel(const GeoPoint& p) const {
    if (base_.empty()) return {0, 0};
    const double xr = (p.lon - topLeft_.lon) / (bottomRight_.lon - topLeft_.lon);
    const double yr = (topLeft_.lat - p.lat) / (topLeft_.lat - bottomRight_.lat);
    const int px = static_cast<int>(xr * base_.cols + kOffsetX * scale_);
    const int py = static_cast<int>(yr * base_.rows + kOffsetY * scale_);
    return {std::clamp(px, 0, base_.cols - 1), std::clamp(py, 0, base_.rows - 1)};
}

cv::Mat MapManager::draw(const GeoPoint* car, bool hasHeading, double headingDeg,
                         const std::vector<PersonMarker>& persons, const std::string& banner) {
    if (base_.empty()) return cv::Mat();
    cv::Mat img = base_.clone();

    if (car) {
        // 궤적: 일정 거리 이상 움직였을 때만 점을 추가, 최대 150개
        if (trajectory_.empty() || std::abs(trajectory_.back().lat - car->lat) > 0.000008 ||
            std::abs(trajectory_.back().lon - car->lon) > 0.000008) {
            trajectory_.push_back(*car);
            if (trajectory_.size() > 150) trajectory_.erase(trajectory_.begin());
        }
        if (trajectory_.size() > 1) {
            std::vector<cv::Point> pts;
            pts.reserve(trajectory_.size());
            for (const auto& g : trajectory_) pts.push_back(geoToMapPixel(g));
            cv::polylines(img, pts, false, cv::Scalar(0, 165, 255), 2, cv::LINE_8);
        }

        const cv::Point c = geoToMapPixel(*car);
        if (hasHeading) {                                      // 진행 방향 화살표 (지도는 북쪽이 위)
            const double h = headingDeg * M_PI / 180.0;
            const cv::Point tip(c.x + static_cast<int>(std::lround(22 * std::sin(h))),
                                c.y - static_cast<int>(std::lround(22 * std::cos(h))));
            cv::arrowedLine(img, c, tip, cv::Scalar(255, 0, 0), 2, cv::LINE_AA, 0, 0.35);
        }
        cv::circle(img, c, 7, cv::Scalar(255, 0, 0), -1);
        cv::circle(img, c, 9, cv::Scalar(255, 255, 255), 2);
        cv::putText(img, "RC CAR", cv::Point(c.x + 10, c.y + 4), cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(255, 0, 0), 2);

        for (std::size_t i = 0; i < persons.size(); ++i) {
            const cv::Point p = geoToMapPixel(persons[i].geo);
            cv::circle(img, p, 6, cv::Scalar(0, 0, 255), -1);
            cv::circle(img, p, 8, cv::Scalar(0, 0, 0), 1);
            char label[32];
            std::snprintf(label, sizeof(label), "P%zu %.1fm", i + 1, static_cast<double>(persons[i].distanceM));
            cv::putText(img, label, cv::Point(p.x + 8, p.y - 4), cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(0, 0, 255), 1);
        }
    }
    if (!banner.empty())
        cv::putText(img, banner, cv::Point(12, 24), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 0, 255), 2);
    return img;
}
