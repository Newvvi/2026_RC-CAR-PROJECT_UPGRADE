#pragma once
#include <opencv2/opencv.hpp>

#include <string>
#include <vector>

// 위성지도 위에 차량/사람 위치를 그리고, 카메라 픽셀 -> 차량 기준 미터 변환(호모그래피)을 담당한다.
class MapManager {
public:
    struct GeoPoint {
        double lat;
        double lon;
    };

    // maxHeight > 0 이면 화면용으로 한 번만 축소해서 보관한다(매 프레임 축소하지 않음).
    bool loadMap(const std::string& mapPath, int maxHeight = 0);
    void setMapGeoBounds(GeoPoint topLeft, GeoPoint bottomRight);   // 원본 지도의 NW/SE 위경도
    cv::Size mapSize() const { return base_.size(); }

    bool calibrateCameraToMeters(const std::vector<cv::Point2f>& camPoints,
                                 const std::vector<cv::Point2f>& groundMeterPoints);
    // 반환: x = 전방(m), y = 우측(m)
    cv::Point2f transformToRelativeMeters(const cv::Point2f& camPixel) const;

    // headingDeg: 진북 기준 시계방향 각도
    static GeoPoint calculateTargetGeo(const GeoPoint& car, double headingDeg, const cv::Point2f& relMeters);
    cv::Point geoToMapPixel(const GeoPoint& p) const;

    struct PersonMarker {
        GeoPoint geo;
        float distanceM;
    };
    // car == nullptr 이면 GPS 대기 화면. hasHeading=false면 방향 화살표를 그리지 않는다.
    cv::Mat draw(const GeoPoint* car, bool hasHeading, double headingDeg,
                 const std::vector<PersonMarker>& persons, const std::string& banner);

    void clearTrajectory() { trajectory_.clear(); }

    static constexpr float kMinPersonRangeM = 0.1f;    // 이 범위 밖의 투영값은 지도에 그리지 않음
    static constexpr float kMaxPersonRangeM = 15.0f;

private:
    bool calibrated_ = false;
    cv::Mat base_;
    double scale_ = 1.0;
    GeoPoint topLeft_{0, 0}, bottomRight_{0, 0};
    cv::Mat H_;
    std::vector<GeoPoint> trajectory_;
};
