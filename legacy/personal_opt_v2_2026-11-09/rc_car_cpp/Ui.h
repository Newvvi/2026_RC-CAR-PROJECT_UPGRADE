#pragma once
// 한 창에 카메라(+검출 박스) / 상태 패널 / 지도를 합쳐서 그린다. (원본은 창 2개 + imshow 2회)
#include "AiWorker.h"
#include "Bno055.h"
#include "GpsSource.h"
#include "Vehicle.h"

#include <opencv2/opencv.hpp>
#include <string>

constexpr int kHudHeight = 176;     // 카메라 영상 아래 상태 패널 높이

struct HudData {
    VehicleController::State vehicle;

    double camFps = 0.0;
    bool camStalled = false;
    bool aiEnabled = false, aiReady = false, aiFailed = false;
    double aiFps = 0.0, aiMs = 0.0, aiLatencyMs = -1.0;
    int persons = 0;

    bool gpsEnabled = false;
    std::string gpsDescription;
    GpsFix gps;
    double gpsAgeS = -1.0;
    GpsService::Stats gpsStats;
    double speedMps = -1.0;
    std::string speedSource;

    bool imuEnabled = false, imuOk = false;
    double headingMag = 0.0, headingTrue = 0.0, pitch = 0.0, roll = 0.0;
    Bno055::Calibration cal{0, 0, 0, 0};
    int imuErrors = 0;

    bool recording = false;
    std::string recordName;
    std::string notice;
};

// cam: 현재 카메라 프레임(수정하지 않음). det: 최근 검출 결과(오래됐으면 detFresh=false). map: 이미 그려진 지도(없어도 됨)
cv::Mat composeUi(const cv::Mat& cam, const DetectionResult& det, bool detFresh, const cv::Mat& map, const HudData& hud);

// --no-gui 일 때 터미널에 찍을 한 줄 요약
std::string hudOneLine(const HudData& hud);
