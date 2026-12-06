#pragma once
#include "GpsSource.h"

#include <string>

// 명령행 옵션. 기본값은 방학 때 최종 데모와 같은 동작을 낸다(단, GPS는 기본 none: 휴대폰이 없어도 실행되도록).
struct Config {
    // 입력
    std::string video;                 // 비어 있으면 실제 카메라, 값이 있으면 영상 파일(반복 재생)
    bool videoFast = false;            // 영상 파일을 속도 조절 없이 재생
    int width = 448, height = 336, fps = 30;
    std::string camPipeline = "nv12";  // nv12(원본) | bgr(ISP가 BGR 직접 출력, 실험용)

    // AI
    std::string model = "S1_HN2_U8_E7_320_Q3Q4_INT8.onnx";   // "none"이면 AI 끔
    float conf = 0.25f, nms = 0.50f;
    int aiThreads = 2;
    bool aiSpin = false;               // ONNX Runtime 유휴 스레드 스핀 대기 (false가 CPU를 덜 씀)
    int cvThreads = 1;                 // OpenCV 내부 스레드 수 (작은 이미지에서는 1이 유리한 경우가 많음)

    // 장치
    bool useVehicle = true;            // false면 모터를 건드리지 않는 연습 모드
    bool useImu = true;
    GpsSpec gps;
    double magDeclinationDeg = -8.0;   // 자기 편각(동쪽 +). 서울은 2026년 기준 약 8°W(±0.5°). heading_진북 = heading_자북 + 편각
    double imuYawOffsetDeg = 0.0;      // IMU가 차량 전방과 어긋나 붙어 있을 때 보정

    // 조작
    int leaseMs = 600;                 // 0이면 원본처럼 W/S 토글 방식
    double accelPctPerSec = 0.0;

    // 화면
    bool gui = true;
    std::string dumpUi;                // 지정하면 1초마다 화면을 이 파일로 저장 (SSH/헤드리스 점검용)
    std::string mapPath = "map.jpg";

    bool help = false;
};

bool parseArgs(int argc, char** argv, Config& config, std::string& error);
void printUsage();
