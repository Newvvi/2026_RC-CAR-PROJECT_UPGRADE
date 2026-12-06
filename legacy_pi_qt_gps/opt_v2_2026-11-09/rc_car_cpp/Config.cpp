#include "Config.h"

#include <iostream>

void printUsage() {
    std::cout <<
R"(사용법: ./rc_app [옵션]

입력
  --video FILE          카메라 대신 영상 파일 사용(반복 재생)      --video-fast  속도 조절 없이 재생
  --size WxH            캡처 크기 (기본 448x336)                   --fps N       캡처 FPS (기본 30)
  --cam-pipeline nv12|bgr   카메라 파이프라인 (기본 nv12 = 원본)
AI
  --model FILE|none     ONNX 모델 (기본 S1_HN2_U8_E7_320_Q3Q4_INT8.onnx)
  --conf F  --nms F     신뢰도/NMS 임계값 (기본 0.25 / 0.50)
  --ai-threads N        ONNX 연산 스레드 (기본 2)   --ai-spin 0|1  유휴 스핀 대기 (기본 0)
  --cv-threads N        OpenCV 스레드 (기본 1)
장치
  --gps SPEC            none | phone[:IP[:PORT]] | serial[:DEV[:BAUD]]   (기본 none)
                          예) --gps phone:10.40.202.172:5000   --gps serial:/dev/ttyACM0:38400
  --no-vehicle          모터/서보를 구동하지 않는 연습 모드 (책상 위 테스트)
  --no-imu              IMU 없이 실행
  --mag-decl DEG        자기 편각 보정(동쪽 +, 기본 -8.0 = 서울 약 8°W)   --imu-yaw DEG  IMU 장착 각도 보정
조작
  --lease-ms N          W/S 주행 허가 시간(ms). 키를 떼면 이 시간 뒤 정지. 0이면 토글(원본 방식). 기본 600
  --accel PCT_PER_SEC   가속 제한(%/초). 기본 0 = 즉시
화면
  --no-gui              창 없이 터미널 한 줄 상태만 표시 (SSH 전용)
  --dump-ui FILE.png    1초마다 화면 저장        --map FILE  지도 이미지 (기본 map.jpg)
기타
  -h, --help

키: W/S 주행(누르는 동안), 방향키 가능  A/D 조향  X 중앙  Space 정지  +/- 속도  R 정지+중앙
    P 사진 저장  V 녹화 시작/종료  ESC 비상정지  Q 종료  (Ctrl+C도 안전하게 종료)
)";
}

namespace {

bool needValue(int argc, char** argv, int i, std::string& error) {
    if (i + 1 >= argc) {
        error = std::string("값이 필요합니다: ") + argv[i];
        return false;
    }
    return true;
}

}  // namespace

bool parseArgs(int argc, char** argv, Config& c, std::string& error) {
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto value = [&](std::string& out) { if (!needValue(argc, argv, i, error)) return false; out = argv[++i]; return true; };
            std::string v;
            if (a == "-h" || a == "--help") c.help = true;
            else if (a == "--video") { if (!value(c.video)) return false; }
            else if (a == "--video-fast") c.videoFast = true;
            else if (a == "--size") {
                if (!value(v)) return false;
                const auto x = v.find('x');
                if (x == std::string::npos) { error = "--size는 WxH 형식입니다 (예: 448x336)"; return false; }
                c.width = std::stoi(v.substr(0, x));
                c.height = std::stoi(v.substr(x + 1));
                if (c.width < 64 || c.height < 64) { error = "--size가 너무 작습니다"; return false; }
            }
            else if (a == "--fps") { if (!value(v)) return false; c.fps = std::stoi(v); }
            else if (a == "--cam-pipeline") {
                if (!value(c.camPipeline)) return false;
                if (c.camPipeline != "nv12" && c.camPipeline != "bgr") { error = "--cam-pipeline은 nv12 또는 bgr"; return false; }
            }
            else if (a == "--model") { if (!value(c.model)) return false; }
            else if (a == "--conf") { if (!value(v)) return false; c.conf = std::stof(v); }
            else if (a == "--nms") { if (!value(v)) return false; c.nms = std::stof(v); }
            else if (a == "--ai-threads") { if (!value(v)) return false; c.aiThreads = std::stoi(v); }
            else if (a == "--ai-spin") { if (!value(v)) return false; c.aiSpin = (std::stoi(v) != 0); }
            else if (a == "--cv-threads") { if (!value(v)) return false; c.cvThreads = std::stoi(v); }
            else if (a == "--gps") { if (!value(v)) return false; if (!GpsSpec::parse(v, c.gps, error)) return false; }
            else if (a == "--no-vehicle") c.useVehicle = false;
            else if (a == "--no-imu") c.useImu = false;
            else if (a == "--mag-decl") { if (!value(v)) return false; c.magDeclinationDeg = std::stod(v); }
            else if (a == "--imu-yaw") { if (!value(v)) return false; c.imuYawOffsetDeg = std::stod(v); }
            else if (a == "--lease-ms") { if (!value(v)) return false; c.leaseMs = std::stoi(v); }
            else if (a == "--accel") { if (!value(v)) return false; c.accelPctPerSec = std::stod(v); }
            else if (a == "--no-gui") c.gui = false;
            else if (a == "--dump-ui") { if (!value(c.dumpUi)) return false; }
            else if (a == "--map") { if (!value(c.mapPath)) return false; }
            else { error = "알 수 없는 옵션: " + a; return false; }
        }
    } catch (const std::exception&) {
        error = "숫자 값이 올바르지 않습니다";
        return false;
    }
    return true;
}
