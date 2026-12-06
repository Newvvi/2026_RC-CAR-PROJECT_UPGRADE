// RC카 사람 검출 + 지도 표시 (v2: 안전 종료 / GPS 교체 가능 / 한 창 UI / 부하 감소)
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "AiWorker.h"
#include "Bno055.h"
#include "Config.h"
#include "GpsSource.h"
#include "I2CDevice.h"
#include "MapManager.h"
#include "TerminalInput.h"
#include "Ui.h"
#include "Vehicle.h"
#include "util.h"

namespace {

std::atomic<bool> g_stop{false};
void onSignal(int) { g_stop = true; }

// 운동장 위성지도의 NW/SE 위경도 (원본 데모 값)
const MapManager::GeoPoint kMapNW{37.587197, 127.097464};
const MapManager::GeoPoint kMapSE{37.586367, 127.098331};

// 바닥 기준점: 448x336 프레임 기준 픽셀 <-> 전방/우측 미터 (원본 데모 값). 다른 해상도면 비율로 환산한다.
const std::vector<cv::Point2f> kCalibPixels = {{133.f, 259.f}, {315.f, 259.f}, {189.f, 147.f}, {259.f, 147.f}};
const std::vector<cv::Point2f> kCalibMeters = {{1.f, -0.5f}, {1.f, 0.5f}, {3.f, -0.5f}, {3.f, 0.5f}};
constexpr double kCalibBaseW = 448.0, kCalibBaseH = 336.0;

double wrap360(double deg) {
    deg = std::fmod(deg, 360.0);
    return deg < 0 ? deg + 360.0 : deg;
}

// 카메라 또는 영상 파일
class FrameSource {
public:
    bool open(const Config& cfg, std::string& description) {
        size_ = cv::Size(cfg.width, cfg.height);
        if (!cfg.video.empty()) {
            if (!cap_.open(cfg.video)) return false;
            isVideo_ = true;
            fast_ = cfg.videoFast;
            const double f = cap_.get(cv::CAP_PROP_FPS);
            period_ = std::chrono::duration<double>(1.0 / (f > 1.0 ? f : cfg.fps));
            next_ = Clock::now();
            description = "video " + cfg.video;
            return true;
        }
        std::vector<std::pair<std::string, std::string>> candidates;
        if (cfg.camPipeline == "bgr") candidates.push_back({"libcamera BGR", makePipelineBgr(cfg.width, cfg.height, cfg.fps)});
        candidates.push_back({"libcamera NV12", makePipeline(cfg.width, cfg.height, cfg.fps)});
        for (const auto& c : candidates) {
            if (cap_.open(c.second, cv::CAP_GSTREAMER) && warmUp()) { description = c.first; return true; }
            cap_.release();
            std::cerr << "[Camera] pipeline failed: " << c.first << std::endl;
        }
        std::cerr << "[Camera] trying V4L2 index 0" << std::endl;
        if (cap_.open(0, cv::CAP_V4L2)) {
            cap_.set(cv::CAP_PROP_FRAME_WIDTH, cfg.width);
            cap_.set(cv::CAP_PROP_FRAME_HEIGHT, cfg.height);
            cap_.set(cv::CAP_PROP_FPS, cfg.fps);
            if (warmUp()) { description = "V4L2"; return true; }
        }
        return false;
    }

    bool read(cv::Mat& out) {
        if (!isVideo_) return cap_.read(out) && !out.empty();
        if (!fast_) {
            std::this_thread::sleep_until(next_);
            next_ += std::chrono::duration_cast<Clock::duration>(period_);
            if (next_ < Clock::now()) next_ = Clock::now();
        }
        if (!cap_.read(out) || out.empty()) {          // 파일 끝: 처음부터 다시
            cap_.set(cv::CAP_PROP_POS_FRAMES, 0);
            if (!cap_.read(out) || out.empty()) return false;
        }
        if (out.size() != size_) {
            cv::Mat resized;
            cv::resize(out, resized, size_);
            out = resized;
        }
        return true;
    }

    cv::Size size() const { return size_; }

private:
    bool warmUp() {                                    // 첫 프레임 확인 + 자동 노출 안정화(약 1초)
        cv::Mat f;
        for (int i = 0; i < 30; ++i) {
            if (!cap_.read(f) || f.empty()) { if (i > 10) return false; }
        }
        return !f.empty();
    }

    cv::VideoCapture cap_;
    cv::Size size_;
    bool isVideo_ = false, fast_ = false;
    std::chrono::duration<double> period_{1.0 / 30.0};
    Clock::time_point next_{};
};

enum : int { kKeyEsc = 27 };

// 터미널 키 읽기. 방향키(ESC [ A/B/C/D)는 W/S/D/A로 바꾸고, 단독 ESC는 kKeyEsc.
int readTerminalKey(TerminalInput& kb) {
    const int c = kb.readKey(0);
    if (c != 27) return c;
    const int c1 = kb.readKey(3);
    if (c1 != '[' && c1 != 'O') return kKeyEsc;
    switch (kb.readKey(3)) {
        case 'A': return 'w';
        case 'B': return 's';
        case 'C': return 'd';
        case 'D': return 'a';
        default: return -1;
    }
}

int run(const Config& cfg) {
    // ------------------------------------------------------------ 지도/캘리브레이션
    MapManager map;
    if (!map.loadMap(cfg.mapPath, cfg.height + kHudHeight)) throw std::runtime_error("지도 이미지를 열 수 없음: " + cfg.mapPath);
    map.setMapGeoBounds(kMapNW, kMapSE);
    {
        std::vector<cv::Point2f> px;
        for (const auto& p : kCalibPixels)
            px.emplace_back(static_cast<float>(p.x * cfg.width / kCalibBaseW), static_cast<float>(p.y * cfg.height / kCalibBaseH));
        if (!map.calibrateCameraToMeters(px, kCalibMeters)) throw std::runtime_error("카메라-바닥 캘리브레이션 실패");
    }

    // ------------------------------------------------------------ 입력/센서
    FrameSource source;
    std::string cameraDesc;
    if (!source.open(cfg, cameraDesc)) throw std::runtime_error("카메라(또는 영상)를 열 수 없음");

    const bool aiEnabled = (cfg.model != "none");
    if (aiEnabled && !std::ifstream(cfg.model).good()) throw std::runtime_error("모델 파일을 찾을 수 없음: " + cfg.model);

    std::unique_ptr<I2cDevice> imuI2c;
    std::unique_ptr<Bno055> imu;
    if (cfg.useImu) {
        try {
            imuI2c = std::make_unique<I2cDevice>(0x28);
            imu = std::make_unique<Bno055>(*imuI2c);
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string("IMU(BNO055) 초기화 실패: ") + e.what() + "  (IMU 없이 쓰려면 --no-imu)");
        }
    }

    GpsService gps(makeGpsSource(cfg.gps));
    gps.start();

    FrameHub hub;
    ResultBoard board;
    AiOptions ai;
    ai.modelPath = cfg.model;
    ai.conf = cfg.conf;
    ai.nms = cfg.nms;
    ai.threads = cfg.aiThreads;
    ai.spin = cfg.aiSpin;
    AiWorker aiWorker(hub, board, map, ai);
    if (aiEnabled) aiWorker.start();

    std::unique_ptr<TerminalInput> keyboard;
    try {
        keyboard = std::make_unique<TerminalInput>();
    } catch (const std::exception& e) {
        std::cerr << "[Input] 터미널 키 입력 없음 (" << e.what() << "). 창에서만 조작할 수 있습니다." << std::endl;
    }

    bool gui = cfg.gui;
    if (gui && !std::getenv("DISPLAY") && !std::getenv("WAYLAND_DISPLAY")) {
        // SSH 세션에는 화면 정보가 없다. 창을 만들려다 프로그램이 죽는 것을 막기 위해 미리 전환한다.
        std::cerr << "[UI] DISPLAY가 없어 --no-gui 로 전환합니다. (HDMI 화면에 띄우려면: DISPLAY=:0 ./rc_app ...)" << std::endl;
        gui = false;
    }
    if (gui) {
        try {
            cv::namedWindow("RC Car", cv::WINDOW_AUTOSIZE);
        } catch (const cv::Exception& e) {
            std::cerr << "[UI] 창을 만들 수 없어 --no-gui 로 전환합니다 (" << e.msg << ")" << std::endl;
            gui = false;
        }
    }

    // 차량은 마지막에 만든다 -> 어떤 경로로 끝나든 가장 먼저 정지/정리된다.
    VehicleConfig vc;
    vc.leaseMs = cfg.leaseMs;
    vc.accelPctPerSec = cfg.accelPctPerSec;
    std::unique_ptr<DriveOutput> drive;
    try {
        drive = cfg.useVehicle ? makeHardwareDrive() : makeNullDrive();
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("차량 구동부(Robot HAT) 초기화 실패: ") + e.what() + "  (모터 없이 연습하려면 --no-vehicle)");
    }
    VehicleController vehicle(std::move(drive), vc);
    vehicle.start();

    std::cout << "== RC Car v2 ==\n"
              << "camera : " << cameraDesc << " " << cfg.width << "x" << cfg.height << "\n"
              << "AI     : " << (aiEnabled ? cfg.model : "off") << " threads=" << cfg.aiThreads << " spin=" << cfg.aiSpin
              << " cv-threads=" << cfg.cvThreads << "\n"
              << "GPS    : " << gps.description() << "\n"
              << "vehicle: " << vehicle.state().output << (cfg.leaseMs > 0 ? " (hold-to-drive, lease " + std::to_string(cfg.leaseMs) + "ms)" : " (toggle)") << "\n"
              << "IMU    : " << (imu ? "BNO055" : "off") << "\n"
              << "키: W/S 주행  A/D 조향  Space 정지  X 중앙  +/- 속도  P 사진  V 녹화  ESC 비상정지  Q 종료" << std::endl;

    // ------------------------------------------------------------ 메인 루프
    const bool wantDump = !cfg.dumpUi.empty();
    std::uint64_t frameId = 0;
    Clock::time_point lastFrameAt = Clock::now(), fpsStart = lastFrameAt, lastMapDraw{}, lastDump{}, lastTerm{}, lastCal{};
    int fpsCount = 0;
    double camFps = 0.0;
    bool camStalled = false;

    Bno055::Tilt tilt{0, 0, 0};
    Bno055::Calibration cal{0, 0, 0, 0};
    bool imuOk = false;
    int imuErrors = 0, imuConsecutive = 0;
    double headingTrue = 0.0;

    cv::VideoWriter writer;
    bool recording = false;
    std::string recordName, notice;
    Clock::time_point noticeAt{};
    cv::Mat mapImg;
    cv::Mat lastFrame;
    bool quit = false;

    auto setNotice = [&](const std::string& t) { notice = t; noticeAt = Clock::now(); };

    auto handleKey = [&](int key) {
        switch (key) {
            case 'w': case 'W': vehicle.drive(+1); break;
            case 's': case 'S': vehicle.drive(-1); break;
            case ' ': vehicle.stop(); break;
            case 'a': case 'A': vehicle.steerBy(-vc.steerStep); break;
            case 'd': case 'D': vehicle.steerBy(+vc.steerStep); break;
            case 'x': case 'X': vehicle.steerCenter(); break;
            case '+': case '=': vehicle.changeSpeedSetting(+vc.speedStep); break;
            case '-': case '_': vehicle.changeSpeedSetting(-vc.speedStep); break;
            case 'r': case 'R': vehicle.stop(); vehicle.steerCenter(); break;     // 원본 R은 조향 중앙만 했음
            case kKeyEsc: vehicle.emergencyStop("ESC emergency stop"); break;
            case 'p': case 'P':
                if (!lastFrame.empty()) {
                    std::filesystem::create_directories("captures");
                    const std::string name = "captures/" + makePhotoFilename();
                    cv::imwrite(name, lastFrame);
                    setNotice("saved " + name);
                }
                break;
            case 'v': case 'V':
                if (recording) {
                    writer.release();
                    recording = false;
                    setNotice("recording saved: " + recordName);
                } else if (!lastFrame.empty()) {
                    std::filesystem::create_directories("captures");
                    recordName = "captures/run_" + timestampString() + ".avi";
                    recording = writer.open(recordName, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), cfg.fps, lastFrame.size());
                    setNotice(recording ? "recording " + recordName : "cannot start recording");
                }
                break;
            case 'q': case 'Q': quit = true; break;
            default: break;
        }
    };
    auto pollKeys = [&](int windowKey) {
        if (keyboard)
            for (int i = 0; i < 16; ++i) {
                const int k = readTerminalKey(*keyboard);
                if (k < 0) break;
                handleKey(k);
            }
        if (windowKey >= 0) handleKey(windowKey & 0xFF);
    };

    while (!g_stop.load() && !quit) {
        vehicle.heartbeat();

        cv::Mat frame;
        if (!source.read(frame)) {
            if (!camStalled && secondsSince(lastFrameAt) > 1.0) {
                camStalled = true;
                vehicle.setBlocked(true, "camera stalled");
            }
            pollKeys(-1);
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            continue;
        }
        const auto now = Clock::now();
        lastFrameAt = now;
        if (camStalled) { camStalled = false; vehicle.setBlocked(false, ""); }
        ++fpsCount;
        if (secondsSince(fpsStart) >= 1.0) { camFps = fpsCount / secondsSince(fpsStart); fpsCount = 0; fpsStart = now; }

        // 센서 스냅샷
        const GpsFix fix = gps.latest();
        const double gpsAge = fix.valid ? secondsSince(fix.stamp) : -1.0;
        const bool gpsFresh = fix.valid && gpsAge < 3.0;

        if (imu) {
            try {
                tilt = imu->readMotion();
                imuOk = true;
                imuConsecutive = 0;
                headingTrue = wrap360(tilt.headingDeg + cfg.magDeclinationDeg + cfg.imuYawOffsetDeg);
                if (secondsSince(lastCal) >= 1.0) { cal = imu->readCalibration(); lastCal = now; }
            } catch (const std::exception&) {
                ++imuErrors;
                if (++imuConsecutive >= 5) imuOk = false;     // 한두 번 실패해도 프로그램을 죽이지 않는다
            }
        }

        Pose pose;
        pose.gpsValid = gpsFresh;
        pose.lat = fix.lat;
        pose.lon = fix.lon;
        pose.hasHeading = imuOk;
        pose.headingDeg = headingTrue;

        if (aiEnabled) {
            FramePacket packet;
            packet.image = std::make_shared<const cv::Mat>(frame);
            packet.id = ++frameId;
            packet.capturedAt = now;
            packet.pose = pose;
            hub.publish(std::move(packet));
        }
        if (recording) writer.write(frame);
        lastFrame = frame;

        // 화면에 필요한 값 모으기
        const DetectionResult det = board.get();
        const bool detFresh = det.valid && secondsSince(det.finishedAt) < 1.0;

        HudData hud;
        hud.vehicle = vehicle.state();
        hud.camFps = camFps;
        hud.camStalled = camStalled;
        hud.aiEnabled = aiEnabled;
        hud.aiReady = aiWorker.ready();
        hud.aiFailed = aiWorker.failed();
        hud.aiFps = aiWorker.fps();
        hud.aiMs = aiWorker.avgInferMs();
        hud.persons = detFresh ? static_cast<int>(det.boxes.size()) : 0;
        if (detFresh) hud.aiLatencyMs = std::chrono::duration<double, std::milli>(det.finishedAt - det.capturedAt).count();
        hud.gpsEnabled = gps.enabled();
        hud.gpsDescription = gps.description();
        hud.gps = fix;
        hud.gpsAgeS = gpsAge;
        hud.gpsStats = gps.stats();
        if (gpsFresh && fix.hasSpeed) { hud.speedMps = fix.speedMps; hud.speedSource = "rmc"; }
        else if (gpsFresh && fix.hasDerivedSpeed) { hud.speedMps = fix.derivedSpeedMps; hud.speedSource = "diff"; }
        hud.imuEnabled = (imu != nullptr);
        hud.imuOk = imuOk;
        hud.headingMag = tilt.headingDeg;
        hud.headingTrue = headingTrue;
        hud.pitch = tilt.pitchDeg;
        hud.roll = tilt.rollDeg;
        hud.cal = cal;
        hud.imuErrors = imuErrors;
        hud.recording = recording;
        hud.recordName = recordName;
        if (secondsSince(noticeAt) < 5.0 && !notice.empty()) hud.notice = notice;
        else if (hud.vehicle.lastEventAgeS >= 0 && hud.vehicle.lastEventAgeS < 5.0) hud.notice = hud.vehicle.lastEvent;

        // 지도: 초당 10번만 다시 그린다
        const bool needUi = gui || (wantDump && secondsSince(lastDump) >= 1.0);
        if (needUi && (mapImg.empty() || secondsSince(lastMapDraw) >= 0.1)) {
            std::vector<MapManager::PersonMarker> markers;
            if (detFresh && det.pose.gpsValid && det.pose.hasHeading) {
                const MapManager::GeoPoint capturePos{det.pose.lat, det.pose.lon};   // 촬영 시점의 자세로 계산
                for (const auto& rel : det.relMeters) {
                    if (rel.x <= MapManager::kMinPersonRangeM || rel.x > MapManager::kMaxPersonRangeM) continue;
                    markers.push_back({MapManager::calculateTargetGeo(capturePos, det.pose.headingDeg, rel),
                                       static_cast<float>(std::hypot(rel.x, rel.y))});
                }
            }
            std::string banner;
            if (!gps.enabled()) banner = "GPS off: run with --gps phone|serial";
            else if (!gpsFresh) banner = "Waiting for GPS fix...";
            else if (!imuOk) banner = "No IMU heading: persons not placed";
            const MapManager::GeoPoint car{fix.lat, fix.lon};
            mapImg = map.draw(gpsFresh ? &car : nullptr, imuOk, headingTrue, markers, banner);
            lastMapDraw = now;
        }

        int windowKey = -1;
        if (needUi) {
            const cv::Mat ui = composeUi(frame, det, detFresh, mapImg, hud);
            if (gui) {
                cv::imshow("RC Car", ui);
                windowKey = cv::waitKey(1);
            }
            if (wantDump && secondsSince(lastDump) >= 1.0) { cv::imwrite(cfg.dumpUi, ui); lastDump = now; }
        }
        if (!gui && secondsSince(lastTerm) >= 1.0) {
            std::cout << '\r' << hudOneLine(hud) << "          " << std::flush;
            lastTerm = now;
        }
        pollKeys(windowKey);
    }

    if (!gui) std::cout << std::endl;
    std::cout << "[RC Car] shutting down..." << std::endl;
    vehicle.emergencyStop("shutdown");
    if (recording) writer.release();
    if (gui) cv::destroyAllWindows();
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    Config cfg;
    std::string error;
    if (!parseArgs(argc, argv, cfg, error)) {
        std::cerr << "오류: " << error << "\n\n";
        printUsage();
        return 2;
    }
    if (cfg.help) { printUsage(); return 0; }

    struct sigaction sa{};
    sa.sa_handler = onSignal;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, nullptr);     // Ctrl+C
    sigaction(SIGTERM, &sa, nullptr);
    sigaction(SIGHUP, &sa, nullptr);     // SSH 연결이 끊겼을 때

    cv::setNumThreads(cfg.cvThreads);
    try {
        return run(cfg);
    } catch (const std::exception& e) {
        std::cerr << "\nError: " << e.what() << std::endl;
        return 1;
    }
}
