#pragma once
// GPS 입력을 한 곳에서 다룬다: 휴대폰(TCP) / 직렬 GPS 모듈 / 없음.
// 어떤 입력이든 끊기면 스스로 재연결하고, 스레드 밖으로 예외를 던지지 않는다.
#include "Common.h"
#include "Nmea.h"

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

struct GpsSpec {
    enum class Kind { None, Phone, Serial };
    Kind kind = Kind::None;
    std::string host = "10.40.202.172";   // 방학 때 쓰던 휴대폰 주소(기본값)
    int port = 5000;
    std::string device = "/dev/ttyACM0";  // USB-C로 꽂았을 때 보통 이 이름
    int baud = 38400;                     // u-blox F10 계열 기본 속도 (USB는 무시됨)

    // "none" | "phone[:IP[:PORT]]" | "serial[:DEV[:BAUD]]"
    static bool parse(const std::string& text, GpsSpec& out, std::string& error);
    std::string describe() const;
};

class GpsSource {
public:
    virtual ~GpsSource() = default;
    // timeoutMs 안에 NMEA 한 줄을 읽는다. 못 읽으면 false (연결 끊김/타임아웃).
    virtual bool readLine(std::string& line, int timeoutMs) = 0;
    virtual bool connected() const = 0;
    virtual std::string describe() const = 0;
};

// Kind::None 이면 nullptr
std::unique_ptr<GpsSource> makeGpsSource(const GpsSpec& spec);

// 백그라운드 스레드로 GPS를 읽어 최신값을 보관한다.
class GpsService {
public:
    struct Stats {
        std::uint64_t sentences = 0;      // 체크섬 통과한 문장 수
        std::uint64_t badChecksum = 0;    // 체크섬 실패 (속도(baud)가 틀리면 여기가 늘어남)
        std::uint64_t fixUpdates = 0;     // RMC 갱신 횟수
        std::uint64_t outliers = 0;       // 튀는 값으로 버린 횟수
        bool connected = false;
        double secondsSinceData = -1.0;   // 마지막 유효 문장 이후 경과(없으면 -1)
    };

    explicit GpsService(std::unique_ptr<GpsSource> source);
    ~GpsService();
    GpsService(const GpsService&) = delete;
    GpsService& operator=(const GpsService&) = delete;

    void start();
    void stop();
    bool enabled() const { return source_ != nullptr; }

    GpsFix latest() const;
    Stats stats() const;
    std::vector<SatInfo> satellites() const;
    std::string description() const;
    void setMaxJumpSpeed(double metersPerSecond) { maxJumpMps_ = metersPerSecond; }

private:
    void run();

    std::unique_ptr<GpsSource> source_;
    std::thread thread_;
    std::atomic<bool> stop_{false};
    mutable std::mutex mutex_;
    GpsFix latest_;
    std::vector<SatInfo> sats_;
    Stats stats_;
    Clock::time_point lastData_{};
    bool hasLastData_ = false;

    nmea::Parser parser_;                 // run() 스레드 전용
    bool hasLastValid_ = false;
    double lastLat_ = 0.0, lastLon_ = 0.0;
    Clock::time_point lastValidTime_{};
    int consecutiveOutliers_ = 0;
    double maxJumpMps_ = 25.0;            // RC카가 낼 수 없는 속도(약 90km/h)
};
