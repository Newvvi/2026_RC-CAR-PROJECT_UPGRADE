#pragma once
// Hardware GPS (USB / UART NMEA) with hot-plug auto-detection.
//  - No device: status ABSENT -> UI label "NO_GPS". Everything else keeps running.
//  - Background scan of candidate nodes (globs). A candidate is accepted only after a checksum-valid
//    NMEA sentence is received; baud rate is auto-detected. The port is opened read-only and never written.
//  - Unplug / read error / silence -> port closed, scanning resumes. Never throws.
#include "Nmea.h"
#include "core/DeviceHealth.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace rc::gps {

struct GpsConfig {
    bool enabled = true;
    std::vector<std::string> candidates = {"/dev/ttyACM*", "/dev/ttyUSB*", "/dev/serial0"};
    std::vector<int> bauds = {9600, 38400, 115200};
    int probeWindowMs = 1200;        // per baud
    int scanIntervalMs = 2000;
    int candidateCooldownMs = 10000; // after a node produced no NMEA
    int staleTimeoutMs = 3000;       // no valid sentence for this long -> drop the port
    bool strictChecksum = true;
    double maxJumpMps = 25.0;        // outlier filter (RC car cannot do 90 km/h)
};

struct GpsSnapshot {
    DeviceHealth health;
    GpsFix fix;
    bool fixFresh = false;           // fix.valid and received within staleTimeoutMs
    std::string device;              // "/dev/ttyACM0"
    int baud = 0;
    std::uint64_t sentences = 0, badChecksum = 0, outliers = 0;
    int satellitesInView = 0;
    std::string label() const;       // NO_GPS | NO_FIX | FIX | FAULT | DISABLED
};

class GpsService {
public:
    explicit GpsService(GpsConfig config);
    ~GpsService();
    GpsService(const GpsService&) = delete;
    GpsService& operator=(const GpsService&) = delete;

    void start();
    void stop();
    GpsSnapshot snapshot() const;
    std::vector<SatInfo> satellites() const;

    // Expands candidate globs, resolves symlinks, removes duplicates (public for tests).
    static std::vector<std::string> expandCandidates(const std::vector<std::string>& patterns);

private:
    void run();
    bool scanOnce();
    bool probe(const std::string& path, int& fdOut, int& baudOut, std::string& why);
    void readLoopStep();
    void closePort(DeviceStatus status, const std::string& detail);
    void handleSentence(const std::string& line);
    bool sleepInterruptible(int ms);

    GpsConfig cfg_;
    HealthCell health_{"GPS"};
    std::thread thread_;
    std::atomic<bool> stop_{false};
    std::mutex wakeMutex_;
    std::condition_variable wake_;

    // owned by run() thread
    int fd_ = -1;
    std::string rxBuf_;
    nmea::Parser parser_;
    Clock::time_point lastSentence_{};
    std::map<std::string, Clock::time_point> cooldown_;
    bool hasLastValid_ = false;
    double lastLat_ = 0.0, lastLon_ = 0.0;
    Clock::time_point lastValidTime_{};
    int consecutiveOutliers_ = 0;

    mutable std::mutex mutex_;   // guards the fields below
    GpsFix latest_;
    std::vector<SatInfo> sats_;
    std::string device_;
    int baud_ = 0;
    std::uint64_t sentences_ = 0, badChecksum_ = 0, outliers_ = 0;
};

}  // namespace rc::gps
