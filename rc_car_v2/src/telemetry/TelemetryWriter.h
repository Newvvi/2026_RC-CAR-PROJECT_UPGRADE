#pragma once
// rc-tlm (ARCHITECTURE_V3 §6.5): SysMonitor at 1 Hz (published for the HUD), the telemetry CSV at csv_hz and the
// camera recorder. I/O core, SCHED_BATCH nice 10: nothing here is on a control path.
// Session folder <dir>/YYYYmmdd_HHMMSS/, created when CSV or REC is switched on (a new one after both were off):
//   telemetry.csv  buffered fwrite, flushed at 1 Hz, rotated every 50 MB (telemetry_1.csv, telemetry_2.csv, ...)
//   video.mkv | video.avi + frames.csv   (VideoRecorder)
//   meta.json      config snapshot, model, git hash (TelemetrySources::meta)
#include "Profiler.h"
#include "SysMonitor.h"
#include "VideoRecorder.h"
#include "fusion/WorldState.h"
#include "rt/Seqlock.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace rc::telemetry {

struct TelemetryConfig {
    int csvHz = 10;
    std::string dir = "~/rc_logs";
    bool csv = false;             // CSV on at start (--csv)
    bool recordVideo = false;     // REC on at start (--record)
    VideoConfig video;
    std::size_t rotateBytes = std::size_t{50} << 20;
};

// Row inputs that do not come from rc-pfc.
struct TelemetryInputs {
    static constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
    std::string model, gpsLabel;
    double aiHz = kNaN;
    double lat = kNaN, lon = kNaN, gpsSpeed = kNaN;
    double headingDeg = kNaN, yawRateDps = kNaN, liaX = kNaN;
    double drivePct = kNaN, steerDeg = kNaN;   // what the vehicle outputs (any owner)
};

struct TelemetrySources {
    std::function<bool(fusion::WorldState&)> world;   // false: no rc-pfc (its columns stay empty)
    std::function<void(TelemetryInputs&)> inputs;
    std::function<std::string()> meta;                // meta.json body for a new session
    VideoRecorder::FrameSource frames;
};

class TelemetryWriter {
public:
    TelemetryWriter(TelemetryConfig cfg, std::shared_ptr<Profiler> profiler, TelemetrySources src);
    ~TelemetryWriter();
    TelemetryWriter(const TelemetryWriter&) = delete;
    TelemetryWriter& operator=(const TelemetryWriter&) = delete;

    void start();
    void stop();   // idempotent; closes the CSV and the recording
    void setCsv(bool on) { wantCsv_.store(on); }
    void setRecording(bool on) { wantRec_.store(on); }
    bool csvOn() const { return wantCsv_.load(); }
    bool recordingOn() const { return wantRec_.load(); }
    SysSnapshot sys() const { return sys_.load(); }
    std::string status() const;   // "CSV 20261213_101010 1.2 MB | REC h264 532 fr" or ""

    // CSV schema (exposed for tests and tools).
    static std::string csvHeader();
    static void appendRow(std::string& out, std::int64_t tNs, const fusion::WorldState* w, const TelemetryInputs& in,
                          const std::array<StageStat, kStages>& stages, const SysSnapshot& sys);
    static std::string expandHome(const std::string& dir);

private:
    void run();
    bool ensureSession();
    void openCsv();
    void closeCsv();
    void applyToggles();

    TelemetryConfig cfg_;
    std::shared_ptr<Profiler> profiler_;
    TelemetrySources src_;
    SysMonitor monitor_;
    VideoRecorder recorder_;
    rt::Seqlock<SysSnapshot> sys_;
    std::thread thread_;
    std::atomic<bool> stop_{false}, wantCsv_{false}, wantRec_{false};

    // rc-tlm only (status() reads the copies under mutex_)
    std::FILE* csv_ = nullptr;
    std::size_t csvBytes_ = 0;
    int csvPart_ = 0;
    bool recActive_ = false;
    std::string session_;   // full path, "" = none
    mutable std::mutex mutex_;
    std::string statusSession_;
    std::size_t statusBytes_ = 0;
    bool statusCsv_ = false;
};

}  // namespace rc::telemetry
