#include "TelemetryWriter.h"

#include "core/Clock.h"
#include "core/Log.h"
#include "rt/CpuAffinity.h"
#include "rt/StageClock.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <utility>

namespace rc::telemetry {
namespace fs = std::filesystem;
namespace {

constexpr double kNaN = TelemetryInputs::kNaN;

void empty(std::string& out) { out.push_back(','); }

void num(std::string& out, double v, int prec) {
    out.push_back(',');
    if (!std::isfinite(v)) return;
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%.*f", prec, v);
    out += buf;
}

void integer(std::string& out, long long v) {
    out.push_back(',');
    out += std::to_string(v);
}

void text(std::string& out, const char* s) {
    out.push_back(',');
    for (; s && *s; ++s) out.push_back(*s == ',' || *s == '"' || *s == '\n' || *s == '\r' ? ' ' : *s);
}

}  // namespace

TelemetryWriter::TelemetryWriter(TelemetryConfig cfg, std::shared_ptr<Profiler> profiler, TelemetrySources src)
    : cfg_(std::move(cfg)), profiler_(std::move(profiler)), src_(std::move(src)), recorder_(cfg_.video, src_.frames) {
    wantCsv_.store(cfg_.csv);
    wantRec_.store(cfg_.recordVideo);
}

TelemetryWriter::~TelemetryWriter() { stop(); }

void TelemetryWriter::start() {
    if (thread_.joinable()) return;
    stop_.store(false);
    thread_ = std::thread([this] { run(); });
}

void TelemetryWriter::stop() {
    stop_.store(true);
    if (thread_.joinable()) thread_.join();
}

std::string TelemetryWriter::expandHome(const std::string& dir) {
    if (dir.empty() || dir[0] != '~') return dir;
    const char* home = std::getenv("HOME");
    return std::string(home && *home ? home : ".") + dir.substr(1);
}

std::string TelemetryWriter::csvHeader() {
    std::string h = "t_mono_ns,frame_id,policy,follow,model";
    for (int i = 0; i < kStages; ++i) h += std::string(",") + stageName(static_cast<Stage>(i)) + "_ms";
    h += ",ai_hz,cpu0,cpu1,cpu2,cpu3,temp_c,throttled,v_ego,v_sigma,yaw_deg,yaw_rate_dps,lia_x,gps_label,lat,lon,gps_speed,"
         "cmd_speed_pct,cmd_steer_deg,aeb_state,aeb_reason,target_id,target_x,target_y,target_r,target_rdot,target_ttc,"
         "n_tracks,tracks\n";
    return h;
}

void TelemetryWriter::appendRow(std::string& out, std::int64_t tNs, const fusion::WorldState* w,
                                const TelemetryInputs& in, const std::array<StageStat, kStages>& stages,
                                const SysSnapshot& sys) {
    out += std::to_string(tNs);
    if (w) integer(out, static_cast<long long>(w->frameId));
    else empty(out);
    text(out, w ? fusion::toString(w->policy) : "");
    text(out, w ? fusion::toString(w->follow) : "");
    text(out, in.model.c_str());
    for (const StageStat& s : stages) num(out, s.count ? s.ema : kNaN, 2);
    num(out, in.aiHz, 1);
    for (int i = 0; i < 4; ++i) num(out, i < sys.nCpu ? sys.cpuPct[static_cast<std::size_t>(i)] : kNaN, 0);
    num(out, sys.tempC >= 0.f ? sys.tempC : kNaN, 1);
    out.push_back(',');
    if (sys.throttled >= 0) {
        char b[16];
        std::snprintf(b, sizeof(b), "0x%x", static_cast<unsigned>(sys.throttled));
        out += b;
    }
    num(out, w ? w->ego.v : kNaN, 3);
    num(out, w ? w->ego.sigmaV : kNaN, 3);
    num(out, in.headingDeg, 1);
    num(out, w && w->ego.imuOk ? static_cast<double>(w->ego.yawRateDps) : in.yawRateDps, 2);
    num(out, in.liaX, 3);
    text(out, in.gpsLabel.c_str());
    num(out, in.lat, 7);
    num(out, in.lon, 7);
    num(out, in.gpsSpeed, 2);
    num(out, in.drivePct, 1);
    num(out, in.steerDeg, 1);
    text(out, w ? fusion::toString(w->aeb) : "");
    text(out, w ? w->aebReason : "");
    const fusion::TrackOut* t = w && w->lockedId ? w->find(w->lockedId) : nullptr;
    const bool g = t && (t->flags & fusion::kTrkGround);
    if (t) integer(out, t->id);
    else empty(out);
    num(out, g ? t->gx : kNaN, 3);
    num(out, g ? t->gy : kNaN, 3);
    num(out, g ? t->range : kNaN, 3);
    num(out, g ? t->rangeRate : kNaN, 3);
    num(out, g && t->ttc > 0.f ? t->ttc : kNaN, 2);
    if (w) integer(out, w->count);
    else empty(out);
    out.push_back(',');
    if (w) {
        bool first = true;
        char b[96];
        for (int i = 0; i < w->count; ++i) {
            const fusion::TrackOut& k = w->tracks[static_cast<std::size_t>(i)];
            if (!(k.flags & fusion::kTrkGround)) continue;
            std::snprintf(b, sizeof(b), "%s%u:%.2f:%.2f:%.2f:%.2f", first ? "" : ";", k.id, k.gx, k.gy, k.gvx, k.gvy);
            out += b;
            first = false;
        }
    }
    out.push_back('\n');
}

bool TelemetryWriter::ensureSession() {
    if (!session_.empty()) return true;
    const std::time_t now = std::time(nullptr);
    std::tm tm{};
    localtime_r(&now, &tm);
    char name[32];
    std::strftime(name, sizeof(name), "%Y%m%d_%H%M%S", &tm);
    const fs::path root(expandHome(cfg_.dir));
    fs::path p = root / name;
    std::error_code ec;
    for (int k = 1; fs::exists(p, ec) && k < 100; ++k) p = root / (std::string(name) + "_" + std::to_string(k));
    fs::create_directories(p, ec);
    if (ec) {
        logWarn("TLM", "cannot create " + p.string() + ": " + ec.message());
        return false;
    }
    session_ = p.string();
    csvPart_ = 0;
    if (src_.meta) {
        std::ofstream m(session_ + "/meta.json");
        m << src_.meta() << '\n';
    }
    logInfo("TLM", "session " + session_);
    return true;
}

void TelemetryWriter::openCsv() {
    const std::string path =
        session_ + (csvPart_ == 0 ? std::string("/telemetry.csv") : "/telemetry_" + std::to_string(csvPart_) + ".csv");
    csv_ = std::fopen(path.c_str(), "w");
    if (!csv_) {
        logWarn("TLM", "cannot open " + path);
        wantCsv_.store(false);
        return;
    }
    std::setvbuf(csv_, nullptr, _IOFBF, 1 << 16);
    const std::string h = csvHeader();
    std::fwrite(h.data(), 1, h.size(), csv_);
    csvBytes_ = h.size();
}

void TelemetryWriter::closeCsv() {
    if (!csv_) return;
    std::fclose(csv_);
    csv_ = nullptr;
}

void TelemetryWriter::applyToggles() {
    const bool wantCsv = wantCsv_.load(), wantRec = wantRec_.load();
    if (((wantCsv && !csv_) || (wantRec && !recActive_)) && !ensureSession()) {
        wantCsv_.store(false);
        wantRec_.store(false);
        return;
    }
    if (wantCsv && !csv_) openCsv();
    if (!wantCsv && csv_) closeCsv();
    if (wantRec && !recActive_) {
        recActive_ = recorder_.start(session_);
        if (!recActive_) wantRec_.store(false);
    } else if (!wantRec && recActive_) {
        recorder_.stop();
        recActive_ = false;
    } else if (recActive_ && !recorder_.recording()) {   // stopped by itself (encoder error): show REC off
        recorder_.stop();
        recActive_ = false;
        wantRec_.store(false);
    }
    if (!csv_ && !recActive_) session_.clear();   // the next switch-on starts a new session
}

void TelemetryWriter::run() {
    const rt::RuntimeConfig rc = rt::runtimeConfig();
    logInfo("TLM", rt::enterThread("rc-tlm", rc.ioCore, rt::Sched::Batch, 0, 10));
    const auto period = std::chrono::nanoseconds(1'000'000'000LL / std::clamp(cfg_.csvHz, 1, 30));
    auto next = Clock::now();
    std::int64_t lastSys = 0, lastFlush = 0;
    std::string row;
    row.reserve(4096);
    while (!stop_.load()) {
        const std::int64_t now = rt::nowNs();
        if (lastSys == 0 || now - lastSys >= 1'000'000'000) {
            sys_.store(monitor_.sample(now));
            lastSys = now;
        }
        applyToggles();
        if (csv_) {
            fusion::WorldState w;
            const bool haveWorld = src_.world && src_.world(w);
            TelemetryInputs in;
            if (src_.inputs) src_.inputs(in);
            row.clear();
            appendRow(row, now, haveWorld ? &w : nullptr, in,
                      profiler_ ? profiler_->all() : std::array<StageStat, kStages>{}, sys_.load());
            if (std::fwrite(row.data(), 1, row.size(), csv_) != row.size()) {
                logWarn("TLM", "CSV write failed (disk full?): CSV off");
                closeCsv();
                wantCsv_.store(false);
            } else {
                csvBytes_ += row.size();
                if (now - lastFlush >= 1'000'000'000) {
                    std::fflush(csv_);
                    lastFlush = now;
                }
                if (csvBytes_ >= cfg_.rotateBytes) {
                    closeCsv();
                    ++csvPart_;
                    openCsv();
                }
            }
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            statusCsv_ = csv_ != nullptr;
            statusBytes_ = csvBytes_;
            statusSession_ = session_.empty() ? std::string() : fs::path(session_).filename().string();
        }
        next += period;
        const auto t = Clock::now();
        if (t - next > 4 * period) next = t;
        std::this_thread::sleep_until(next);
    }
    closeCsv();
    if (recActive_) {
        recorder_.stop();
        recActive_ = false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    statusCsv_ = false;
}

std::string TelemetryWriter::status() const {
    std::string s;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (statusCsv_) {
            char b[96];
            std::snprintf(b, sizeof(b), "CSV %s %.1f MB", statusSession_.c_str(),
                          static_cast<double>(statusBytes_) / (1024.0 * 1024.0));
            s = b;
        }
    }
    const std::string r = recorder_.status();
    if (recorder_.recording() || r.rfind("error", 0) == 0) s += (s.empty() ? "REC " : " | REC ") + r;
    return s;
}

}  // namespace rc::telemetry
