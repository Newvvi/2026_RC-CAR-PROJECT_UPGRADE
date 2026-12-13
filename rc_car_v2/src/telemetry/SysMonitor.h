#pragma once
// System monitor for the HUD and the CSV (ARCHITECTURE_V3 §6.5), sampled at 1 Hz on rc-tlm:
//   /proc/stat per-core busy %, /proc/self/task/*/stat per-thread busy % (grouped by thread name),
//   thermal_zone0, cpu0 scaling_cur_freq, rpi_volt in0_lcrit_alarm (under-voltage right now), and the firmware
//   throttled bits (sysfs get_throttled when the kernel has it, else `vcgencmd get_throttled` every 5 s).
// Every source is optional: a missing file leaves its field unknown (< 0) and nothing throws.
#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace rc::telemetry {

struct ThreadLoad {
    char name[16] = {};
    float pct = 0.f;              // of one core
    std::int16_t lastCpu = -1;
    std::uint8_t count = 0;       // threads sharing the name (ORT workers)
};

struct SysSnapshot {
    static constexpr int kMaxCpus = 8, kMaxThreads = 12;
    std::int64_t tNs = 0;
    std::uint8_t nCpu = 0, nThreads = 0;
    std::array<float, kMaxCpus> cpuPct{};
    float cpuTotalPct = -1.f;
    float tempC = -1.f;
    float freqMHz = -1.f;
    std::int32_t throttled = -1;  // firmware bits; < 0 unknown
    std::int8_t underVoltage = -1;
    std::array<ThreadLoad, kMaxThreads> threads{};   // busiest first
};

// "throttled=0x50005" -> 0x50005; -1 when not parseable.
std::int32_t parseThrottled(const std::string& text);
// "OK", "?" or e.g. "UV THR (past UV CAP)". Bits: 0 under-voltage, 1 freq capped, 2 throttled, 3 soft temp limit;
// 16..19 the same conditions "has occurred since boot".
std::string describeThrottled(std::int32_t bits);

struct CpuTimes {
    std::uint64_t busy = 0, total = 0;
};
// /proc/stat text -> [0] = aggregate "cpu" line, [1 + n] = "cpu<n>".
std::vector<CpuTimes> parseProcStat(const std::string& text);

class SysMonitor {
public:
    explicit SysMonitor(std::string procRoot = "/proc", std::string sysRoot = "/sys");
    SysSnapshot sample(std::int64_t nowNs);   // percentages are over the time since the previous sample
    void setVcgencmdIntervalMs(int ms) { vcgIntervalMs_ = ms; }

private:
    std::int32_t throttled(std::int64_t nowNs);
    void sampleThreads(std::int64_t nowNs, SysSnapshot& s);

    std::string proc_, sys_, uvPath_;
    std::vector<CpuTimes> prevCpu_;
    std::map<int, std::uint64_t> prevTicks_;   // tid -> utime + stime
    std::int64_t prevThreadsNs_ = 0;
    long clkTck_ = 100;
    int vcgIntervalMs_ = 5000;
    std::int64_t lastVcgNs_ = 0;
    bool vcgUsable_ = true, vcgTried_ = false;
    int vcgFailures_ = 0;
    std::int32_t lastThrottled_ = -1;
};

}  // namespace rc::telemetry
