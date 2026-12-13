#include "SysMonitor.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <utility>

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

namespace rc::telemetry {
namespace fs = std::filesystem;
namespace {

bool readText(const std::string& path, std::string& out) {
    std::ifstream f(path);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

bool readLong(const std::string& path, long long& v, int base = 10) {
    std::string s;
    if (!readText(path, s)) return false;
    char* end = nullptr;
    errno = 0;
    v = std::strtoll(s.c_str(), &end, base);
    return end != s.c_str() && errno == 0;
}

// Runs argv[0] (PATH lookup) with stdout captured (at most 4 KB); killed after timeoutMs.
bool runCapture(const char* const argv[], std::string& out, int timeoutMs) {
    int fd[2];
    if (pipe2(fd, O_CLOEXEC) != 0) return false;
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, fd[1], STDOUT_FILENO);
    posix_spawn_file_actions_addopen(&fa, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
    pid_t pid = -1;
    const int rc = posix_spawnp(&pid, argv[0], &fa, nullptr, const_cast<char* const*>(argv), environ);
    posix_spawn_file_actions_destroy(&fa);
    close(fd[1]);
    if (rc != 0) {
        close(fd[0]);
        return false;
    }
    out.clear();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
    bool timedOut = false;
    char buf[512];
    for (;;) {
        const auto left =
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now()).count();
        if (left <= 0) {
            timedOut = true;
            break;
        }
        pollfd p{fd[0], POLLIN, 0};
        const int pr = poll(&p, 1, static_cast<int>(left));
        if (pr < 0 && errno == EINTR) continue;
        if (pr < 0) break;
        if (pr == 0) {
            timedOut = true;
            break;
        }
        const ssize_t n = read(fd[0], buf, sizeof(buf));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        if (out.size() < 4096) out.append(buf, static_cast<std::size_t>(n));
    }
    close(fd[0]);
    if (timedOut) kill(pid, SIGKILL);
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
    return !timedOut && WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

}  // namespace

std::int32_t parseThrottled(const std::string& text) {
    const auto p = text.find("throttled=");
    if (p == std::string::npos) return -1;
    const char* s = text.c_str() + p + 10;
    char* end = nullptr;
    errno = 0;
    const unsigned long v = std::strtoul(s, &end, 0);   // "0x50005"
    if (end == s || errno != 0 || v > 0x7FFFFFFFul) return -1;
    return static_cast<std::int32_t>(v);
}

std::string describeThrottled(std::int32_t bits) {
    if (bits < 0) return "?";
    if (bits == 0) return "OK";
    static const char* const kNames[4] = {"UV", "CAP", "THR", "SOFT"};
    std::string now, past;
    for (int i = 0; i < 4; ++i) {
        if (bits & (1 << i)) now += (now.empty() ? "" : " ") + std::string(kNames[i]);
        if (bits & (1 << (16 + i))) past += (past.empty() ? "" : " ") + std::string(kNames[i]);
    }
    if (now.empty()) now = "OK";
    return past.empty() ? now : now + " (past " + past + ")";
}

std::vector<CpuTimes> parseProcStat(const std::string& text) {
    std::vector<CpuTimes> v;
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("cpu", 0) != 0) continue;
        std::istringstream ls(line);
        std::string label;
        ls >> label;
        std::uint64_t f[10] = {};
        int n = 0;
        while (n < 10 && (ls >> f[n])) ++n;
        if (n < 4) continue;
        CpuTimes t;
        for (int i = 0; i < std::min(n, 8); ++i) t.total += f[i];   // guest time is already inside user/nice
        const std::uint64_t idle = f[3] + (n > 4 ? f[4] : 0);       // idle + iowait
        t.busy = t.total - std::min(idle, t.total);
        std::size_t idx = 0;
        if (label != "cpu") {
            const int core = std::atoi(label.c_str() + 3);
            if (core < 0 || core > 255) continue;
            idx = static_cast<std::size_t>(core) + 1;
        }
        if (v.size() <= idx) v.resize(idx + 1);
        v[idx] = t;
    }
    return v;
}

SysMonitor::SysMonitor(std::string procRoot, std::string sysRoot) : proc_(std::move(procRoot)), sys_(std::move(sysRoot)) {
    const long tck = sysconf(_SC_CLK_TCK);
    if (tck > 0) clkTck_ = tck;
    std::error_code ec;
    for (fs::directory_iterator it(sys_ + "/class/hwmon", ec), end; !ec && it != end; it.increment(ec)) {
        std::string name;
        if (readText(it->path().string() + "/name", name) && name.rfind("rpi_volt", 0) == 0) {
            uvPath_ = it->path().string() + "/in0_lcrit_alarm";
            break;
        }
    }
}

std::int32_t SysMonitor::throttled(std::int64_t nowNs) {
    long long v = 0;
    if (readLong(sys_ + "/devices/platform/soc/soc:firmware/get_throttled", v, 16)) return lastThrottled_ = static_cast<std::int32_t>(v);
    if (!vcgUsable_ || (vcgTried_ && nowNs - lastVcgNs_ < static_cast<std::int64_t>(vcgIntervalMs_) * 1'000'000))
        return lastThrottled_;
    vcgTried_ = true;
    lastVcgNs_ = nowNs;
    static const char* const kArgv[] = {"vcgencmd", "get_throttled", nullptr};
    std::string out;
    if (!runCapture(kArgv, out, 1000)) {
        if (++vcgFailures_ >= 3) vcgUsable_ = false;   // not a Pi, or no access to the firmware: stop trying
        return lastThrottled_;
    }
    vcgFailures_ = 0;
    lastThrottled_ = parseThrottled(out);
    return lastThrottled_;
}

void SysMonitor::sampleThreads(std::int64_t nowNs, SysSnapshot& s) {
    struct Group {
        std::string name;
        std::uint64_t ticks = 0;
        int cpu = -1, count = 0;
    };
    std::vector<Group> groups;
    std::map<int, std::uint64_t> cur;
    std::error_code ec;
    for (fs::directory_iterator it(proc_ + "/self/task", ec), end; !ec && it != end; it.increment(ec)) {
        const int tid = std::atoi(it->path().filename().string().c_str());
        std::string st;
        if (tid <= 0 || !readText(it->path().string() + "/stat", st)) continue;
        const auto l = st.find('('), r = st.rfind(')');
        if (l == std::string::npos || r == std::string::npos || r < l || r + 2 > st.size()) continue;
        const std::string name = st.substr(l + 1, r - l - 1);
        std::istringstream rest(st.substr(r + 2));
        std::string tok;
        std::uint64_t ut = 0, stm = 0;
        int cpu = -1;
        for (int field = 3; rest >> tok; ++field) {   // field numbers as in proc(5)
            if (field == 14) ut = std::strtoull(tok.c_str(), nullptr, 10);
            else if (field == 15) stm = std::strtoull(tok.c_str(), nullptr, 10);
            else if (field == 39) {
                cpu = std::atoi(tok.c_str());
                break;
            }
        }
        const std::uint64_t ticks = ut + stm;
        cur[tid] = ticks;
        const auto pv = prevTicks_.find(tid);
        const std::uint64_t d = pv != prevTicks_.end() && ticks >= pv->second ? ticks - pv->second : 0;
        auto g = std::find_if(groups.begin(), groups.end(), [&](const Group& x) { return x.name == name; });
        if (g == groups.end()) {
            groups.push_back(Group{name, 0, cpu, 0});
            g = groups.end() - 1;
        }
        g->ticks += d;
        g->cpu = cpu;
        ++g->count;
    }
    const double dtS = prevThreadsNs_ > 0 && nowNs > prevThreadsNs_ ? static_cast<double>(nowNs - prevThreadsNs_) * 1e-9 : 0.0;
    prevTicks_ = std::move(cur);
    prevThreadsNs_ = nowNs;
    std::stable_sort(groups.begin(), groups.end(), [](const Group& a, const Group& b) { return a.ticks > b.ticks; });
    const int n = std::min<int>(static_cast<int>(groups.size()), SysSnapshot::kMaxThreads);
    for (int i = 0; i < n; ++i) {
        const Group& g = groups[static_cast<std::size_t>(i)];
        ThreadLoad& t = s.threads[static_cast<std::size_t>(i)];
        std::snprintf(t.name, sizeof(t.name), "%s", g.name.c_str());
        t.pct = dtS > 0.0 ? static_cast<float>(100.0 * static_cast<double>(g.ticks) / static_cast<double>(clkTck_) / dtS) : 0.f;
        t.lastCpu = static_cast<std::int16_t>(g.cpu);
        t.count = static_cast<std::uint8_t>(std::min(g.count, 255));
    }
    s.nThreads = static_cast<std::uint8_t>(n);
}

SysSnapshot SysMonitor::sample(std::int64_t nowNs) {
    SysSnapshot s;
    s.tNs = nowNs;
    std::string text;
    if (readText(proc_ + "/stat", text)) {
        std::vector<CpuTimes> cur = parseProcStat(text);
        if (!cur.empty() && cur.size() == prevCpu_.size()) {
            auto pct = [](const CpuTimes& a, const CpuTimes& b) {
                const std::uint64_t dt = b.total > a.total ? b.total - a.total : 0;
                const std::uint64_t db = b.busy > a.busy ? b.busy - a.busy : 0;
                return dt ? static_cast<float>(100.0 * static_cast<double>(db) / static_cast<double>(dt)) : 0.f;
            };
            s.cpuTotalPct = pct(prevCpu_[0], cur[0]);
            s.nCpu = static_cast<std::uint8_t>(std::min<std::size_t>(cur.size() - 1, SysSnapshot::kMaxCpus));
            for (std::size_t i = 0; i < static_cast<std::size_t>(s.nCpu); ++i) s.cpuPct[i] = pct(prevCpu_[i + 1], cur[i + 1]);
        }
        prevCpu_ = std::move(cur);
    }
    long long v = 0;
    if (readLong(sys_ + "/class/thermal/thermal_zone0/temp", v)) s.tempC = static_cast<float>(v) / 1000.f;
    if (readLong(sys_ + "/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq", v)) s.freqMHz = static_cast<float>(v) / 1000.f;
    if (!uvPath_.empty() && readLong(uvPath_, v)) s.underVoltage = v ? 1 : 0;
    s.throttled = throttled(nowNs);
    sampleThreads(nowNs, s);
    return s;
}

}  // namespace rc::telemetry
