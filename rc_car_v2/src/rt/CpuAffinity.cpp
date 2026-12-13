#include "CpuAffinity.h"

#include "core/Log.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <sstream>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace rc::rt {
namespace {

std::mutex& cfgMutex() {
    static std::mutex m;
    return m;
}

RuntimeConfig& cfgStore() {
    // Until bootstrap()/setRuntimeConfig() runs (tests, bench, library use) nothing gets pinned.
    static RuntimeConfig c = [] {
        RuntimeConfig r;
        r.pin = false;
        return r;
    }();
    return c;
}

std::string trim(const std::string& s) {
    std::size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

std::string readFirstLine(const std::string& path) {
    std::ifstream f(path);
    std::string line;
    std::getline(f, line);
    return line;
}

const char* schedName(Sched s) {
    switch (s) {
        case Sched::Other: return "OTHER";
        case Sched::Batch: return "BATCH";
        case Sched::Idle: return "IDLE";
        case Sched::Fifo: return "FIFO";
    }
    return "?";
}

}  // namespace

int cpuCount() {
    const long n = ::sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? static_cast<int>(n) : 1;
}

bool cpuValid(int cpu) {
    const long conf = ::sysconf(_SC_NPROCESSORS_CONF);
    return cpu >= 0 && cpu < CPU_SETSIZE && cpu < (conf > 0 ? conf : 1);
}

bool pinSelf(const std::vector<int>& cpus) {
    if (cpus.empty()) return false;
    cpu_set_t set;
    CPU_ZERO(&set);
    for (const int c : cpus) {
        if (!cpuValid(c)) return false;
        CPU_SET(c, &set);
    }
    return ::sched_setaffinity(0, sizeof(set), &set) == 0;
}

bool pinSelf(int cpu) { return pinSelf(std::vector<int>{cpu}); }

bool pinThread(int tid, int cpu) {
    if (tid <= 0 || !cpuValid(cpu)) return false;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    return ::sched_setaffinity(static_cast<pid_t>(tid), sizeof(set), &set) == 0;
}

std::vector<int> affinitySelf() {
    std::vector<int> out;
    cpu_set_t set;
    CPU_ZERO(&set);
    if (::sched_getaffinity(0, sizeof(set), &set) != 0) return out;
    for (int c = 0; c < CPU_SETSIZE; ++c)
        if (CPU_ISSET(c, &set)) out.push_back(c);
    return out;
}

int currentCpu() { return ::sched_getcpu(); }

int currentTid() { return static_cast<int>(::syscall(SYS_gettid)); }

void nameSelf(const std::string& name) {
    if (name.empty()) return;
    const std::string n = name.substr(0, 15);
    const int rc = ::pthread_setname_np(::pthread_self(), n.c_str());
    (void)rc;   // a name is diagnostics only
}

std::string selfName() {
    char buf[32] = {};
    if (::pthread_getname_np(::pthread_self(), buf, sizeof(buf)) != 0) return {};
    return buf;
}

int rtprioLimit() {
    rlimit rl{};
    if (::getrlimit(RLIMIT_RTPRIO, &rl) != 0) return 0;
    if (rl.rlim_cur == RLIM_INFINITY) return 99;
    return static_cast<int>(std::min<rlim_t>(rl.rlim_cur, 99));
}

bool setSched(Sched s, int prio, int nice) {
    sched_param sp{};
    int policy = SCHED_OTHER;
    bool fifoRefused = false;
    switch (s) {
        case Sched::Fifo:
            if (prio >= 1 && prio <= rtprioLimit()) {
                policy = SCHED_FIFO;
                sp.sched_priority = prio;
            } else {
                fifoRefused = true;   // RLIMIT_RTPRIO too low: stay SCHED_OTHER (safety never depends on RT)
            }
            break;
        case Sched::Batch: policy = SCHED_BATCH; break;
        case Sched::Idle: policy = SCHED_IDLE; break;
        case Sched::Other: policy = SCHED_OTHER; break;
    }
    const bool ok = ::pthread_setschedparam(::pthread_self(), policy, &sp) == 0;
    if (policy != SCHED_FIFO && policy != SCHED_IDLE && nice > 0)
        ::setpriority(PRIO_PROCESS, static_cast<id_t>(currentTid()), nice);   // per-thread nice on Linux
    return ok && !fifoRefused;
}

std::vector<int> parseCpuList(const std::string& text) {
    const std::string s = trim(text);
    std::vector<int> out;
    if (s.empty()) return out;
    std::size_t i = 0;
    auto readInt = [&](int& v) {
        if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return false;
        long acc = 0;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
            acc = acc * 10 + (s[i] - '0');
            if (acc >= CPU_SETSIZE) return false;
            ++i;
        }
        v = static_cast<int>(acc);
        return true;
    };
    while (i < s.size()) {
        int a = 0, b = 0;
        if (!readInt(a)) return {};
        b = a;
        if (i < s.size() && s[i] == '-') {
            ++i;
            if (!readInt(b) || b < a) return {};
        }
        for (int c = a; c <= b; ++c) out.push_back(c);
        if (i < s.size()) {
            if (s[i] != ',') return {};
            ++i;
            if (i >= s.size()) return {};   // trailing comma
        }
    }
    return out;
}

std::vector<ThreadInfo> threadTable() {
    std::vector<ThreadInfo> out;
    try {
        std::error_code ec;
        for (const auto& e : std::filesystem::directory_iterator("/proc/self/task", ec)) {
            ThreadInfo t;
            const std::string dir = e.path().string();
            t.tid = std::atoi(e.path().filename().c_str());
            t.name = readFirstLine(dir + "/comm");
            std::ifstream st(dir + "/status");
            for (std::string line; std::getline(st, line);) {
                if (line.rfind("Cpus_allowed_list:", 0) == 0) {
                    t.cpusAllowed = trim(line.substr(18));
                    break;
                }
            }
            const std::string stat = readFirstLine(dir + "/stat");
            const auto rp = stat.rfind(')');
            if (rp != std::string::npos && rp + 2 < stat.size()) {
                std::istringstream is(stat.substr(rp + 2));
                std::string tok;
                for (int field = 3; is >> tok; ++field) {
                    if (field == 39) {   // "processor": CPU the thread last ran on
                        t.lastCpu = std::atoi(tok.c_str());
                        break;
                    }
                }
            }
            out.push_back(std::move(t));
        }
    } catch (const std::exception&) {
        // a thread exiting mid-scan is harmless; return what was read
    }
    std::sort(out.begin(), out.end(), [](const ThreadInfo& a, const ThreadInfo& b) { return a.tid < b.tid; });
    return out;
}

std::string coreMapText() {
    std::ostringstream o;
    for (const auto& t : threadTable())
        o << t.tid << ' ' << t.name << " cpus=" << t.cpusAllowed << " last=" << t.lastCpu << '\n';
    return o.str();
}

void setRuntimeConfig(const RuntimeConfig& cfg) {
    std::lock_guard<std::mutex> lock(cfgMutex());
    cfgStore() = cfg;
}

RuntimeConfig runtimeConfig() {
    std::lock_guard<std::mutex> lock(cfgMutex());
    return cfgStore();
}

void bootstrap(const RuntimeConfig& cfg, const std::string& mainName) {
    setRuntimeConfig(cfg);
    nameSelf(mainName);   // empty keeps the executable name (pgrep/pkill by name keep working)
    if (!cfg.pin) {
        logInfo("RT", "core pinning disabled (runtime.pin=false)");
        return;
    }
    if (pinSelf(cfg.ioCore)) {
        logInfo("RT", "main thread pinned to cpu" + std::to_string(cfg.ioCore) + " (inherited by later threads); " +
                          std::to_string(cpuCount()) + " cpus online, rtprio limit " + std::to_string(rtprioLimit()));
    } else {
        logWarn("RT", "cannot pin main thread to cpu" + std::to_string(cfg.ioCore) + "; running unpinned");
    }
}

std::string enterThread(const std::string& name, int core, Sched s, int prio, int nice) {
    nameSelf(name);
    std::string d = name;
    if (runtimeConfig().pin && core >= 0)
        d += pinSelf(core) ? " cpu" + std::to_string(core) : " (pin cpu" + std::to_string(core) + " failed)";
    const bool ok = setSched(s, prio, nice);
    d += std::string(" ") + schedName(s);
    if (!ok && s == Sched::Fifo) d += "->OTHER";
    logDebug("RT", d);
    return d;
}

}  // namespace rc::rt
