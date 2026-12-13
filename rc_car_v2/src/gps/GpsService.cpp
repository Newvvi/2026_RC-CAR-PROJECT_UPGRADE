#include "GpsService.h"

#include "core/Log.h"
#include "rt/CpuAffinity.h"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <glob.h>
#include <poll.h>
#include <set>
#include <termios.h>
#include <unistd.h>

namespace rc::gps {
namespace {

speed_t baudConstant(int baud, bool& ok) {
    ok = true;
    switch (baud) {
        case 4800: return B4800;
        case 9600: return B9600;
        case 19200: return B19200;
        case 38400: return B38400;
        case 57600: return B57600;
        case 115200: return B115200;
        case 230400: return B230400;
        case 460800: return B460800;
        default: ok = false; return B9600;
    }
}

bool configureTty(int fd, int baud) {
    termios tio{};
    if (::tcgetattr(fd, &tio) != 0) return errno == ENOTTY;   // not a tty (FIFO/file): nothing to configure
    bool ok;
    const speed_t sp = baudConstant(baud, ok);
    if (!ok) return false;
    ::cfmakeraw(&tio);
    ::cfsetispeed(&tio, sp);
    ::cfsetospeed(&tio, sp);
    tio.c_cflag |= (CLOCAL | CREAD);
    tio.c_cc[VMIN] = 0;
    tio.c_cc[VTIME] = 0;
    if (::tcsetattr(fd, TCSANOW, &tio) != 0) return false;
    ::tcflush(fd, TCIFLUSH);
    return true;
}

// Pull one "$...." line out of buf (drops garbage before '$').
bool extractLine(std::string& buf, std::string& line) {
    while (true) {
        const auto nl = buf.find('\n');
        if (nl == std::string::npos) {
            if (buf.size() > 4096) buf.clear();   // wrong baud produces endless garbage without newlines
            return false;
        }
        std::string s = buf.substr(0, nl);
        buf.erase(0, nl + 1);
        while (!s.empty() && (s.back() == '\r' || s.back() == ' ')) s.pop_back();
        const auto dollar = s.find('$');
        if (dollar == std::string::npos) continue;
        s.erase(0, dollar);
        if (s.size() < 7) continue;
        line = std::move(s);
        return true;
    }
}

// 1 = line, 0 = timeout, -1 = error / hang-up
int readLine(int fd, std::string& buf, std::string& line, int timeoutMs) {
    const auto deadline = Clock::now() + std::chrono::milliseconds(timeoutMs);
    while (true) {
        if (extractLine(buf, line)) return 1;
        const long long left = msUntil(deadline);
        if (left <= 0) return 0;
        pollfd p{fd, POLLIN, 0};
        const int pr = ::poll(&p, 1, static_cast<int>(left));
        if (pr < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (pr == 0) return 0;
        if (p.revents & (POLLERR | POLLNVAL)) return -1;
        char tmp[512];
        const ssize_t n = ::read(fd, tmp, sizeof(tmp));
        if (n > 0) {
            buf.append(tmp, static_cast<std::size_t>(n));
            continue;
        }
        if (n < 0 && (errno == EINTR || errno == EAGAIN)) continue;
        if (n == 0 && !(p.revents & POLLHUP)) continue;
        return -1;   // EOF with hang-up (USB unplugged / pty closed) or read error
    }
}

}  // namespace

std::string GpsSnapshot::label() const {
    switch (health.status) {
        case DeviceStatus::Disabled: return "DISABLED";
        case DeviceStatus::Absent: return "NO_GPS";
        case DeviceStatus::Fault: return "FAULT";
        case DeviceStatus::Ok: return fixFresh ? "FIX" : "NO_FIX";
    }
    return "?";
}

GpsService::GpsService(GpsConfig config) : cfg_(std::move(config)) {
    if (!cfg_.enabled) health_.set(DeviceStatus::Disabled, "disabled in config");
    else health_.set(DeviceStatus::Absent, "searching");
}

GpsService::~GpsService() { stop(); }

void GpsService::start() {
    if (!cfg_.enabled || thread_.joinable()) return;
    stop_ = false;
    thread_ = std::thread([this] {
        rt::enterThread("rc-gps", rt::runtimeConfig().ioCore);
        while (!stop_.load()) {
            try {
                run();
                return;
            } catch (const std::exception& e) {
                closePort(DeviceStatus::Fault, std::string("thread error: ") + e.what());
                sleepInterruptible(1000);
            }
        }
    });
}

void GpsService::stop() {
    {
        std::lock_guard<std::mutex> lock(wakeMutex_);
        stop_ = true;
    }
    wake_.notify_all();
    if (thread_.joinable()) thread_.join();
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

bool GpsService::sleepInterruptible(int ms) {
    std::unique_lock<std::mutex> lock(wakeMutex_);
    return !wake_.wait_for(lock, std::chrono::milliseconds(ms), [this] { return stop_.load(); });
}

// Built-in UART (/dev/serial0 -> ttyAMA0/ttyS0): slow to probe and often a console, so probed after USB.
static bool isUartNode(const std::string& path) {
    auto uartName = [](const std::string& p) {
        const auto base = p.substr(p.find_last_of('/') + 1);
        return base.rfind("ttyAMA", 0) == 0 || base.rfind("ttyS", 0) == 0 || base.rfind("serial", 0) == 0;
    };
    char resolved[PATH_MAX];
    return uartName(path) || (::realpath(path.c_str(), resolved) && uartName(resolved));   // name or symlink target
}

std::vector<std::string> GpsService::expandCandidates(const std::vector<std::string>& patterns) {
    std::vector<std::string> out;
    std::set<std::string> seen;   // by resolved path (/dev/serial0 -> /dev/ttyS0)
    for (const auto& pattern : patterns) {
        glob_t g{};
        if (::glob(pattern.c_str(), 0, nullptr, &g) == 0) {
            for (std::size_t i = 0; i < g.gl_pathc; ++i) {
                const std::string path = g.gl_pathv[i];
                char resolved[PATH_MAX];
                const std::string key = ::realpath(path.c_str(), resolved) ? std::string(resolved) : path;
                if (seen.insert(key).second) out.push_back(path);
            }
        }
        ::globfree(&g);
    }
    return out;
}

GpsSnapshot GpsService::snapshot() const {
    GpsSnapshot s;
    s.health = health_.get();
    std::lock_guard<std::mutex> lock(mutex_);
    s.fix = latest_;
    s.fixFresh = latest_.valid && s.health.ok() &&
                 secondsSince(latest_.stamp) * 1000.0 < static_cast<double>(cfg_.staleTimeoutMs);
    s.device = device_;
    s.baud = baud_;
    s.sentences = sentences_;
    s.badChecksum = badChecksum_;
    s.outliers = outliers_;
    s.satellitesInView = static_cast<int>(sats_.size());
    return s;
}

std::vector<SatInfo> GpsService::satellites() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return sats_;
}

void GpsService::run() {
    logInfo("GPS", "auto-detect started");
    while (!stop_.load()) {
        if (fd_ < 0) {
            if (!scanOnce() && !sleepInterruptible(cfg_.scanIntervalMs)) break;
        } else {
            readLoopStep();
        }
    }
}

bool GpsService::scanOnce() {
    auto candidates = expandCandidates(cfg_.candidates);
    // USB first: a plugged-in USB receiver must not wait behind the slow built-in UART probe.
    std::stable_partition(candidates.begin(), candidates.end(), [](const std::string& p) { return !isUartNode(p); });
    // A node that disappeared and came back (re-plug) deserves a fresh probe, not the old cooldown.
    for (auto it = cooldown_.begin(); it != cooldown_.end();) {
        if (std::find(candidates.begin(), candidates.end(), it->first) == candidates.end()) it = cooldown_.erase(it);
        else ++it;
    }
    const auto known = candidates;   // nodes present at scan start: only a node outside this set pre-empts the UART pass
    std::vector<std::string> tried;
    std::string lastWhy;
    bool seenUart = false;
    for (const auto& path : candidates) {
        if (stop_.load()) return false;
        if (isUartNode(path)) {
            // Before each UART probe, give a freshly plugged USB node priority (restart the scan).
            if (seenUart || !tried.empty()) {
                for (const auto& u : expandCandidates(cfg_.candidates)) {
                    if (isUartNode(u)) continue;
                    if (std::find(known.begin(), known.end(), u) == known.end()) return false;   // genuinely new node
                }
            }
            seenUart = true;
        }
        const auto cd = cooldown_.find(path);
        if (cd != cooldown_.end() && Clock::now() < cd->second) continue;
        int fd = -1, baud = 0;
        std::string why;
        parser_.reset();
        hasLastValid_ = false;
        consecutiveOutliers_ = 0;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            latest_ = GpsFix{};
        }
        if (probe(path, fd, baud, why)) {
            fd_ = fd;
            lastSentence_ = Clock::now();
            cooldown_.erase(path);
            {
                std::lock_guard<std::mutex> lock(mutex_);
                device_ = path;
                baud_ = baud;
            }
            health_.set(DeviceStatus::Ok, "NMEA stream detected", path + "@" + std::to_string(baud));
            return true;
        }
        cooldown_[path] = Clock::now() + std::chrono::milliseconds(cfg_.candidateCooldownMs);
        tried.push_back(path);
        lastWhy = why;
    }
    const auto current = health_.get();
    std::string detail;
    if (candidates.empty()) detail = "no serial device found";
    else if (!tried.empty()) detail = "no NMEA on " + tried.front() + (tried.size() > 1 ? " (+" + std::to_string(tried.size() - 1) + ")" : "") + (lastWhy.empty() ? "" : ": " + lastWhy);
    else detail = current.detail;   // everything cooling down: keep the last message
    if (current.status != DeviceStatus::Absent || current.detail != detail) health_.set(DeviceStatus::Absent, detail);
    return false;
}

bool GpsService::probe(const std::string& path, int& fdOut, int& baudOut, std::string& why) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_NOCTTY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) {
        why = errno == EACCES ? "permission denied (add user to 'dialout')" : std::strerror(errno);
        return false;
    }
    termios original{};
    const bool isTty = ::tcgetattr(fd, &original) == 0;
    auto giveUp = [&] {
        if (isTty) ::tcsetattr(fd, TCSANOW, &original);   // leave e.g. a serial console as we found it
        ::close(fd);
    };
    for (int baud : cfg_.bauds) {
        if (stop_.load()) break;
        if (!configureTty(fd, baud)) {
            why = "cannot set " + std::to_string(baud) + " baud";
            continue;
        }
        std::string buf, line;
        const auto deadline = Clock::now() + std::chrono::milliseconds(cfg_.probeWindowMs);
        while (msUntil(deadline) > 0) {
            const int r = readLine(fd, buf, line, static_cast<int>(std::min<long long>(100, std::max<long long>(1, msUntil(deadline)))));   // <=100 ms slices -> stop() is prompt
            if (r < 0) {
                giveUp();
                why = "read error";
                return false;
            }
            if (r == 0) {   // read timeout slice: keep waiting until the probe window ends, but stay stoppable
                if (stop_.load()) break;
                continue;
            }
            if (nmea::checksumOk(line, true)) {   // detection is always strict
                rxBuf_ = buf;
                fdOut = fd;
                baudOut = baud;
                logInfo("GPS", "detected NMEA on " + path + " @" + std::to_string(baud) + " baud: " + line.substr(0, 6));
                handleSentence(line);
                return true;
            }
        }
        why = "silent or not NMEA";
    }
    giveUp();
    return false;
}

void GpsService::closePort(DeviceStatus status, const std::string& detail) {
    std::string dev;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        dev = device_;
        latest_.valid = false;
        device_.clear();
        baud_ = 0;
    }
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
    rxBuf_.clear();
    health_.set(status, detail + (dev.empty() ? "" : " (" + dev + ")"));
}

void GpsService::readLoopStep() {
    std::string line;
    const int r = readLine(fd_, rxBuf_, line, 200);
    if (r < 0) {
        closePort(DeviceStatus::Absent, "disconnected");
        return;
    }
    if (r == 1) {
        if (nmea::checksumOk(line, cfg_.strictChecksum)) {
            lastSentence_ = Clock::now();
            handleSentence(line);
        } else {
            std::lock_guard<std::mutex> lock(mutex_);
            ++badChecksum_;
        }
    }
    if (secondsSince(lastSentence_) * 1000.0 > cfg_.staleTimeoutMs) {
        std::string dev;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            dev = device_;
        }
        cooldown_[dev] = Clock::now() + std::chrono::milliseconds(cfg_.candidateCooldownMs);
        closePort(DeviceStatus::Fault, "no NMEA for " + std::to_string(cfg_.staleTimeoutMs / 1000) + " s");
    }
}

void GpsService::handleSentence(const std::string& line) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        ++sentences_;
    }
    const bool updated = parser_.feed(line);
    if (line.size() > 6 && line.compare(3, 3, "GSV") == 0) {
        auto sats = parser_.satellites();
        std::lock_guard<std::mutex> lock(mutex_);
        sats_ = std::move(sats);
    }
    if (!updated) {
        // GGA updates satellites/hdop on the parser's fix; mirror them without touching position.
        std::lock_guard<std::mutex> lock(mutex_);
        latest_.satellites = parser_.fix().satellites;
        latest_.hdop = parser_.fix().hdop;
        latest_.quality = parser_.fix().quality;
        return;
    }
    GpsFix fix = parser_.fix();
    const auto now = Clock::now();
    if (fix.valid) {
        if (hasLastValid_) {
            const double dt = std::chrono::duration<double>(now - lastValidTime_).count();
            if (dt > 0.05) {
                const double speed = nmea::haversineM(lastLat_, lastLon_, fix.lat, fix.lon) / dt;
                if (speed > cfg_.maxJumpMps && dt < 2.0 && consecutiveOutliers_ < 5) {
                    ++consecutiveOutliers_;
                    std::lock_guard<std::mutex> lock(mutex_);
                    ++outliers_;
                    return;
                }
                if (dt >= 0.2 && dt < 3.0) {
                    fix.hasDerivedSpeed = true;
                    fix.derivedSpeedMps = speed;
                }
            }
        }
        consecutiveOutliers_ = 0;
        hasLastValid_ = true;
        lastLat_ = fix.lat;
        lastLon_ = fix.lon;
        lastValidTime_ = now;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    latest_ = fix;
}

}  // namespace rc::gps
