#include "GpsSource.h"

#include <arpa/inet.h>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sstream>
#include <sys/socket.h>
#include <termios.h>
#include <unistd.h>

namespace {

// fd에서 줄 단위로 읽는다. 1=줄 있음, 0=타임아웃, -1=끊김/에러
class LineReader {
public:
    int readLine(int fd, std::string& line, int timeoutMs) {
        const auto deadline = Clock::now() + std::chrono::milliseconds(timeoutMs);
        while (true) {
            if (extract(line)) return 1;
            const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
            if (left < 0) return 0;
            pollfd p{fd, POLLIN, 0};
            const int pr = ::poll(&p, 1, static_cast<int>(left));
            if (pr < 0) { if (errno == EINTR) continue; return -1; }
            if (pr == 0) return 0;
            if (p.revents & (POLLERR | POLLNVAL)) return -1;
            char tmp[512];
            const ssize_t n = ::read(fd, tmp, sizeof(tmp));
            if (n > 0) {
                buf_.append(tmp, static_cast<std::size_t>(n));
                if (buf_.size() > 4096) buf_.clear();    // 줄바꿈 없는 쓰레기(속도 불일치 등)
                continue;
            }
            if (n == 0) return -1;
            if (errno == EINTR || errno == EAGAIN) continue;
            return -1;
        }
    }
    void clear() { buf_.clear(); }

private:
    bool extract(std::string& line) {
        while (true) {
            const auto nl = buf_.find('\n');
            if (nl == std::string::npos) return false;
            std::string s = buf_.substr(0, nl);
            buf_.erase(0, nl + 1);
            while (!s.empty() && (s.back() == '\r' || s.back() == ' ')) s.pop_back();
            const auto dollar = s.find('$');
            if (dollar == std::string::npos) continue;
            s.erase(0, dollar);
            if (s.size() < 7) continue;
            line = std::move(s);
            return true;
        }
    }
    std::string buf_;
};

void sleepMs(int ms) {
    if (ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

// 같은 오류를 계속 찍지 않도록 일정 간격으로만 출력
class Throttled {
public:
    void log(const std::string& msg, double everySeconds = 30.0) {
        if (!printed_ || secondsSince(last_) >= everySeconds) {
            std::cerr << msg << std::endl;
            last_ = Clock::now();
            printed_ = true;
        }
    }
    void reset() { printed_ = false; }
private:
    bool printed_ = false;
    Clock::time_point last_{};
};

class PhoneGpsSource : public GpsSource {
public:
    PhoneGpsSource(std::string host, int port) : host_(std::move(host)), port_(port) {}
    ~PhoneGpsSource() override { closeFd(); }

    bool readLine(std::string& line, int timeoutMs) override {
        if (fd_ < 0) {
            const auto wait = std::chrono::duration_cast<std::chrono::milliseconds>(nextTry_ - Clock::now()).count();
            if (wait > 0) { sleepMs(static_cast<int>(std::min<long long>(wait, timeoutMs))); return false; }
            if (!tryConnect()) { nextTry_ = Clock::now() + std::chrono::seconds(2); return false; }
        }
        const int r = reader_.readLine(fd_, line, timeoutMs);
        if (r == 1) return true;
        if (r == 0) return false;
        std::cerr << "[GPS] phone connection lost, retrying..." << std::endl;
        closeFd();
        nextTry_ = Clock::now() + std::chrono::seconds(1);
        return false;
    }
    bool connected() const override { return fd_ >= 0; }
    std::string describe() const override { return "phone " + host_ + ":" + std::to_string(port_); }

private:
    bool tryConnect() {
        const int fd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
        if (fd < 0) return false;
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<std::uint16_t>(port_));
        if (::inet_pton(AF_INET, host_.c_str(), &addr.sin_addr) != 1) {
            ::close(fd);
            warn_.log("[GPS] invalid phone IP address: " + host_);
            return false;
        }
        int r = ::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
        if (r < 0 && errno != EINPROGRESS) { ::close(fd); warn_.log("[GPS] cannot reach phone " + describe()); return false; }
        if (r < 0) {
            pollfd p{fd, POLLOUT, 0};
            if (::poll(&p, 1, 1000) <= 0) { ::close(fd); warn_.log("[GPS] phone connect timeout: " + describe()); return false; }
            int err = 0;
            socklen_t len = sizeof(err);
            ::getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &len);
            if (err != 0) { ::close(fd); warn_.log("[GPS] cannot reach phone " + describe() + ": " + std::strerror(err)); return false; }
        }
        int on = 1, idle = 5, intvl = 2, cnt = 3;       // 죽은 연결을 약 11초 안에 감지
        ::setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &on, sizeof(on));
        ::setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sizeof(idle));
        ::setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &intvl, sizeof(intvl));
        ::setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &cnt, sizeof(cnt));
        fd_ = fd;
        reader_.clear();
        warn_.reset();
        std::cout << "[GPS] connected to " << describe() << std::endl;
        return true;
    }
    void closeFd() { if (fd_ >= 0) { ::close(fd_); fd_ = -1; } reader_.clear(); }

    std::string host_;
    int port_;
    int fd_ = -1;
    Clock::time_point nextTry_{};
    LineReader reader_;
    Throttled warn_;
};

speed_t baudConstant(int baud) {
    switch (baud) {
        case 4800: return B4800;
        case 9600: return B9600;
        case 19200: return B19200;
        case 38400: return B38400;
        case 57600: return B57600;
        case 115200: return B115200;
        case 230400: return B230400;
        default: return B38400;
    }
}

class SerialGpsSource : public GpsSource {
public:
    SerialGpsSource(std::string device, int baud) : device_(std::move(device)), baud_(baud) {}
    ~SerialGpsSource() override { closeFd(); }

    bool readLine(std::string& line, int timeoutMs) override {
        if (fd_ < 0) {
            const auto wait = std::chrono::duration_cast<std::chrono::milliseconds>(nextTry_ - Clock::now()).count();
            if (wait > 0) { sleepMs(static_cast<int>(std::min<long long>(wait, timeoutMs))); return false; }
            if (!openPort()) { nextTry_ = Clock::now() + std::chrono::seconds(2); return false; }
        }
        const int r = reader_.readLine(fd_, line, timeoutMs);
        if (r == 1) return true;
        if (r == 0) return false;
        std::cerr << "[GPS] serial port lost (" << device_ << "), reopening..." << std::endl;
        closeFd();
        nextTry_ = Clock::now() + std::chrono::seconds(1);
        return false;
    }
    bool connected() const override { return fd_ >= 0; }
    std::string describe() const override { return "serial " + device_ + "@" + std::to_string(baud_); }

private:
    bool openPort() {
        const int fd = ::open(device_.c_str(), O_RDONLY | O_NOCTTY | O_NONBLOCK | O_CLOEXEC);
        if (fd < 0) { warn_.log("[GPS] cannot open " + device_ + ": " + std::strerror(errno)); return false; }
        termios tio{};
        if (::tcgetattr(fd, &tio) == 0) {               // tty가 아니면(파이프 등) 설정 생략
            ::cfmakeraw(&tio);
            ::cfsetispeed(&tio, baudConstant(baud_));
            ::cfsetospeed(&tio, baudConstant(baud_));
            tio.c_cflag |= (CLOCAL | CREAD);
            tio.c_cc[VMIN] = 0;
            tio.c_cc[VTIME] = 0;
            ::tcsetattr(fd, TCSANOW, &tio);
            ::tcflush(fd, TCIFLUSH);
        }
        fd_ = fd;
        reader_.clear();
        warn_.reset();
        std::cout << "[GPS] opened " << describe() << std::endl;
        return true;
    }
    void closeFd() { if (fd_ >= 0) { ::close(fd_); fd_ = -1; } reader_.clear(); }

    std::string device_;
    int baud_;
    int fd_ = -1;
    Clock::time_point nextTry_{};
    LineReader reader_;
    Throttled warn_;
};

}  // namespace

// ---------------------------------------------------------------- GpsSpec
bool GpsSpec::parse(const std::string& text, GpsSpec& out, std::string& error) {
    std::vector<std::string> parts;
    std::stringstream ss(text);
    std::string tok;
    while (std::getline(ss, tok, ':')) parts.push_back(tok);
    if (parts.empty()) { error = "empty --gps value"; return false; }
    GpsSpec s = out;
    try {
        if (parts[0] == "none") {
            s.kind = Kind::None;
        } else if (parts[0] == "phone") {
            s.kind = Kind::Phone;
            if (parts.size() > 1 && !parts[1].empty()) s.host = parts[1];
            if (parts.size() > 2) s.port = std::stoi(parts[2]);
        } else if (parts[0] == "serial") {
            s.kind = Kind::Serial;
            if (parts.size() > 1 && !parts[1].empty()) s.device = parts[1];
            if (parts.size() > 2) s.baud = std::stoi(parts[2]);
        } else {
            error = "unknown --gps type '" + parts[0] + "' (use none | phone[:IP[:PORT]] | serial[:DEV[:BAUD]])";
            return false;
        }
    } catch (const std::exception&) {
        error = "invalid number in --gps value: " + text;
        return false;
    }
    out = s;
    return true;
}

std::string GpsSpec::describe() const {
    switch (kind) {
        case Kind::Phone: return "phone " + host + ":" + std::to_string(port);
        case Kind::Serial: return "serial " + device + "@" + std::to_string(baud);
        default: return "none";
    }
}

std::unique_ptr<GpsSource> makeGpsSource(const GpsSpec& spec) {
    switch (spec.kind) {
        case GpsSpec::Kind::Phone: return std::make_unique<PhoneGpsSource>(spec.host, spec.port);
        case GpsSpec::Kind::Serial: return std::make_unique<SerialGpsSource>(spec.device, spec.baud);
        default: return nullptr;
    }
}

// ------------------------------------------------------------- GpsService
GpsService::GpsService(std::unique_ptr<GpsSource> source) : source_(std::move(source)) {}

GpsService::~GpsService() { stop(); }

void GpsService::start() {
    if (!source_ || thread_.joinable()) return;
    stop_ = false;
    thread_ = std::thread([this] {
        try { run(); }
        catch (const std::exception& e) { std::cerr << "[GPS] worker stopped: " << e.what() << std::endl; }
        catch (...) { std::cerr << "[GPS] worker stopped (unknown error)" << std::endl; }
    });
}

void GpsService::stop() {
    stop_ = true;
    if (thread_.joinable()) thread_.join();
}

GpsFix GpsService::latest() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return latest_;
}

GpsService::Stats GpsService::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    Stats s = stats_;
    s.secondsSinceData = hasLastData_ ? secondsSince(lastData_) : -1.0;
    return s;
}

std::vector<SatInfo> GpsService::satellites() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return sats_;
}

std::string GpsService::description() const { return source_ ? source_->describe() : "none"; }

void GpsService::run() {
    while (!stop_.load()) {
        std::string line;
        const bool got = source_->readLine(line, 200);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stats_.connected = source_->connected();
        }
        if (!got) continue;

        if (!nmea::checksumOk(line)) {
            std::lock_guard<std::mutex> lock(mutex_);
            ++stats_.badChecksum;
            continue;
        }
        const auto now = Clock::now();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            ++stats_.sentences;
            lastData_ = now;
            hasLastData_ = true;
        }

        const bool updated = parser_.feed(line);
        if (line.size() > 6 && line.compare(3, 3, "GSV") == 0) {
            auto sats = parser_.satellites();
            std::lock_guard<std::mutex> lock(mutex_);
            sats_ = std::move(sats);
        }
        if (!updated) continue;

        GpsFix fix = parser_.fix();
        if (fix.valid) {
            if (hasLastValid_) {
                const double dt = std::chrono::duration<double>(now - lastValidTime_).count();
                if (dt > 0.05) {
                    const double speed = nmea::haversineM(lastLat_, lastLon_, fix.lat, fix.lon) / dt;
                    if (speed > maxJumpMps_ && dt < 2.0 && consecutiveOutliers_ < 5) {   // 2초 넘게 끊겼다 온 값은 검증할 수 없으므로 그대로 받아들임
                        ++consecutiveOutliers_;
                        std::lock_guard<std::mutex> lock(mutex_);
                        ++stats_.outliers;
                        continue;                        // 튀는 값은 버린다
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
        ++stats_.fixUpdates;
    }
}
