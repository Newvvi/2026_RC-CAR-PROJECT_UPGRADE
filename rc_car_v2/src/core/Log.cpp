#include "Log.h"

#include <atomic>
#include <cstdio>
#include <ctime>

namespace rc {
namespace {
std::atomic<int> g_level{static_cast<int>(LogLevel::Info)};
std::mutex g_out;

const char* levelName(LogLevel l) {
    switch (l) {
        case LogLevel::Debug: return "DBG";
        case LogLevel::Info: return "INF";
        case LogLevel::Warn: return "WRN";
        case LogLevel::Error: return "ERR";
    }
    return "???";
}
}  // namespace

void setLogLevel(LogLevel level) { g_level = static_cast<int>(level); }

void logf(LogLevel level, const std::string& tag, const std::string& message) {
    if (static_cast<int>(level) < g_level.load()) return;
    std::time_t t = std::time(nullptr);
    std::tm tm{};
    localtime_r(&t, &tm);
    char ts[16];
    std::strftime(ts, sizeof(ts), "%H:%M:%S", &tm);
    std::lock_guard<std::mutex> lock(g_out);
    std::fprintf(stderr, "%s %s [%s] %s\n", ts, levelName(level), tag.c_str(), message.c_str());
}

bool Throttle::allow(const std::string& message) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto now = Clock::now();
    if (message != last_ || now - lastTime_ > std::chrono::milliseconds(intervalMs_)) {
        last_ = message;
        lastTime_ = now;
        return true;
    }
    return false;
}

void Throttle::reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    last_.clear();
}

}  // namespace rc
