#pragma once
#include "Clock.h"

#include <mutex>
#include <string>

namespace rc {

enum class LogLevel { Debug, Info, Warn, Error };

void setLogLevel(LogLevel level);
void logf(LogLevel level, const std::string& tag, const std::string& message);

inline void logInfo(const std::string& tag, const std::string& m) { logf(LogLevel::Info, tag, m); }
inline void logWarn(const std::string& tag, const std::string& m) { logf(LogLevel::Warn, tag, m); }
inline void logError(const std::string& tag, const std::string& m) { logf(LogLevel::Error, tag, m); }
inline void logDebug(const std::string& tag, const std::string& m) { logf(LogLevel::Debug, tag, m); }

// Prints the same message at most once per interval (repeated device errors).
class Throttle {
public:
    explicit Throttle(int intervalMs = 30000) : intervalMs_(intervalMs) {}
    bool allow(const std::string& message);
    void reset();

private:
    int intervalMs_;
    std::mutex mutex_;
    std::string last_;
    Clock::time_point lastTime_{};
};

}  // namespace rc
