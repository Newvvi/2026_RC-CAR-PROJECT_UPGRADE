#pragma once
#include <chrono>

namespace rc {

using Clock = std::chrono::steady_clock;

inline double secondsSince(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}

inline long long msUntil(Clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(t - Clock::now()).count();
}

// Exponential retry delay: 1s, 2s, 4s ... capped at maxMs. reset() after success.
class Backoff {
public:
    explicit Backoff(int initialMs = 1000, int maxMs = 10000) : initialMs_(initialMs), maxMs_(maxMs), nextMs_(initialMs) {}

    void fail() {
        next_ = Clock::now() + std::chrono::milliseconds(nextMs_);
        nextMs_ = nextMs_ * 2 > maxMs_ ? maxMs_ : nextMs_ * 2;
    }
    void reset() {
        nextMs_ = initialMs_;
        next_ = Clock::time_point{};
    }
    bool ready() const { return Clock::now() >= next_; }
    long long waitMs() const { return ready() ? 0 : msUntil(next_); }

private:
    int initialMs_, maxMs_, nextMs_;
    Clock::time_point next_{};
};

}  // namespace rc
