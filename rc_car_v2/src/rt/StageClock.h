#pragma once
// Monotonic nanosecond time base for the V3 pipeline (ARCHITECTURE_V3 §5.4).
// std::chrono::steady_clock is CLOCK_MONOTONIC on Linux/libstdc++, so these values match /proc and kernel stamps.
#include "core/Clock.h"

#include <cstdint>
#include <utility>

namespace rc::rt {

inline std::int64_t toNs(Clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
}

inline std::int64_t nowNs() { return toNs(Clock::now()); }

inline Clock::time_point fromNs(std::int64_t ns) {
    return Clock::time_point(std::chrono::duration_cast<Clock::duration>(std::chrono::nanoseconds(ns)));
}

inline double msBetween(std::int64_t fromNs, std::int64_t toNs) { return static_cast<double>(toNs - fromNs) / 1e6; }

// Measures the lifetime of the object and hands the milliseconds to `sink` (e.g. a Profiler stage).
template <typename Sink>
class ScopedStage {
public:
    explicit ScopedStage(Sink sink) : sink_(std::move(sink)), t0_(nowNs()) {}
    ~ScopedStage() { sink_(static_cast<float>(msBetween(t0_, nowNs()))); }
    ScopedStage(const ScopedStage&) = delete;
    ScopedStage& operator=(const ScopedStage&) = delete;

private:
    Sink sink_;
    std::int64_t t0_;
};

}  // namespace rc::rt
