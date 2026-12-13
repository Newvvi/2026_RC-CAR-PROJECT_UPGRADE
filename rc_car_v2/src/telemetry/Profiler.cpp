#include "Profiler.h"

#include <algorithm>
#include <cmath>

namespace rc::telemetry {

const char* stageName(Stage s) {
    switch (s) {
        case Stage::Cap: return "cap";
        case Stage::Age: return "age";
        case Stage::Pre: return "pre";
        case Stage::Infer: return "infer";
        case Stage::Post: return "post";
        case Stage::Track: return "track";
        case Stage::Ctrl: return "ctrl";
        case Stage::E2E: return "e2e";
        case Stage::E2ESensor: return "e2e_sensor";
        case Stage::Gui: return "gui";
        case Stage::Count: break;
    }
    return "?";
}

void Profiler::record(Stage s, float ms) {
    if (s >= Stage::Count || !std::isfinite(ms)) return;
    Ring& r = rings_[static_cast<std::size_t>(s)];
    const std::uint64_t n = r.count.load(std::memory_order_relaxed);
    r.v[n % kWindow].store(ms, std::memory_order_relaxed);
    constexpr float a = 0.1f;
    const float ema = r.ema.load(std::memory_order_relaxed);
    r.ema.store(n == 0 ? ms : ema + a * (ms - ema), std::memory_order_relaxed);
    if (ms > r.max.load(std::memory_order_relaxed)) r.max.store(ms, std::memory_order_relaxed);
    r.last.store(ms, std::memory_order_relaxed);
    r.count.store(n + 1, std::memory_order_release);   // publishes the sample above
}

StageStat Profiler::stat(Stage s) const {
    StageStat st;
    if (s >= Stage::Count) return st;
    const Ring& r = rings_[static_cast<std::size_t>(s)];
    st.count = r.count.load(std::memory_order_acquire);
    st.ema = r.ema.load(std::memory_order_relaxed);
    st.max = r.max.load(std::memory_order_relaxed);
    st.last = r.last.load(std::memory_order_relaxed);
    const std::size_t n = static_cast<std::size_t>(std::min<std::uint64_t>(st.count, kWindow));
    if (n == 0) return st;
    std::array<float, kWindow> buf{};
    for (std::size_t i = 0; i < n; ++i) buf[i] = r.v[i].load(std::memory_order_relaxed);
    auto pct = [&](double q) {
        const std::size_t k = std::min(n - 1, static_cast<std::size_t>(q * static_cast<double>(n - 1) + 0.5));
        std::nth_element(buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(k), buf.begin() + static_cast<std::ptrdiff_t>(n));
        return buf[k];
    };
    st.p50 = pct(0.50);
    st.p95 = pct(0.95);
    return st;
}

std::array<StageStat, kStages> Profiler::all() const {
    std::array<StageStat, kStages> out{};
    for (int i = 0; i < kStages; ++i) out[static_cast<std::size_t>(i)] = stat(static_cast<Stage>(i));
    return out;
}

void Profiler::reset() {
    for (auto& r : rings_) {
        r.count.store(0);
        r.ema.store(0);
        r.max.store(0);
        r.last.store(0);
    }
}

}  // namespace rc::telemetry
