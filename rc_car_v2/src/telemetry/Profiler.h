#pragma once
// Per-stage latency statistics (ARCHITECTURE_V3 §8). Each stage has exactly one writer thread; recording is a
// few relaxed atomic stores (no lock, no allocation). Readers (HUD at 15 Hz, CSV at 10 Hz) compute EMA/p50/p95/max
// over the last 256 samples.
#include <array>
#include <atomic>
#include <cstdint>

namespace rc::telemetry {

enum class Stage : std::uint8_t {
    Cap,         // camera: sensor timestamp -> slot committed
    Age,         // frame age when rc-ai picked it up
    Pre,         // fused letterbox + tensor fill
    Infer,       // ORT Run
    Post,        // decode + NMS + unletterbox
    Track,       // rc-pfc: tracker + EKF update
    Ctrl,        // rc-pfc: policy + controllers + shaping
    E2E,         // commit of the frame -> drive command written
    E2ESensor,   // sensor timestamp -> drive command written
    Gui,         // UI frame paint
    Count
};
inline constexpr int kStages = static_cast<int>(Stage::Count);
const char* stageName(Stage s);

struct StageStat {
    float ema = 0, p50 = 0, p95 = 0, max = 0, last = 0;
    std::uint64_t count = 0;
};

class Profiler {
public:
    static constexpr std::uint32_t kWindow = 256;
    void record(Stage s, float ms);   // the stage's own thread only
    StageStat stat(Stage s) const;    // any thread
    std::array<StageStat, kStages> all() const;
    void reset();                     // only while no writer is active

private:
    struct alignas(64) Ring {
        std::array<std::atomic<float>, kWindow> v{};
        std::atomic<std::uint64_t> count{0};
        std::atomic<float> ema{0}, max{0}, last{0};
    };
    std::array<Ring, kStages> rings_{};
};

}  // namespace rc::telemetry
