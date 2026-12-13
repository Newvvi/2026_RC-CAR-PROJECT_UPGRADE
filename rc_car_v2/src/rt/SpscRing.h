#pragma once
// Bounded single-producer / single-consumer ring (ARCHITECTURE_V3 §5.3: rc-ai -> rc-pfc DetBatch queue).
// Capacity N must be a power of two. Indices grow monotonically and wrap through the mask, so "full"
// (head - tail == N) and "empty" (head == tail) are exact, including N == 1. No locks, no allocation.
#include <array>
#include <atomic>
#include <cstddef>

namespace rc::rt {

inline constexpr std::size_t kCacheLine = 64;   // Cortex-A72 / x86 line size (avoids -Winterference-size)

template <typename T, std::size_t N>
class SpscRing {
    static_assert(N >= 1 && (N & (N - 1)) == 0, "SpscRing capacity must be a power of two");

public:
    static constexpr std::size_t capacity() { return N; }

    // Producer thread only. false when full (the item is not stored).
    bool tryPush(const T& v) {
        const std::size_t head = head_.load(std::memory_order_relaxed);
        if (head - tailCache_ >= N) {
            tailCache_ = tail_.load(std::memory_order_acquire);
            if (head - tailCache_ >= N) return false;
        }
        buf_[head & (N - 1)] = v;
        head_.store(head + 1, std::memory_order_release);
        return true;
    }

    // Consumer thread only. false when empty.
    bool tryPop(T& out) {
        const std::size_t tail = tail_.load(std::memory_order_relaxed);
        if (tail == headCache_) {
            headCache_ = head_.load(std::memory_order_acquire);
            if (tail == headCache_) return false;
        }
        out = buf_[tail & (N - 1)];
        tail_.store(tail + 1, std::memory_order_release);
        return true;
    }

    // Exact when called from either endpoint while the other is idle; a lower bound otherwise.
    std::size_t size() const {
        const std::size_t t = tail_.load(std::memory_order_acquire);
        const std::size_t h = head_.load(std::memory_order_acquire);
        return h - t;
    }
    bool empty() const { return size() == 0; }

private:
    alignas(kCacheLine) std::atomic<std::size_t> head_{0};
    std::size_t tailCache_ = 0;   // producer-local copy of tail_
    alignas(kCacheLine) std::atomic<std::size_t> tail_{0};
    std::size_t headCache_ = 0;   // consumer-local copy of head_
    alignas(kCacheLine) std::array<T, N> buf_{};
};

}  // namespace rc::rt
