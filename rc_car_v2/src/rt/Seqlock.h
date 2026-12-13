#pragma once
// Single-writer / multi-reader sequence lock for trivially copyable snapshots (WorldState, ImuHistory).
// The payload is stored as relaxed 64-bit atomics (Boehm, "Can seqlocks get along with programming language
// memory models?", MSPC 2012), so concurrent reads are data-race free (clean under ThreadSanitizer) and a
// reader never observes a torn value: it retries until the sequence is even and unchanged.
#include <atomic>
#include <cstdint>
#include <cstring>
#include <thread>
#include <type_traits>

namespace rc::rt {

template <typename T>
class Seqlock {
    static_assert(std::is_trivially_copyable_v<T>, "Seqlock payload must be trivially copyable");
    static constexpr std::size_t kWords = (sizeof(T) + sizeof(std::uint64_t) - 1) / sizeof(std::uint64_t);

public:
    Seqlock() = default;
    explicit Seqlock(const T& initial) { store(initial); }
    Seqlock(const Seqlock&) = delete;
    Seqlock& operator=(const Seqlock&) = delete;

    // Writer thread only.
    void store(const T& v) {
        std::uint64_t buf[kWords] = {};
        std::memcpy(buf, &v, sizeof(T));
        const std::uint64_t s = seq_.load(std::memory_order_relaxed);
        seq_.store(s + 1, std::memory_order_relaxed);   // odd: write in progress
        std::atomic_thread_fence(std::memory_order_release);
        for (std::size_t i = 0; i < kWords; ++i) data_[i].store(buf[i], std::memory_order_relaxed);
        seq_.store(s + 2, std::memory_order_release);
    }

    // Any thread. false if a write was in progress or happened during the copy.
    bool tryLoad(T& out, std::uint64_t* sequence = nullptr) const {
        const std::uint64_t s1 = seq_.load(std::memory_order_acquire);
        if (s1 & 1U) return false;
        std::uint64_t buf[kWords];
        for (std::size_t i = 0; i < kWords; ++i) buf[i] = data_[i].load(std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acquire);
        const std::uint64_t s2 = seq_.load(std::memory_order_relaxed);
        if (s1 != s2) return false;
        std::memcpy(static_cast<void*>(&out), buf, sizeof(T));
        if (sequence) *sequence = s1;
        return true;
    }

    T load() const {
        T out{};
        for (unsigned spin = 0; !tryLoad(out); ++spin)
            if (spin > 64) std::this_thread::yield();
        return out;
    }

    std::uint64_t sequence() const { return seq_.load(std::memory_order_acquire); }   // even = stable, +2 per store

private:
    std::atomic<std::uint64_t> seq_{0};
    std::atomic<std::uint64_t> data_[kWords]{};
};

}  // namespace rc::rt
