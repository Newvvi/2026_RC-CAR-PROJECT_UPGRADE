#pragma once
// Fixed pool of preallocated BGR frame slots shared lock-free between one writer (the capture thread) and any
// number of readers (AI, GUI, recorder, FrameHub facade). ARCHITECTURE_V3 §6.1.
//  - slot state word: bit31 = WRITER, bits 0..30 = reader reference count
//  - latest_ packs (seq << 8) | slot into one 64-bit atomic; seq is 56 bits, so recycling is always detected
//  - the writer never blocks: if every slot except the latest is referenced, the frame is dropped (starved())
//  - pixel buffers are allocated in the constructor; a slot is reallocated only if the camera changes size
// Readers get a FrameRef (RAII, move-only); the pixels stay valid and unchanged while the ref is held.
#include <opencv2/core.hpp>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>

namespace rc::rt {

struct FrameMeta {
    std::uint64_t id = 0;          // 1, 2, ... (0 = none); commit() assigns latestId()+1 when left at 0
    std::int64_t tCaptureNs = 0;   // sensor time estimate, CLOCK_MONOTONIC ns
    std::int64_t tCommitNs = 0;    // when readers could first see it (commit() fills it when 0)
    std::uint16_t w = 0, h = 0;
};

class FramePool;

class FrameRef {
public:
    FrameRef() = default;
    ~FrameRef() { reset(); }
    FrameRef(FrameRef&& o) noexcept : pool_(o.pool_), slot_(o.slot_) {
        o.pool_ = nullptr;
        o.slot_ = -1;
    }
    FrameRef& operator=(FrameRef&& o) noexcept {
        if (this != &o) {
            reset();
            pool_ = o.pool_;
            slot_ = o.slot_;
            o.pool_ = nullptr;
            o.slot_ = -1;
        }
        return *this;
    }
    FrameRef(const FrameRef&) = delete;
    FrameRef& operator=(const FrameRef&) = delete;

    explicit operator bool() const { return pool_ != nullptr; }
    const cv::Mat& mat() const;      // only while the ref is held; do not keep copies of the header
    const FrameMeta& meta() const;
    int slot() const { return slot_; }
    void reset();                    // releases the slot early (e.g. right after preprocessing)

private:
    friend class FramePool;
    FrameRef(const FramePool* pool, int slot) : pool_(pool), slot_(slot) {}
    const FramePool* pool_ = nullptr;
    int slot_ = -1;
};

class FramePool {
public:
    static constexpr int kMaxSlots = 32;

    FramePool(int slots, cv::Size size);   // slots clamped to [2, kMaxSlots]
    FramePool(const FramePool&) = delete;
    FramePool& operator=(const FramePool&) = delete;

    // ---- writer (one thread at a time)
    int beginWrite();                      // slot index, or -1 when no slot is free (counted in starved())
    cv::Mat& writeBuffer(int slot);        // preallocated BGR Mat of size(); write in place (cap.read / copyTo)
    void commit(int slot, const FrameMeta& meta);
    void abort(int slot);                  // give the slot back unpublished

    // ---- readers (any thread)
    FrameRef acquireLatest() const;
    FrameRef acquireById(std::uint64_t id) const;
    FrameRef waitNewer(std::uint64_t lastId, int timeoutMs) const;   // empty on timeout or close()
    std::uint64_t latestId() const { return latestId_.load(std::memory_order_acquire); }

    void close();                          // wakes every waiter; later waits return immediately
    bool closed() const { return closed_.load(std::memory_order_acquire); }

    int slots() const { return n_; }
    cv::Size size() const { return size_; }
    std::uint64_t starved() const { return starved_.load(std::memory_order_relaxed); }
    std::uint64_t commits() const { return commits_.load(std::memory_order_relaxed); }
    int referencedSlots() const;           // slots with at least one reader (diagnostics)
    const void* slotData(int slot) const;  // pixel pointer (tests: proves no reallocation)

private:
    friend class FrameRef;
    struct alignas(64) Slot {
        std::atomic<std::uint32_t> state{0};
        std::atomic<std::uint64_t> seq{0};
        FrameMeta meta;
        cv::Mat mat;
    };
    static constexpr std::uint32_t kWriter = 0x80000000u;
    void release(int slot) const;

    int n_;
    cv::Size size_;
    std::unique_ptr<Slot[]> slots_;
    std::atomic<std::uint64_t> latest_{0};   // 0 = nothing published yet
    std::uint64_t seqCounter_ = 0;           // writer only
    int next_ = 0;                           // writer only (round robin)
    std::atomic<std::uint64_t> starved_{0}, commits_{0}, latestId_{0};
    std::atomic<bool> closed_{false};
    mutable std::mutex waitMutex_;
    mutable std::condition_variable waitCv_;
};

}  // namespace rc::rt
