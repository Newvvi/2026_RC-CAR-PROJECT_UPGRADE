#include "FramePool.h"

#include "StageClock.h"

#include <algorithm>

namespace rc::rt {

const cv::Mat& FrameRef::mat() const { return pool_->slots_[slot_].mat; }

const FrameMeta& FrameRef::meta() const { return pool_->slots_[slot_].meta; }

void FrameRef::reset() {
    if (pool_) pool_->release(slot_);
    pool_ = nullptr;
    slot_ = -1;
}

FramePool::FramePool(int slots, cv::Size size)
    : n_(std::clamp(slots, 2, kMaxSlots)),
      size_(size.width > 0 && size.height > 0 ? size : cv::Size(448, 336)),
      slots_(std::make_unique<Slot[]>(static_cast<std::size_t>(n_))) {
    for (int i = 0; i < n_; ++i) slots_[i].mat.create(size_, CV_8UC3);
}

int FramePool::beginWrite() {
    const std::uint64_t latest = latest_.load(std::memory_order_relaxed);
    const int latestSlot = latest == 0 ? -1 : static_cast<int>(latest & 0xFFu);
    for (int k = 0; k < n_; ++k) {
        const int i = (next_ + k) % n_;
        if (i == latestSlot) continue;   // the newest frame stays readable while the next one is written
        std::uint32_t expected = 0;
        if (slots_[i].state.compare_exchange_strong(expected, kWriter, std::memory_order_acquire,
                                                    std::memory_order_relaxed)) {
            next_ = (i + 1) % n_;
            slots_[i].seq.store(0, std::memory_order_relaxed);   // unpublished: acquireById() skips it
            slots_[i].meta.id = 0;
            return i;
        }
    }
    starved_.fetch_add(1, std::memory_order_relaxed);
    return -1;
}

cv::Mat& FramePool::writeBuffer(int slot) { return slots_[slot].mat; }

void FramePool::commit(int slot, const FrameMeta& meta) {
    Slot& s = slots_[slot];
    s.meta = meta;
    if (s.meta.id == 0) s.meta.id = latestId_.load(std::memory_order_relaxed) + 1;
    if (s.meta.tCommitNs == 0) s.meta.tCommitNs = nowNs();
    if (s.meta.tCaptureNs == 0) s.meta.tCaptureNs = s.meta.tCommitNs;
    s.meta.w = static_cast<std::uint16_t>(s.mat.cols);
    s.meta.h = static_cast<std::uint16_t>(s.mat.rows);
    const std::uint64_t id = s.meta.id;
    const std::uint64_t seq = ++seqCounter_;
    s.seq.store(seq, std::memory_order_relaxed);
    s.state.fetch_and(~kWriter, std::memory_order_release);
    latest_.store((seq << 8) | static_cast<std::uint64_t>(slot), std::memory_order_release);
    latestId_.store(id, std::memory_order_release);
    commits_.fetch_add(1, std::memory_order_relaxed);
    { std::lock_guard<std::mutex> lock(waitMutex_); }   // pairs with the predicate check in waitNewer()
    waitCv_.notify_all();
}

void FramePool::abort(int slot) { slots_[slot].state.fetch_and(~kWriter, std::memory_order_release); }

FrameRef FramePool::acquireLatest() const {
    for (int attempt = 0; attempt < 64; ++attempt) {
        const std::uint64_t latest = latest_.load(std::memory_order_acquire);
        if (latest == 0) return {};
        const int i = static_cast<int>(latest & 0xFFu);
        const std::uint64_t seq = latest >> 8;
        Slot& s = slots_[i];
        const std::uint32_t prev = s.state.fetch_add(1, std::memory_order_acq_rel);
        if ((prev & kWriter) == 0 && s.seq.load(std::memory_order_acquire) == seq) return FrameRef(this, i);
        s.state.fetch_sub(1, std::memory_order_release);   // being rewritten or recycled: retry with the new latest
    }
    return {};
}

FrameRef FramePool::acquireById(std::uint64_t id) const {
    if (id == 0) return {};
    for (int i = 0; i < n_; ++i) {
        Slot& s = slots_[i];
        const std::uint32_t prev = s.state.fetch_add(1, std::memory_order_acq_rel);
        if ((prev & kWriter) == 0 && s.seq.load(std::memory_order_acquire) != 0 && s.meta.id == id)
            return FrameRef(this, i);
        s.state.fetch_sub(1, std::memory_order_release);
    }
    return {};
}

FrameRef FramePool::waitNewer(std::uint64_t lastId, int timeoutMs) const {
    if (latestId() <= lastId && !closed()) {
        std::unique_lock<std::mutex> lock(waitMutex_);
        waitCv_.wait_for(lock, std::chrono::milliseconds(std::max(0, timeoutMs)),
                         [&] { return closed() || latestId() > lastId; });
    }
    if (closed()) return {};
    FrameRef r = acquireLatest();
    if (r && r.meta().id > lastId) return r;
    return {};
}

void FramePool::close() {
    {
        std::lock_guard<std::mutex> lock(waitMutex_);
        closed_.store(true, std::memory_order_release);
    }
    waitCv_.notify_all();
}

int FramePool::referencedSlots() const {
    int n = 0;
    for (int i = 0; i < n_; ++i)
        if ((slots_[i].state.load(std::memory_order_acquire) & ~kWriter) != 0) ++n;
    return n;
}

const void* FramePool::slotData(int slot) const { return slots_[slot].mat.data; }

void FramePool::release(int slot) const { slots_[slot].state.fetch_sub(1, std::memory_order_release); }

}  // namespace rc::rt
