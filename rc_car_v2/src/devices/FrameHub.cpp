#include "FrameHub.h"

#include "rt/StageClock.h"

namespace rc {
namespace {
// Owns one slot reference (and the pool) for as long as any FramePacket copy shares it.
struct SlotHolder {
    std::shared_ptr<rt::FramePool> pool;
    rt::FrameRef ref;
    cv::Mat view;   // header over the slot pixels
};
}  // namespace

FrameHub::FrameHub() : FrameHub(std::make_shared<rt::FramePool>(kDefaultSlots, cv::Size(448, 336))) {}

FrameHub::FrameHub(std::shared_ptr<rt::FramePool> pool) : pool_(std::move(pool)) {}

void FrameHub::publish(std::shared_ptr<const cv::Mat> image, Clock::time_point capturedAt) {
    if (!image || image->empty()) return;
    const int slot = pool_->beginWrite();
    if (slot < 0) return;
    image->copyTo(pool_->writeBuffer(slot));
    rt::FrameMeta meta;
    meta.tCaptureNs = rt::toNs(capturedAt);
    pool_->commit(slot, meta);
}

FramePacket FrameHub::wrap(rt::FrameRef ref) const {
    FramePacket p;
    if (!ref) return p;
    p.id = ref.meta().id;
    p.capturedAt = rt::fromNs(ref.meta().tCaptureNs);
    auto h = std::make_shared<SlotHolder>();
    h->pool = pool_;
    h->view = ref.mat();
    h->ref = std::move(ref);
    p.image = std::shared_ptr<const cv::Mat>(h, &h->view);
    return p;
}

FramePacket FrameHub::latest() const { return wrap(pool_->acquireLatest()); }

bool FrameHub::waitNext(FramePacket& out, std::uint64_t lastId, int timeoutMs) {
    rt::FrameRef ref = pool_->waitNewer(lastId, timeoutMs);
    if (!ref) return false;
    out = wrap(std::move(ref));
    return true;
}

bool FrameHub::closed() const { return pool_->closed(); }

void FrameHub::close() { pool_->close(); }

}  // namespace rc
