#pragma once
// Latest-frame-only mailbox between the camera thread and its consumers (AI, UI).
// Slow consumers skip frames; nothing queues up, so latency never accumulates.
// V3: a facade over rt::FramePool (preallocated slots, lock-free hand-off). The V2 API stays: a FramePacket's
// image is an aliasing shared_ptr that keeps its pool slot referenced for as long as the packet lives.
// Hot paths (camera, AI) use pool() directly and avoid the shared_ptr.
#include "core/Clock.h"
#include "rt/FramePool.h"

#include <cstdint>
#include <memory>
#include <opencv2/core.hpp>

namespace rc {

struct FramePacket {
    std::shared_ptr<const cv::Mat> image;   // BGR, CV_8UC3
    std::uint64_t id = 0;                    // 0 = no frame yet
    Clock::time_point capturedAt{};
};

class FrameHub {
public:
    static constexpr int kDefaultSlots = 6;
    FrameHub();   // kDefaultSlots slots of 448x336 (a slot is reallocated if frames of another size arrive)
    explicit FrameHub(std::shared_ptr<rt::FramePool> pool);

    // Copies `image` into a free slot. Dropped (counted in pool()->starved()) when every slot is referenced.
    void publish(std::shared_ptr<const cv::Mat> image, Clock::time_point capturedAt);
    FramePacket latest() const;
    // Waits for a frame newer than lastId. false on timeout or close().
    bool waitNext(FramePacket& out, std::uint64_t lastId, int timeoutMs);
    void close();
    bool closed() const;
    const std::shared_ptr<rt::FramePool>& pool() const { return pool_; }

private:
    FramePacket wrap(rt::FrameRef ref) const;
    std::shared_ptr<rt::FramePool> pool_;
};

}  // namespace rc
