#pragma once
// Latest-frame-only mailbox between the camera thread and its consumers (AI, UI).
// Slow consumers skip frames; nothing queues up, so latency never accumulates.
#include "core/Clock.h"

#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <opencv2/core.hpp>

namespace rc {

struct FramePacket {
    std::shared_ptr<const cv::Mat> image;   // BGR, CV_8UC3
    std::uint64_t id = 0;                    // 0 = no frame yet
    Clock::time_point capturedAt{};
};

class FrameHub {
public:
    void publish(std::shared_ptr<const cv::Mat> image, Clock::time_point capturedAt);
    FramePacket latest() const;
    // Waits for a frame newer than lastId. false on timeout or close().
    bool waitNext(FramePacket& out, std::uint64_t lastId, int timeoutMs);
    void close();
    bool closed() const;

private:
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    FramePacket latest_;
    bool closed_ = false;
};

}  // namespace rc
