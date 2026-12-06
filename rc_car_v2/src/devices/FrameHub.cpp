#include "FrameHub.h"

namespace rc {

void FrameHub::publish(std::shared_ptr<const cv::Mat> image, Clock::time_point capturedAt) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        latest_.image = std::move(image);
        latest_.capturedAt = capturedAt;
        ++latest_.id;
    }
    cv_.notify_all();
}

FramePacket FrameHub::latest() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return latest_;
}

bool FrameHub::waitNext(FramePacket& out, std::uint64_t lastId, int timeoutMs) {
    std::unique_lock<std::mutex> lock(mutex_);
    const bool ok = cv_.wait_for(lock, std::chrono::milliseconds(timeoutMs),
                                 [&] { return closed_ || latest_.id > lastId; });
    if (!ok || closed_) return false;
    out = latest_;
    return true;
}

bool FrameHub::closed() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return closed_;
}

void FrameHub::close() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        closed_ = true;
    }
    cv_.notify_all();
}

}  // namespace rc
