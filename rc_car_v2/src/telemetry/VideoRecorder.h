#pragma once
// Camera recorder (ARCHITECTURE_V3 §6.5). Own thread "rc-rec" (SCHED_BATCH nice 10, I/O core): every new camera
// frame is copied once and handed to cv::VideoWriter.
//   h264: appsrc ! videoconvert ! I420 ! v4l2h264enc (Pi hardware encoder) ! h264parse ! matroskamux -> video.mkv
//   mjpg: OpenCV's own MJPG writer -> video.avi (no GStreamer in OpenCV, or no hardware encoder)
// frames.csv beside the video maps each written frame to its frame_id and capture time (sync with telemetry.csv),
// so a recording can be replayed through camera.source=file: and the tracker tuned offline.
#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

namespace rc::telemetry {

struct VideoConfig {
    int bitrate = 2'000'000;
    double fps = 30.0;                // nominal camera rate (container timing)
    std::string encoder = "auto";     // auto (h264, then mjpg) | h264 | mjpg
};

class VideoRecorder {
public:
    // Waits up to timeoutMs for a frame newer than lastId and copies it (BGR) into out. false on timeout.
    using FrameSource =
        std::function<bool(std::uint64_t lastId, int timeoutMs, cv::Mat& out, std::uint64_t& id, std::int64_t& tNs)>;

    VideoRecorder(VideoConfig cfg, FrameSource src);
    ~VideoRecorder();
    VideoRecorder(const VideoRecorder&) = delete;
    VideoRecorder& operator=(const VideoRecorder&) = delete;

    bool start(const std::string& dir);   // false when already recording or without a frame source
    void stop();                          // idempotent; finalises the file
    bool recording() const { return running_.load(); }
    std::uint64_t frames() const { return frames_.load(); }
    std::string status() const;           // "h264 532 fr", "mjpg 10 fr", "error: ...", ""
    static std::string gstPipeline(const std::string& path, int bitrate);

private:
    void run(std::string dir);
    bool open(cv::VideoWriter& w, const std::string& dir, cv::Size size, std::string& backend) const;

    VideoConfig cfg_;
    FrameSource src_;
    std::thread thread_;
    std::atomic<bool> stop_{false}, running_{false};
    std::atomic<std::uint64_t> frames_{0};
    mutable std::mutex mutex_;
    std::string backend_, error_;
};

}  // namespace rc::telemetry
