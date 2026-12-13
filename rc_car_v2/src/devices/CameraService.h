#pragma once
// Camera capture thread with reconnect. Sources:
//   "libcamera"   GStreamer libcamerasrc (Pi camera), falls back to V4L2 when v4l2Fallback
//   "v4l2"        /dev/video<v4l2Index>
//   "file:PATH"   video file, looped at its own fps (offline testing)
//   "synthetic"   generated test pattern (no hardware)
//   "none"        disabled
// OpenCV read() can block forever on a dead pipeline; that only freezes this thread. snapshot() reports
// FAULT ("stalled") when no frame arrived for stallMs, and stop() gives up waiting after 2 s.
#include "FrameHub.h"
#include "core/DeviceHealth.h"

#include <atomic>
#include <memory>
#include <string>
#include <thread>

namespace rc {

struct CameraConfig {
    std::string source = "libcamera";
    int width = 448, height = 336, fps = 30;
    std::string pipeline;             // custom GStreamer pipeline (overrides libcamera default)
    int v4l2Index = 0;
    bool v4l2Fallback = true;
    int stallMs = 1500;
    // V3: libcamera delivers BGR itself (no videoconvert, no queue); falls back to the V2 NV12 pipeline.
    bool bgrDirect = true;
};

struct CameraSnapshot {
    DeviceHealth health;
    double fps = 0.0;
    std::uint64_t frames = 0;
    double lastFrameAgeS = -1.0;
    cv::Size size;
};

class CameraService {
public:
    CameraService(CameraConfig config, std::shared_ptr<FrameHub> hub);
    ~CameraService();
    CameraService(const CameraService&) = delete;
    CameraService& operator=(const CameraService&) = delete;

    void start();
    void stop();
    CameraSnapshot snapshot() const;

    static std::string libcameraPipeline(int width, int height, int fps);      // V2: NV12 + videoconvert
    static std::string libcameraBgrPipeline(int width, int height, int fps);   // V3: BGR from the ISP

    struct Shared;   // opaque; outlives this object if the capture thread hangs

private:
    CameraConfig cfg_;
    std::shared_ptr<Shared> shared_;
    std::thread thread_;
};

}  // namespace rc
