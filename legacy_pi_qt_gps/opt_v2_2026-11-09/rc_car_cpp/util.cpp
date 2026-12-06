#include "util.h"

#include <cerrno>
#include <chrono>
#include <cstring>
#include <ctime>
#include <iomanip>
#include <sstream>

std::runtime_error systemError(const std::string& message) {
    return std::runtime_error(message + ": " + std::strerror(errno));
}

std::string makePipeline(int width, int height, int fps) {
    std::ostringstream pipeline;
    // 문자열 끝에 줄바꿈이 들어가면 GStreamer 파이프라인이 오작동한다(원본 주석 유지).
    pipeline << "libcamerasrc ! video/x-raw,width=" << width << ",height=" << height
             << ",format=NV12,framerate=" << fps << "/1 ! videoconvert ! video/x-raw,format=BGR "
             << "! queue max-size-buffers=1 leaky=downstream ! appsink drop=true max-buffers=1 sync=false";
    return pipeline.str();
}

std::string makePipelineBgr(int width, int height, int fps) {
    std::ostringstream pipeline;
    pipeline << "libcamerasrc ! video/x-raw,width=" << width << ",height=" << height
             << ",format=BGR,framerate=" << fps << "/1 "
             << "! queue max-size-buffers=1 leaky=downstream ! appsink drop=true max-buffers=1 sync=false";
    return pipeline.str();
}

std::string timestampString() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t time = std::chrono::system_clock::to_time_t(now);
    std::tm local{};
    localtime_r(&time, &local);
    std::ostringstream out;
    out << std::put_time(&local, "%Y%m%d_%H%M%S");
    return out.str();
}

std::string makePhotoFilename() { return "robot_photo_" + timestampString() + ".jpg"; }
