#include "VideoRecorder.h"

#include "core/Log.h"
#include "rt/CpuAffinity.h"

#include <opencv2/videoio.hpp>

#include <cstdio>
#include <utility>

namespace rc::telemetry {

VideoRecorder::VideoRecorder(VideoConfig cfg, FrameSource src) : cfg_(std::move(cfg)), src_(std::move(src)) {}

VideoRecorder::~VideoRecorder() { stop(); }

std::string VideoRecorder::gstPipeline(const std::string& path, int bitrate) {
    return "appsrc ! videoconvert ! video/x-raw,format=I420 ! v4l2h264enc extra-controls=\"controls,video_bitrate=" +
           std::to_string(bitrate) + "\" ! video/x-h264,level=(string)4 ! h264parse ! matroskamux ! filesink location=" +
           path;
}

bool VideoRecorder::start(const std::string& dir) {
    if (!src_ || thread_.joinable()) return false;
    stop_.store(false);
    frames_.store(0);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        backend_.clear();
        error_.clear();
    }
    running_.store(true);
    thread_ = std::thread([this, dir] { run(dir); });
    return true;
}

void VideoRecorder::stop() {
    stop_.store(true);
    if (thread_.joinable()) thread_.join();
    running_.store(false);
}

std::string VideoRecorder::status() const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!error_.empty()) return "error: " + error_;
    if (backend_.empty()) return running_.load() ? "starting" : "";
    return backend_ + " " + std::to_string(frames_.load()) + " fr";
}

bool VideoRecorder::open(cv::VideoWriter& w, const std::string& dir, cv::Size size, std::string& backend) const {
    const double fps = cfg_.fps > 0.0 ? cfg_.fps : 30.0;
    if (cfg_.encoder != "mjpg") {
        try {
            if (w.open(gstPipeline(dir + "/video.mkv", cfg_.bitrate), cv::CAP_GSTREAMER, 0, fps, size, true)) {
                backend = "h264";
                return true;
            }
        } catch (const cv::Exception&) {
        }
    }
    if (cfg_.encoder != "h264") {
        try {
            if (w.open(dir + "/video.avi", cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), fps, size, true)) {
                backend = "mjpg";
                return true;
            }
        } catch (const cv::Exception&) {
        }
    }
    return false;
}

void VideoRecorder::run(std::string dir) {
    const rt::RuntimeConfig rc = rt::runtimeConfig();
    rt::enterThread("rc-rec", rc.ioCore, rt::Sched::Batch, 0, 10);
    cv::VideoWriter writer;
    std::FILE* index = nullptr;
    cv::Mat frame;
    cv::Size size;
    std::uint64_t lastId = 0, id = 0, n = 0;
    std::int64_t tNs = 0;
    std::string backend, error;
    while (!stop_.load()) {
        if (!src_(lastId, 200, frame, id, tNs)) continue;
        lastId = id;
        if (frame.empty() || frame.type() != CV_8UC3) continue;
        if (!writer.isOpened()) {
            if (!open(writer, dir, frame.size(), backend)) {
                error = "no video encoder (OpenCV without GStreamer and MJPG failed)";
                break;
            }
            size = frame.size();
            index = std::fopen((dir + "/frames.csv").c_str(), "w");
            if (index) std::fputs("index,frame_id,t_mono_ns\n", index);
            {
                std::lock_guard<std::mutex> lock(mutex_);
                backend_ = backend;
            }
            logInfo("REC", "recording " + backend + " " + std::to_string(size.width) + "x" + std::to_string(size.height) +
                               " -> " + dir);
        }
        if (frame.size() != size) {
            error = "camera size changed: recording stopped";
            break;
        }
        try {
            writer.write(frame);
        } catch (const cv::Exception& e) {
            error = std::string("write failed: ") + e.what();
            break;
        }
        if (index)
            std::fprintf(index, "%llu,%llu,%lld\n", static_cast<unsigned long long>(n), static_cast<unsigned long long>(id),
                         static_cast<long long>(tNs));
        ++n;
        frames_.store(n);
    }
    if (writer.isOpened()) writer.release();
    if (index) std::fclose(index);
    if (!error.empty()) logWarn("REC", error);
    else if (n > 0) logInfo("REC", "stopped after " + std::to_string(n) + " frames");
    {
        std::lock_guard<std::mutex> lock(mutex_);
        error_ = error;
    }
    running_.store(false);
}

}  // namespace rc::telemetry
