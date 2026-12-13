#include "CameraService.h"

#include "core/Log.h"
#include "rt/CpuAffinity.h"
#include "rt/StageClock.h"

#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <sstream>

namespace rc {

struct CameraService::Shared {
    CameraConfig cfg;
    std::shared_ptr<FrameHub> hub;
    HealthCell health{"CAMERA"};
    std::atomic<bool> stop{false};
    std::atomic<bool> done{false};
    std::atomic<long long> lastFrameNs{0};   // steady_clock ns, 0 = never
    std::atomic<long long> openedNs{0};      // when the current stream was opened
    std::atomic<std::uint64_t> frames{0};
    std::atomic<double> fps{0.0};
    std::atomic<int> width{0}, height{0};
};

namespace {

long long nowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}

bool sleepUnlessStopped(const std::atomic<bool>& stop, int ms) {
    const auto until = Clock::now() + std::chrono::milliseconds(ms);
    while (!stop.load() && Clock::now() < until) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    return !stop.load();
}

// Maps stream timestamps (CAP_PROP_POS_MSEC, arbitrary origin) to CLOCK_MONOTONIC. The offset is the smallest
// (read time - pts) seen, i.e. the fastest delivery, which removes read-side jitter. Falls back to the read time
// when the backend gives no increasing timestamps; restarts when they jump back (file loop, reconnect).
struct PtsClock {
    double lastPtsMs = -1.0;
    std::int64_t offsetNs = 0;
    bool have = false;
    std::int64_t estimate(double ptsMs, std::int64_t readNs) {
        if (!(ptsMs > 0.0) || ptsMs <= lastPtsMs) {
            have = false;
            lastPtsMs = ptsMs > 0.0 ? ptsMs : -1.0;
            return readNs;
        }
        lastPtsMs = ptsMs;
        const auto p = static_cast<std::int64_t>(ptsMs * 1e6);
        const std::int64_t off = readNs - p;
        if (!have || off < offsetNs) {
            offsetNs = off;
            have = true;
        }
        return std::min(readNs, p + offsetNs);
    }
};

void syntheticFrame(cv::Mat& img, int w, int h, std::uint64_t n) {
    img.create(h, w, CV_8UC3);
    for (int y = 0; y < h; ++y) {
        auto* row = img.ptr<cv::Vec3b>(y);
        for (int x = 0; x < w; ++x)
            row[x] = cv::Vec3b(static_cast<uchar>(x * 255 / std::max(1, w)), static_cast<uchar>(y * 255 / std::max(1, h)), 96);
    }
    const double t = static_cast<double>(n) / 30.0;
    const cv::Point c(static_cast<int>(w / 2 + std::cos(t) * w / 3), static_cast<int>(h / 2 + std::sin(t) * h / 4));
    cv::circle(img, c, std::max(8, h / 12), cv::Scalar(255, 255, 255), cv::FILLED);
    cv::putText(img, "SYNTHETIC " + std::to_string(n), cv::Point(10, h - 12), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                cv::Scalar(0, 0, 0), 2);
}

struct OpenResult {
    std::unique_ptr<cv::VideoCapture> cap;
    std::string endpoint;
    double filePeriodS = 0.0;   // > 0 for files: pace playback
};

OpenResult openSource(const CameraConfig& cfg, std::string& why) {
    OpenResult r;
    auto cap = std::make_unique<cv::VideoCapture>();
    if (cfg.source == "libcamera") {
        if (!cfg.pipeline.empty() && cap->open(cfg.pipeline, cv::CAP_GSTREAMER)) {
            r.endpoint = "libcamerasrc (custom)";
        } else if (cfg.pipeline.empty() && cfg.bgrDirect &&
                   cap->open(CameraService::libcameraBgrPipeline(cfg.width, cfg.height, cfg.fps), cv::CAP_GSTREAMER)) {
            r.endpoint = "libcamerasrc BGR";
        } else if (cfg.pipeline.empty() &&
                   cap->open(CameraService::libcameraPipeline(cfg.width, cfg.height, cfg.fps), cv::CAP_GSTREAMER)) {
            r.endpoint = "libcamerasrc NV12";
        } else if (cfg.v4l2Fallback && cap->open(cfg.v4l2Index, cv::CAP_V4L2)) {
            cap->set(cv::CAP_PROP_FRAME_WIDTH, cfg.width);
            cap->set(cv::CAP_PROP_FRAME_HEIGHT, cfg.height);
            r.endpoint = "/dev/video" + std::to_string(cfg.v4l2Index);
        } else {
            why = "no camera detected";
            return r;
        }
    } else if (cfg.source == "v4l2") {
        if (!cap->open(cfg.v4l2Index, cv::CAP_V4L2)) {
            why = "cannot open /dev/video" + std::to_string(cfg.v4l2Index);
            return r;
        }
        cap->set(cv::CAP_PROP_FRAME_WIDTH, cfg.width);
        cap->set(cv::CAP_PROP_FRAME_HEIGHT, cfg.height);
        r.endpoint = "/dev/video" + std::to_string(cfg.v4l2Index);
    } else if (cfg.source.rfind("file:", 0) == 0) {
        const std::string path = cfg.source.substr(5);
        if (!cap->open(path)) {
            why = "cannot open " + path;
            return r;
        }
        const double f = cap->get(cv::CAP_PROP_FPS);
        r.filePeriodS = 1.0 / (f > 1.0 ? f : cfg.fps);
        r.endpoint = path;
    } else {
        why = "unknown camera source '" + cfg.source + "'";
        return r;
    }
    r.cap = std::move(cap);
    return r;
}

void captureLoopBody(const std::shared_ptr<CameraService::Shared>& s);

// Never lets an exception (cv::Exception from a backend, bad_alloc, ...) terminate the process.
void captureLoop(std::shared_ptr<CameraService::Shared> s) {
    const rt::RuntimeConfig rcfg = rt::runtimeConfig();
    rt::enterThread("rc-cap", rcfg.ioCore, rt::Sched::Fifo, rcfg.rt.capture);   // FIFO only where RLIMIT_RTPRIO allows
    while (!s->stop.load()) {
        try {
            captureLoopBody(s);
            break;
        } catch (const std::exception& e) {
            s->health.set(DeviceStatus::Fault, std::string("capture error: ") + e.what());
            sleepUnlessStopped(s->stop, 1000);
        }
    }
    s->done = true;
}

}  // namespace

std::string CameraService::libcameraPipeline(int width, int height, int fps) {
    std::ostringstream p;
    p << "libcamerasrc ! video/x-raw,width=" << width << ",height=" << height << ",format=NV12,framerate=" << fps
      << "/1 ! videoconvert ! video/x-raw,format=BGR ! queue max-size-buffers=1 leaky=downstream"
      << " ! appsink drop=true max-buffers=1 sync=false";
    return p.str();
}

std::string CameraService::libcameraBgrPipeline(int width, int height, int fps) {
    std::ostringstream p;
    p << "libcamerasrc ! video/x-raw,width=" << width << ",height=" << height << ",framerate=" << fps
      << "/1,format=BGR ! appsink drop=true max-buffers=1 sync=false";
    return p.str();
}

CameraService::CameraService(CameraConfig config, std::shared_ptr<FrameHub> hub)
    : cfg_(std::move(config)), shared_(std::make_shared<Shared>()) {
    shared_->cfg = cfg_;
    shared_->hub = std::move(hub);
    if (cfg_.source == "none") shared_->health.set(DeviceStatus::Disabled, "disabled in config");
}

CameraService::~CameraService() { stop(); }

void CameraService::start() {
    if (cfg_.source == "none" || thread_.joinable()) return;
    auto s = shared_;
    thread_ = std::thread([s] { captureLoop(s); });
}

void CameraService::stop() {
    if (!thread_.joinable()) return;
    shared_->stop = true;
    const auto deadline = Clock::now() + std::chrono::seconds(2);
    while (!shared_->done.load() && Clock::now() < deadline) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    if (shared_->done.load()) {
        thread_.join();
    } else {
        logWarn("CAMERA", "capture thread blocked in read(); detaching");
        thread_.detach();   // it only touches Shared, which it co-owns
    }
}

CameraSnapshot CameraService::snapshot() const {
    CameraSnapshot snap;
    snap.health = shared_->health.get();
    snap.frames = shared_->frames.load();
    snap.fps = shared_->fps.load();
    snap.size = cv::Size(shared_->width.load(), shared_->height.load());
    const long long last = shared_->lastFrameNs.load();
    if (last > 0) snap.lastFrameAgeS = static_cast<double>(nowNs() - last) / 1e9;
    // Measure from the later of "last frame" and "stream opened" so a stream that never delivers is caught too.
    const long long ref = std::max(last, shared_->openedNs.load());
    const double silentS = ref > 0 ? static_cast<double>(nowNs() - ref) / 1e9 : 0.0;
    if (snap.health.status == DeviceStatus::Ok && silentS * 1000.0 > cfg_.stallMs) {
        snap.health.status = DeviceStatus::Fault;
        snap.health.detail = "stalled (no frame for " + std::to_string(static_cast<int>(silentS)) + " s)";
    }
    return snap;
}

namespace {

void captureLoopBody(const std::shared_ptr<CameraService::Shared>& s) {
    const CameraConfig& cfg = s->cfg;
    rt::FramePool& pool = *s->hub->pool();
    Backoff backoff(1000, 10000);
    int fpsCount = 0;
    Clock::time_point fpsStart = Clock::now();
    cv::Mat scratch;   // read target when every slot is referenced: the frame is consumed and dropped

    // Frames are written straight into a pool slot (no per-frame allocation) and published by commit().
    auto finish = [&](int slot, const cv::Mat& frame, std::int64_t tCaptureNs) {
        s->width = frame.cols;
        s->height = frame.rows;
        if (slot >= 0) {
            rt::FrameMeta meta;
            meta.tCaptureNs = tCaptureNs;
            pool.commit(slot, meta);
        }
        s->lastFrameNs = nowNs();
        ++s->frames;
        ++fpsCount;
        const double el = secondsSince(fpsStart);
        if (el >= 1.0) {
            s->fps = fpsCount / el;
            fpsCount = 0;
            fpsStart = Clock::now();
        }
    };

    if (cfg.source == "synthetic") {
        s->health.set(DeviceStatus::Ok, "synthetic test pattern", "synthetic");
        const auto period = std::chrono::microseconds(1000000 / std::max(1, cfg.fps));
        auto next = Clock::now();
        std::uint64_t n = 0;
        while (!s->stop.load()) {
            const int slot = pool.beginWrite();
            cv::Mat& dst = slot >= 0 ? pool.writeBuffer(slot) : scratch;
            syntheticFrame(dst, cfg.width, cfg.height, n++);
            finish(slot, dst, rt::nowNs());
            next += period;
            std::this_thread::sleep_until(next);
        }
        return;
    }

    while (!s->stop.load()) {
        if (!backoff.ready()) {
            if (!sleepUnlessStopped(s->stop, static_cast<int>(std::min<long long>(backoff.waitMs(), 500)))) break;
            continue;
        }
        std::string why;
        // libcamera / GStreamer start their own threads while the source opens, and those inherit the caller's
        // class: open as OTHER so only rc-cap itself runs FIFO (ARCHITECTURE_V3 §4.1, library threads OTHER).
        rt::setSched(rt::Sched::Other);
        OpenResult src = openSource(cfg, why);
        rt::setSched(rt::Sched::Fifo, rt::runtimeConfig().rt.capture);   // stays OTHER where not allowed
        if (!src.cap) {
            s->health.set(DeviceStatus::Absent, why);
            backoff.fail();
            continue;
        }
        s->openedNs = nowNs();
        s->health.set(DeviceStatus::Ok, "streaming", src.endpoint);
        backoff.reset();

        int failures = 0;
        auto lastGood = Clock::now();
        auto nextFileFrame = Clock::now();
        PtsClock pts;
        while (!s->stop.load()) {
            if (src.filePeriodS > 0.0) {
                std::this_thread::sleep_until(nextFileFrame);
                nextFileFrame += std::chrono::microseconds(static_cast<long long>(src.filePeriodS * 1e6));
            }
            const int slot = pool.beginWrite();
            cv::Mat& frame = slot >= 0 ? pool.writeBuffer(slot) : scratch;
            if (src.cap->read(frame) && !frame.empty()) {
                const std::int64_t tRead = rt::nowNs();
                failures = 0;
                lastGood = Clock::now();
                if (frame.type() != CV_8UC3) {
                    cv::Mat bgr;
                    if (frame.channels() == 1) cv::cvtColor(frame, bgr, cv::COLOR_GRAY2BGR);
                    else if (frame.channels() == 4) cv::cvtColor(frame, bgr, cv::COLOR_BGRA2BGR);
                    if (bgr.empty()) {
                        if (slot >= 0) pool.abort(slot);
                        continue;
                    }
                    frame = bgr;
                }
                finish(slot, frame, pts.estimate(src.cap->get(cv::CAP_PROP_POS_MSEC), tRead));
                continue;
            }
            if (slot >= 0) pool.abort(slot);
            ++failures;
            if (src.filePeriodS > 0.0 && failures == 1 && src.cap->set(cv::CAP_PROP_POS_FRAMES, 0)) continue;   // loop file
            if (failures >= 10 || secondsSince(lastGood) * 1000.0 > cfg.stallMs) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        src.cap->release();
        if (s->stop.load()) break;
        s->health.set(DeviceStatus::Fault, "stream lost, reconnecting", src.endpoint);
        backoff.fail();
    }
}

}  // namespace
}  // namespace rc
