#include "AiWorker.h"

#include "Detector.h"

#include <iostream>

// ---------------------------------------------------------------- FrameHub
void FrameHub::publish(FramePacket packet) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        latest_ = std::move(packet);
    }
    cv_.notify_one();
}

bool FrameHub::waitNext(FramePacket& out, std::uint64_t lastId, int timeoutMs) {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait_for(lock, std::chrono::milliseconds(timeoutMs), [&] { return closed_ || latest_.id > lastId; });
    if (closed_ || latest_.id <= lastId) return false;
    out = latest_;
    return true;
}

void FrameHub::close() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        closed_ = true;
    }
    cv_.notify_all();
}

bool FrameHub::closed() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return closed_;
}

// ------------------------------------------------------------- ResultBoard
void ResultBoard::set(DetectionResult r) {
    std::lock_guard<std::mutex> lock(mutex_);
    result_ = std::move(r);
}

DetectionResult ResultBoard::get() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return result_;
}

// ---------------------------------------------------------------- AiWorker
AiWorker::AiWorker(FrameHub& hub, ResultBoard& board, const MapManager& map, AiOptions options)
    : hub_(hub), board_(board), map_(map), options_(std::move(options)) {}

AiWorker::~AiWorker() { stop(); }

void AiWorker::start() {
    if (thread_.joinable()) return;
    stop_ = false;
    thread_ = std::thread([this] {
        try { run(); }
        catch (const std::exception& e) { failed_ = true; std::cerr << "[AI] worker stopped: " << e.what() << std::endl; }
        catch (...) { failed_ = true; std::cerr << "[AI] worker stopped (unknown error)" << std::endl; }
    });
}

void AiWorker::stop() {
    stop_ = true;
    hub_.close();                         // 대기 중인 스레드를 깨운다
    if (thread_.joinable()) thread_.join();
}

void AiWorker::run() {
    Detector detector(options_.modelPath, options_.conf, options_.nms, options_.threads, options_.spin);
    if (!detector.ready()) {
        failed_ = true;
        std::cerr << "[AI] model load failed: " << options_.modelPath << std::endl;
        return;
    }
    ready_ = true;

    std::uint64_t lastId = 0;
    double emaMs = 0.0;
    auto windowStart = Clock::now();
    int windowCount = 0;

    while (!stop_.load()) {
        FramePacket packet;
        if (!hub_.waitNext(packet, lastId, 200)) {
            if (hub_.closed()) break;
            continue;
        }
        lastId = packet.id;

        DetectionResult result;
        result.frameId = packet.id;
        result.capturedAt = packet.capturedAt;
        result.pose = packet.pose;

        std::vector<cv::Point2f> centers;
        const auto t0 = Clock::now();
        try {
            detector.detectMultiplePersons(*packet.image, centers, result.boxes, result.confidences);
        } catch (const std::exception& e) {
            ++errors_;
            std::cerr << "[AI] inference error: " << e.what() << std::endl;
            result.boxes.clear();
            result.confidences.clear();
            centers.clear();
        }
        result.inferMs = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        result.relMeters.reserve(centers.size());
        for (const auto& c : centers) result.relMeters.push_back(map_.transformToRelativeMeters(c));
        result.finishedAt = Clock::now();
        result.valid = true;
        board_.set(std::move(result));

        ++processed_;
        ++windowCount;
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        emaMs = (emaMs == 0.0) ? ms : 0.9 * emaMs + 0.1 * ms;
        avgInferMs_ = emaMs;
        const double win = secondsSince(windowStart);
        if (win >= 1.0) {
            fps_ = windowCount / win;
            windowCount = 0;
            windowStart = Clock::now();
        }
    }
}
