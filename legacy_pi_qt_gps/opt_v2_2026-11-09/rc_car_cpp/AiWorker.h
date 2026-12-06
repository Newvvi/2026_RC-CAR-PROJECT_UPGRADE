#pragma once
// 카메라 스레드(main) -> AI 스레드 -> 결과 보드.
//  - FrameHub: 최신 프레임 한 장만 보관한다. AI가 느리면 오래된 프레임은 건너뛴다(대기열 없음).
//  - 같은 프레임을 두 번 추론하지 않고, 새 프레임이 올 때까지 잠든다(원본은 같은 프레임을 반복 추론했음).
//  - 결과에는 '촬영 시점'의 차량 자세를 같이 실어서, 추론 지연 동안 차가 돌아도 지도 위치가 어긋나지 않는다.
#include "Common.h"
#include "MapManager.h"

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <opencv2/opencv.hpp>
#include <string>
#include <thread>
#include <vector>

struct Pose {
    bool gpsValid = false;
    double lat = 0.0, lon = 0.0;
    bool hasHeading = false;
    double headingDeg = 0.0;       // 진북 기준
};

struct FramePacket {
    std::shared_ptr<const cv::Mat> image;
    std::uint64_t id = 0;
    Clock::time_point capturedAt{};
    Pose pose;
};

class FrameHub {
public:
    void publish(FramePacket packet);
    // lastId보다 새로운 프레임이 올 때까지 대기. 종료되었거나 시간 초과면 false.
    bool waitNext(FramePacket& out, std::uint64_t lastId, int timeoutMs);
    void close();
    bool closed() const;

private:
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    FramePacket latest_;
    bool closed_ = false;
};

struct DetectionResult {
    bool valid = false;
    std::uint64_t frameId = 0;
    Clock::time_point capturedAt{};
    Clock::time_point finishedAt{};
    double inferMs = 0.0;          // 전처리+추론+후처리
    Pose pose;
    std::vector<cv::Rect> boxes;
    std::vector<float> confidences;
    std::vector<cv::Point2f> relMeters;   // x 전방, y 우측
};

class ResultBoard {
public:
    void set(DetectionResult r);
    DetectionResult get() const;

private:
    mutable std::mutex mutex_;
    DetectionResult result_;
};

struct AiOptions {
    std::string modelPath;
    float conf = 0.25f, nms = 0.50f;
    int threads = 2;
    bool spin = false;
};

class AiWorker {
public:
    AiWorker(FrameHub& hub, ResultBoard& board, const MapManager& map, AiOptions options);
    ~AiWorker();
    AiWorker(const AiWorker&) = delete;
    AiWorker& operator=(const AiWorker&) = delete;

    void start();
    void stop();

    bool ready() const { return ready_.load(); }
    bool failed() const { return failed_.load(); }
    double avgInferMs() const { return avgInferMs_.load(); }
    double fps() const { return fps_.load(); }
    std::uint64_t processedFrames() const { return processed_.load(); }
    std::uint64_t errorCount() const { return errors_.load(); }

private:
    void run();

    FrameHub& hub_;
    ResultBoard& board_;
    const MapManager& map_;
    AiOptions options_;
    std::thread thread_;
    std::atomic<bool> stop_{false}, ready_{false}, failed_{false};
    std::atomic<double> avgInferMs_{0.0}, fps_{0.0};
    std::atomic<std::uint64_t> processed_{0}, errors_{0};
};
