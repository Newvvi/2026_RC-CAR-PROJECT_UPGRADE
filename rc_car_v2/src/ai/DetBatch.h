#pragma once
// Fixed-size detection batch handed from rc-ai to rc-pfc through an SPSC ring (ARCHITECTURE_V3 §5.4).
// Trivially copyable on purpose: no heap, safe to copy across threads, ~3 KB.
#include <array>
#include <cstdint>

namespace rc::ai {

enum DetFlag : std::uint8_t {
    kDetFromRoi = 1u << 0,    // came from a high-resolution ROI pass
    kDetRoiEdgeL = 1u << 1,   // touches an ROI border that lies inside the frame (box may be cut there)
    kDetRoiEdgeR = 1u << 2,
    kDetRoiEdgeT = 1u << 3,
    kDetRoiEdgeB = 1u << 4,   // bottom cut: the foot row is not a valid ground measurement
};

struct Det {
    float x1 = 0, y1 = 0, x2 = 0, y2 = 0;   // frame pixels
    float score = 0;
    std::uint8_t flags = 0;
};

struct DetBatch {
    static constexpr int kMaxDets = 128;
    std::uint64_t frameId = 0;
    std::int64_t tCaptureNs = 0, tCommitNs = 0, tDoneNs = 0;   // sensor time, slot commit, inference done
    std::uint32_t modelEpoch = 0;          // incremented on every hot swap
    float opThr = 0.25f, thrLow = 0.10f;   // copied per batch from the model card (swap-safe)
    float footErr = 0.03f;                 // model's median relative foot error (tracker/EKF noise prior)
    std::uint16_t frameW = 0, frameH = 0, count = 0;
    std::uint8_t roiMode = 0;              // 0 full frame, 1 ROI pass
    std::array<Det, kMaxDets> dets{};
    float preMs = 0, inferMs = 0, postMs = 0;
};

}  // namespace rc::ai
