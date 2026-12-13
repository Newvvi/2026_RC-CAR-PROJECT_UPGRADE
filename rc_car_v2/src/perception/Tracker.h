#pragma once
// ByteTrack-lite multi-person tracker (ARCHITECTURE_V3 §6.2). Kalman boxes in frame pixels; per batch:
//  0. predict every track to the capture time and apply the camera-yaw shift (CameraMotion)
//  1. high-confidence detections (>= opThr) vs all tracks: Hungarian on 1 - IoU, gate IoU >= 0.2; small boxes
//     (h < 40 px) may also match on the foot-point Mahalanobis distance (chi2_2 <= 9.21) at cost 0.9
//  2. low-confidence detections (thrLow..opThr) vs the remaining active tracks, IoU >= 0.5
//  3. unmatched tentative tracks die, confirmed ones become LOST and are deleted after maxAge
//  4. unmatched high detections with score >= opThr + 0.05 start TENTATIVE tracks (unless they duplicate a box
//     already tracked in this batch, IoU >= 0.7); nInit hits confirm
// Deterministic (monotonic IDs, stable order), fixed capacity, no allocation.
#include "GroundEkf.h"
#include "Hungarian.h"
#include "KalmanBox.h"
#include "ai/DetBatch.h"

#include <array>
#include <cstdint>

namespace rc::perception {

struct TrackerConfig {
    float matchIou = 0.2f;
    float lowIou = 0.5f;
    float newTrackMargin = 0.05f;
    float duplicateIou = 0.7f;  // no birth from a box this similar to a track measured in the same batch
    int nInit = 2;
    int maxAgeMs = 700;
    int freshMs = 300;          // control uses only tracks measured this recently
    float smallBoxPx = 40.f;
    double chi2Gate = 9.21;
    double smallCost = 0.9;
    KalmanNoise noise;
};

enum class TrackState : std::uint8_t { Tentative, Confirmed, Lost };
const char* toString(TrackState s);

struct Track {
    std::uint32_t id = 0;
    TrackState state = TrackState::Tentative;
    KalmanBox kf;
    std::int64_t tStateNs = 0;     // time the Kalman state refers to
    std::int64_t tUpdateNs = 0;    // last measurement
    std::int64_t tBornNs = 0;
    std::uint16_t hits = 0;
    float score = 0.f;
    std::uint8_t detFlags = 0;     // flags of the last associated detection
    bool footValid = true;         // that detection's bottom edge is the real foot row
    bool truncated = false;        // that detection touched the frame bottom
    bool updated = false;          // measured by the last update()
    float footU = 0.f, footV = 0.f, boxH = 0.f;   // raw foot pixel and height of that detection
    GroundEkf ground;              // driven by rc-pfc
    std::int64_t tGroundNs = 0;    // time the ground state refers to

    bool confirmed() const { return state != TrackState::Tentative; }
    bool fresh(std::int64_t nowNs, int freshMs) const {
        return nowNs - tUpdateNs <= static_cast<std::int64_t>(freshMs) * 1'000'000;
    }
};

class Tracker {
public:
    static constexpr int kMaxTracks = 32;

    explicit Tracker(TrackerConfig cfg = {});
    void reset();
    // One batch, in frame order. shiftU = image shift (px, + right) from the camera yaw since the previous batch.
    void update(const ai::DetBatch& b, float shiftU);
    int size() const { return n_; }
    const Track& operator[](int i) const { return tracks_[static_cast<std::size_t>(i)]; }
    Track& at(int i) { return tracks_[static_cast<std::size_t>(i)]; }
    const Track* find(std::uint32_t id) const;
    Track* find(std::uint32_t id);
    // Box of `t` predicted to tNs without changing the track (display / control between batches).
    void predictBox(const Track& t, std::int64_t tNs, float& x1, float& y1, float& x2, float& y2) const;
    const TrackerConfig& config() const { return cfg_; }
    std::uint32_t idsIssued() const { return nextId_ - 1; }

private:
    void applyMatch(Track& tr, const ai::Det& d, const ai::DetBatch& b);
    void compact();

    TrackerConfig cfg_;
    std::array<Track, kMaxTracks> tracks_{};
    int n_ = 0;
    std::uint32_t nextId_ = 1;
    Hungarian hung_;
    // per-update scratch
    std::array<int, ai::DetBatch::kMaxDets> high_{}, low_{};
    std::array<bool, ai::DetBatch::kMaxDets> detUsed_{};
    std::array<bool, kMaxTracks> matched_{}, dead_{};
    std::array<int, kMaxTracks> rows_{};
    std::array<int, Hungarian::kMaxRows> assign_{};
};

float boxIou(float ax1, float ay1, float ax2, float ay2, float bx1, float by1, float bx2, float by2);

}  // namespace rc::perception
