#pragma once
// rc-pfc output (ARCHITECTURE_V3 §5.4): tracks, ego motion and control state of one control cycle, published
// through a Seqlock for the HUD, telemetry and tests. Trivially copyable on purpose (~3 KB).
#include <array>
#include <cstdint>
#include <cstdio>

namespace rc::fusion {

enum TrackFlag : std::uint16_t {
    kTrkConfirmed = 1u << 0,
    kTrkFresh = 1u << 1,           // measured within the control freshness window (300 ms)
    kTrkTruncated = 1u << 2,       // box bottom at the frame edge: feet not visible, person very close
    kTrkAboveHorizon = 1u << 3,    // foot row at/above the horizon band: no ground solution
    kTrkCalibInvalid = 1u << 4,    // mount not centred: homography not valid
    kTrkGround = 1u << 5,          // ground state valid (EKF initialised)
    kTrkFromRoi = 1u << 6,
    kTrkLocked = 1u << 7,          // the follow target
    kTrkInCorridor = 1u << 8,      // inside the AEB corridor (computed by the AEB supervisor)
};

struct TrackOut {
    std::uint32_t id = 0;
    std::uint16_t flags = 0;
    std::uint16_t hits = 0;
    float x1 = 0, y1 = 0, x2 = 0, y2 = 0;   // frame px, filtered, at the frame time
    float score = 0;
    float ageMs = 0;                         // since the last measurement
    float gx = 0, gy = 0, gvx = 0, gvy = 0;  // ground (ego frame: x forward, y right), target world velocity
    float range = 0, rangeRate = 0, bearingDeg = 0, sigmaRange = 0;
    float ttc = -1;                          // s, < 0 when not closing
};

enum EgoSource : std::uint8_t { kEgoCmd = 1u << 0, kEgoZupt = 1u << 1, kEgoGps = 1u << 2, kEgoImu = 1u << 3 };

struct EgoState {
    std::int64_t tNs = 0;
    float v = 0.f, sigmaV = 1.f;     // m/s (+ forward)
    float accelBias = 0.f;           // m/s^2
    float yawRateDps = 0.f;          // + = turning right
    std::uint8_t sources = 0;        // EgoSource bits used in the last step
    bool imuOk = false, stationary = false;
};

enum class PolicyMode : std::uint8_t { Manual = 0, SafetyStop = 1, PersonFollow = 2 };
enum class FollowState : std::uint8_t { Idle = 0, Following = 1, Waiting = 2 };   // inside PERSON_FOLLOW
enum class AebState : std::uint8_t { Off = 0, Armed = 1, Braking = 2, Hold = 3 };

const char* toString(PolicyMode m);
const char* toString(FollowState f);
const char* toString(AebState a);

struct WorldState {
    static constexpr int kMaxTracks = 32;
    std::int64_t tNs = 0;
    std::uint64_t cycle = 0, frameId = 0;
    std::uint32_t modelEpoch = 0;
    std::uint16_t frameW = 0, frameH = 0;
    std::uint8_t count = 0;
    std::array<TrackOut, kMaxTracks> tracks{};
    std::uint32_t lockedId = 0;
    EgoState ego;
    PolicyMode policy = PolicyMode::Manual;
    PolicyMode requested = PolicyMode::Manual;
    FollowState follow = FollowState::Idle;
    AebState aeb = AebState::Off;
    bool deadman = false, calibValid = false, perceptionFresh = false, autonomy = false;
    float perceptionAgeMs = -1.f;
    float cmdPct = 0.f, cmdSteerDeg = 0.f;   // what rc-pfc commanded (PF) or 0
    float dStop = 0.f;                       // current AEB stopping distance (m)
    float corridorHalfWidth = 0.25f, corridorLength = 4.f;
    float horizonRow = -1.f;                 // frame px, < 0 unknown
    char reason[64] = {};                    // last policy decision or refusal
    char aebReason[32] = {};

    void setReason(const char* s) { std::snprintf(reason, sizeof(reason), "%s", s ? s : ""); }
    void setAebReason(const char* s) { std::snprintf(aebReason, sizeof(aebReason), "%s", s ? s : ""); }
    const TrackOut* find(std::uint32_t id) const {
        for (int i = 0; i < count; ++i)
            if (tracks[static_cast<std::size_t>(i)].id == id) return &tracks[static_cast<std::size_t>(i)];
        return nullptr;
    }
};

}  // namespace rc::fusion
