#include "PfcLoop.h"

#include "core/Log.h"
#include "devices/Vehicle.h"
#include "rt/CpuAffinity.h"
#include "rt/StageClock.h"
#include "telemetry/Profiler.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <utility>

namespace rc {

using fusion::PolicyMode;
using fusion::TrackOut;
using telemetry::Stage;

namespace {

constexpr const char* kTag = "PFC";
constexpr std::int64_t kNoteNs = 1'500'000'000;

float fl(double v) { return static_cast<float>(v); }

std::string fixed(double v, int digits = 2) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.*f", digits, v);
    return buf;
}

}  // namespace

PfcLoop::PfcLoop(PfcConfig cfg, VehicleController& vehicle, ai::GroundProjector projector, PfcSources sources)
    : cfg_(std::move(cfg)),
      vehicle_(vehicle),
      projector_(std::move(projector)),
      src_(std::move(sources)),
      tracker_(cfg_.tracker),
      cmc_(cfg_.fxAt448),
      ego_(cfg_.ego),
      policy_(cfg_.policy),
      aeb_(cfg_.aeb),
      gap_(cfg_.gap),
      pursuit_(cfg_.pursuit),
      shaper_(cfg_.shaper) {
    if (cfg_.startPolicy == PolicyMode::PersonFollow) cfg_.startPolicy = PolicyMode::Manual;   // never at boot
    reqPolicy_.store(static_cast<int>(cfg_.startPolicy));
    world_.store(work_);
}

PfcLoop::~PfcLoop() { stop(); }

void PfcLoop::start() {
    if (thread_.joinable() || !cfg_.enabled) return;
    stop_.store(false);
    thread_ = std::thread([this] { run(); });
}

void PfcLoop::stop() {
    stop_.store(true);
    if (thread_.joinable()) thread_.join();
    release("PFC stopped");
}

void PfcLoop::run() {
    const rt::RuntimeConfig rc = rt::runtimeConfig();
    logInfo(kTag, rt::enterThread("rc-pfc", rc.ioCore, rt::Sched::Fifo, rc.rt.pfc) + " @" +
                      std::to_string(cfg_.rateHz) + " Hz");
    const auto period = std::chrono::nanoseconds(1'000'000'000LL / std::clamp(cfg_.rateHz, 1, 500));
    auto next = Clock::now();
    while (!stop_.load(std::memory_order_relaxed)) {
        step(rt::nowNs());
        next += period;
        const auto now = Clock::now();
        if (now - next > 4 * period) next = now;   // after a stall: no burst of catch-up cycles
        std::this_thread::sleep_until(next);
    }
}

void PfcLoop::note(std::int64_t now, const std::string& text) {
    note_ = text;
    noteUntilNs_ = now + kNoteNs;
    logInfo(kTag, text);
}

double PfcLoop::yawCw(std::int64_t t0Ns, std::int64_t t1Ns) const {
    float d = 0.f;
    if (!imuOk_ || t1Ns <= t0Ns || !fusion::integrateYaw(imuHist_, t0Ns, t1Ns, d) || !std::isfinite(d)) return 0.0;
    return d;
}

void PfcLoop::advanceGround(perception::Track& t, std::int64_t tNs) {
    if (!t.ground.initialized()) {
        t.tGroundNs = tNs;
        return;
    }
    if (tNs <= t.tGroundNs) return;
    const double dt = rt::msBetween(t.tGroundNs, tNs) * 1e-3;
    const fusion::EgoState& e = ego_.state();
    t.ground.predict(dt, e.v * dt, yawCw(t.tGroundNs, tNs), e.sigmaV * dt, cfg_.ekf);
    t.tGroundNs = tNs;
}

void PfcLoop::onBatch(const ai::DetBatch& b) {
    if (b.frameW == 0 || b.frameH == 0) return;
    if (haveLatest_ && b.tCaptureNs <= lastBatchNs_) return;   // duplicate or out of order
    if (frameW_ != 0 && (b.frameW != frameW_ || b.frameH != frameH_)) {
        tracker_.reset();   // boxes are in frame pixels: a new capture size invalidates every track
        lockedId_ = 0;
        note(lastStepNs_, "frame size changed: tracks reset");
    }
    if (haveLatest_ && b.modelEpoch != latest_.modelEpoch)
        note(lastStepNs_, "model swapped (epoch " + std::to_string(b.modelEpoch) + "): tracks kept");
    frameW_ = b.frameW;
    frameH_ = b.frameH;

    float du = 0.f;
    if (imuOk_ && lastBatchNs_ > 0) cmc_.shiftBetween(imuHist_, lastBatchNs_, b.tCaptureNs, b.frameW, du);
    tracker_.update(b, du);
    lastBatchNs_ = b.tCaptureNs;
    latest_ = b;
    haveLatest_ = true;

    // ground filters, at the capture time of this batch
    const cv::Size frame(b.frameW, b.frameH);
    const double footErr = b.footErr > 0.f ? b.footErr : cfg_.tracker.noise.footErr;
    for (int i = 0; i < tracker_.size(); ++i) {
        perception::Track& t = tracker_.at(i);
        if (!calibValid_) {
            t.ground.reset();
            t.tGroundNs = b.tCaptureNs;
            continue;
        }
        advanceGround(t, b.tCaptureNs);
        if (!t.updated || !t.footValid) continue;
        // median relative foot error -> pixel sigma of this box (Gaussian: sigma = 1.4826 x median)
        const float s = std::max(fl(cfg_.tracker.noise.minPx), fl(cfg_.footSigmaK * footErr * t.boxH));
        t.ground.update(t.footU, t.footV, s, s, projector_, frame, cfg_.ekf);
        t.tGroundNs = b.tCaptureNs;
    }
}

void PfcLoop::buildWorld(std::int64_t now, const fusion::EgoState& ego, fusion::WorldState& w) {
    w.tNs = now;
    w.cycle = cycle_;
    w.frameId = haveLatest_ ? latest_.frameId : 0;
    w.modelEpoch = haveLatest_ ? latest_.modelEpoch : 0;
    w.frameW = frameW_;
    w.frameH = frameH_;
    w.ego = ego;
    w.corridorHalfWidth = cfg_.aeb.corridorHalfWidth;
    w.corridorLength = cfg_.aeb.corridorLength;
    const cv::Size frame(frameW_, frameH_);
    const bool ground = calibValid_ && frameW_ > 0;
    w.horizonRow = ground ? projector_.horizonRow(frame) : -1.f;
    if (!std::isfinite(w.horizonRow)) w.horizonRow = -1.f;

    int n = 0;
    for (int i = 0; i < tracker_.size() && n < fusion::WorldState::kMaxTracks; ++i) {
        const perception::Track& t = tracker_[i];
        TrackOut& o = w.tracks[static_cast<std::size_t>(n++)];
        o = TrackOut{};
        o.id = t.id;
        o.hits = t.hits;
        t.kf.box(o.x1, o.y1, o.x2, o.y2);   // at the last batch time (the frame the boxes belong to)
        o.score = t.score;
        o.ageMs = fl(rt::msBetween(t.tUpdateNs, now));
        std::uint16_t f = 0;
        if (t.confirmed()) f |= fusion::kTrkConfirmed;
        if (t.fresh(now, cfg_.tracker.freshMs)) f |= fusion::kTrkFresh;
        if (t.truncated) f |= fusion::kTrkTruncated;
        if (t.detFlags & ai::kDetFromRoi) f |= fusion::kTrkFromRoi;
        if (!calibValid_) {
            f |= fusion::kTrkCalibInvalid;
        } else if (t.footValid && frameW_ > 0) {
            float gx = 0.f, gy = 0.f;
            if (!projector_.toMetersFast(t.footU, t.footV, frame, gx, gy)) f |= fusion::kTrkAboveHorizon;
        }
        if (ground && t.ground.initialized()) {
            perception::GroundEkf g = t.ground;   // predicted copy: the filter itself advances with batches only
            const double gdt = rt::msBetween(t.tGroundNs, now) * 1e-3;
            if (gdt > 0.0) g.predict(gdt, ego.v * gdt, yawCw(t.tGroundNs, now), ego.sigmaV * gdt, cfg_.ekf);
            f |= fusion::kTrkGround;
            o.gx = fl(g.x());
            o.gy = fl(g.y());
            o.gvx = fl(g.vx());
            o.gvy = fl(g.vy());
            o.range = fl(g.range());
            o.rangeRate = fl(g.rangeRate(ego.v));
            o.bearingDeg = fl(g.bearingDeg());
            o.sigmaRange = fl(g.sigmaRange());
            o.ttc = fl(g.ttc(ego.v));
        }
        o.flags = f;
        if (aeb_.inCorridor(o)) o.flags |= fusion::kTrkInCorridor;   // display; the AEB evaluates on its own
    }
    w.count = static_cast<std::uint8_t>(n);
}

void PfcLoop::handleLock(std::int64_t now, fusion::WorldState& w) {
    const std::uint32_t req = lockReq_.exchange(kNoReq);
    const bool following = policy_.mode() == PolicyMode::PersonFollow;
    if (req == kUnlock) {
        if (lockedId_ != 0) note(now, "target #" + std::to_string(lockedId_) + " unlocked");
        lockedId_ = 0;
    } else if (req != kNoReq && following && lockedId_ != 0) {
        note(now, "lock refused: stop following before changing the target");
    } else if (req == kLockNearest) {
        const TrackOut* best = nullptr;
        for (int i = 0; i < w.count; ++i) {
            const TrackOut& t = w.tracks[static_cast<std::size_t>(i)];
            const bool ok = (t.flags & fusion::kTrkConfirmed) && (t.flags & fusion::kTrkFresh) &&
                            (t.flags & fusion::kTrkGround) && t.gx > 0.f && std::abs(t.gy) <= cfg_.lockHalfWidth &&
                            t.range <= cfg_.lockMaxRange;
            if (ok && (!best || t.range < best->range)) best = &t;
        }
        if (best) {
            lockedId_ = best->id;
            note(now, "locked #" + std::to_string(best->id) + " at " + fixed(best->range, 1) + " m");
        } else {
            note(now, calibValid_ ? "lock: no confirmed person ahead (|y| <= " + fixed(cfg_.lockHalfWidth, 1) +
                                        " m, <= " + fixed(cfg_.lockMaxRange, 0) + " m)"
                                  : std::string("lock: ground calibration invalid (centre the camera mount)"));
        }
    } else if (req != kNoReq) {
        const TrackOut* t = w.find(req);
        if (t && (t->flags & fusion::kTrkConfirmed)) {
            lockedId_ = req;
            note(now, "locked #" + std::to_string(req));
        } else {
            note(now, "lock: #" + std::to_string(req) + " is not a confirmed track");
        }
    }
    if (lockedId_ != 0 && !tracker_.find(lockedId_)) {   // deleted after maxAge: never re-lock automatically
        note(now, "target #" + std::to_string(lockedId_) + " lost");
        lockedId_ = 0;
    }
    w.lockedId = lockedId_;
    for (int i = 0; i < w.count && lockedId_ != 0; ++i)
        if (w.tracks[static_cast<std::size_t>(i)].id == lockedId_) w.tracks[static_cast<std::size_t>(i)].flags |= fusion::kTrkLocked;
}

void PfcLoop::setForwardInhibit(const char* src, bool on, const char* why, bool& applied) {
    if (on == applied) return;
    vehicle_.setForwardInhibit(src, on, why ? why : "");
    applied = on;
}

void PfcLoop::applyVehicle(const control::PolicyDecision& dec, const control::AebDecision& ad,
                           const fusion::WorldState& w, double dt, float& cmdPct, float& cmdSteer) {
    cmdPct = 0.f;
    cmdSteer = 0.f;
    // Outside MANUAL a stalled rc-pfc stops the car (manual driving included: the AEB is part of the mode).
    const bool needBeat = dec.mode != PolicyMode::Manual;
    if (needBeat) vehicle_.heartbeat("pfc");
    if (needBeat != beatRequired_) {
        vehicle_.requireHeartbeat("pfc", needBeat, cfg_.heartbeatTimeoutMs);
        beatRequired_ = needBeat;
    }
    if (ad.inhibit != appliedAeb_) {
        const std::string why = std::string("AEB ") + ad.reason;
        setForwardInhibit("aeb", ad.inhibit, why.c_str(), appliedAeb_);
    }
    setForwardInhibit("perception", dec.perceptionInhibit, "perception stale", appliedPerc_);
    if (dec.forwardCapPct != appliedCap_) {
        vehicle_.setForwardCap("policy", dec.forwardCapPct);
        appliedCap_ = dec.forwardCapPct;
    }

    if (dec.autonomy && !ownsVehicle_) {
        vehicle_.setOwner(CmdOwner::Autonomy, "PERSON_FOLLOW");
        ownsVehicle_ = true;
        gap_.reset();
        pursuit_.reset(vehSteer_);
        lastDuty_ = 0.0;
    } else if (!dec.autonomy && ownsVehicle_) {
        vehicle_.setOwner(CmdOwner::Manual, dec.reason);   // stops the car
        ownsVehicle_ = false;
        lastDuty_ = 0.0;
    }
    if (!ownsVehicle_) return;

    const TrackOut* tg = w.find(lockedId_);
    const bool target = tg && (tg->flags & fusion::kTrkGround) && (tg->flags & fusion::kTrkFresh);
    double duty = 0.0, steer = 0.0;
    if (dec.driveAllowed && target && !ad.inhibit) {
        steer = pursuit_.step(tg->gx, tg->gy, dt, true);
        duty = gap_.step(tg->range, tg->rangeRate, dt, true, pursuit_.steerFraction());
    } else {
        steer = pursuit_.step(0.0, 0.0, dt, false);   // back toward the centre
        gap_.reset();
        // WAITING, or FOLLOWING with the target briefly not fresh (tracker 300 ms < policy 500 ms): ramp down.
        if ((dec.gentleStop || dec.driveAllowed) && !ad.inhibit)
            duty = std::max(0.0, lastDuty_ - cfg_.waitDecelPctPerS * dt);
    }
    bool sanitized = false;
    const control::Command c = shaper_.shape(control::Command{duty, steer}, &sanitized);
    if (sanitized) note(w.tNs, "non-finite follow command replaced by a stop");
    vehicle_.steerAt(c.steerDeg, CmdOwner::Autonomy);
    const bool ok = vehicle_.driveAt(c.pct, CmdOwner::Autonomy);   // every cycle: refreshes the lease
    lastDuty_ = ok ? c.pct : 0.0;
    if (!ok) gap_.reset();
    cmdPct = fl(lastDuty_);
    cmdSteer = fl(c.steerDeg);
}

void PfcLoop::step(std::int64_t now) {
    const double dt = lastStepNs_ > 0 && now > lastStepNs_ ? std::min(0.2, rt::msBetween(lastStepNs_, now) * 1e-3)
                                                           : 1.0 / std::clamp(cfg_.rateHz, 1, 500);
    lastStepNs_ = now;
    ++cycle_;

    // 1) ego motion
    imuOk_ = src_.imu && src_.imu(imuHist_);
    double gpsMps = 0.0;
    std::int64_t gpsStamp = 0;
    const bool gps = src_.gpsSpeed && src_.gpsSpeed(gpsMps, gpsStamp);
    const VehicleController::State vs = vehicle_.state();
    vehSteer_ = vs.steering;
    fusion::EgoInputs ei;
    ei.tNs = now;
    ei.dutyPct = vs.driveCommand;
    ei.imuOk = imuOk_;
    ei.imu = imuOk_ ? &imuHist_ : nullptr;
    ei.gpsFix = ei.gpsHasSpeed = gps;
    ei.gpsSpeedMps = gpsMps;
    ei.gpsStampNs = gpsStamp;
    const fusion::EgoState ego = ego_.step(ei);

    // 2) perception: every new batch in frame order
    const bool calib = projector_.ready() && (!src_.mountCentred || src_.mountCentred());
    if (!calib && calibValid_) note(now, "ground calibration invalid (camera mount moved): ground states reset");
    calibValid_ = calib;
    const std::int64_t t0 = rt::nowNs();
    int batches = 0;
    while (src_.popBatch && src_.popBatch(batch_)) {
        onBatch(batch_);
        ++batches;
    }
    if (!calibValid_)
        for (int i = 0; i < tracker_.size(); ++i) tracker_.at(i).ground.reset();
    const std::int64_t t1 = rt::nowNs();
    if (profiler_ && batches > 0) profiler_->record(Stage::Track, fl(rt::msBetween(t0, t1)));

    // 3) world, target, policy, AEB
    fusion::WorldState& w = work_;
    buildWorld(now, ego, w);
    handleLock(now, w);
    if (src_.focus) {
        const TrackOut* tg = lockedId_ != 0 ? w.find(lockedId_) : nullptr;
        if (tg || focusSet_) src_.focus(tg, tg ? now - static_cast<std::int64_t>(static_cast<double>(tg->ageMs) * 1e6) : 0);
        focusSet_ = tg != nullptr;
    }

    const int req = reqPolicy_.exchange(-1);
    if (req >= 0 && req <= static_cast<int>(PolicyMode::PersonFollow)) policy_.request(static_cast<PolicyMode>(req));
    control::PolicyInputs pi;
    pi.tNs = now;
    pi.deadman = now < deadmanUntil_.load();
    pi.intervention = intervention_.exchange(false);
    pi.stopped = std::abs(vs.driveCommand) < 0.5 && std::abs(ego.v) < cfg_.stoppedSpeed;
    pi.calibValid = calibValid_;
    pi.calibrated = cfg_.pursuit.wheelbase > 0.0 && cfg_.ego.mpsPerPct > 0.0;
    pi.aiOk = src_.aiOk && src_.aiOk();
    pi.cameraOk = src_.cameraOk && src_.cameraOk();
    pi.vehicleOk = !vs.blocked && !vs.outputError && vs.staleBeat.empty();
    pi.perceptionAgeMs = haveLatest_ ? rt::msBetween(latest_.tCaptureNs, now) : 1e9;
    pi.lockedId = lockedId_;
    if (const TrackOut* tg = w.find(lockedId_)) {
        pi.targetConfirmed = (tg->flags & fusion::kTrkConfirmed) != 0;
        pi.targetAgeMs = tg->ageMs;
    }
    const PolicyMode prevMode = policy_.mode();
    const control::PolicyDecision dec = policy_.step(pi);
    if (dec.changed)
        logInfo(kTag, std::string("policy ") + toString(prevMode) + " -> " + toString(dec.mode) + ": " + dec.reason);
    else if (dec.requested != dec.mode && dec.reason != lastReason_)
        logInfo(kTag, std::string(toString(dec.requested)) + " pending: " + dec.reason);
    lastReason_ = dec.reason;

    aeb_.setEnabled(dec.aeb);
    control::AebInputs aebIn;
    aebIn.tNs = now;
    aebIn.tracks = w.tracks.data();
    aebIn.count = w.count;
    aebIn.ego = ego;
    aebIn.calibValid = calibValid_;
    aebIn.forwardRequested = dec.autonomy ? pi.deadman : now < forwardUntil_.load();
    aebIn.movingForward = vs.target > 0.0 || vs.driveCommand > 0.5 || ego.v > 0.1f;
    aebIn.latest = haveLatest_ ? &latest_ : nullptr;
    aebIn.projector = &projector_;
    const control::AebDecision ad = aeb_.step(aebIn);
    if (ad.state != lastAeb_) {
        if (ad.state == fusion::AebState::Braking)
            logWarn(kTag, std::string("AEB brake: ") + ad.reason +
                              (ad.trackId ? " #" + std::to_string(ad.trackId) : std::string()) + ", d_stop " +
                              fixed(ad.dStop) + " m, v " + fixed(ego.v) + " m/s");
        else
            logInfo(kTag, std::string("AEB ") + toString(ad.state));
        lastAeb_ = ad.state;
    }

    // 4) vehicle
    float cmdPct = 0.f, cmdSteer = 0.f;
    applyVehicle(dec, ad, w, dt, cmdPct, cmdSteer);
    const std::int64_t t2 = rt::nowNs();
    if (profiler_) {
        profiler_->record(Stage::Ctrl, fl(rt::msBetween(t1, t2)));
        if (batches > 0) {
            if (latest_.tCommitNs > 0) profiler_->record(Stage::E2E, fl(rt::msBetween(latest_.tCommitNs, t2)));
            profiler_->record(Stage::E2ESensor, fl(rt::msBetween(latest_.tCaptureNs, t2)));
        }
    }

    w.policy = dec.mode;
    w.requested = dec.requested;
    w.follow = dec.follow;
    w.aeb = ad.state;
    w.deadman = pi.deadman;
    w.calibValid = calibValid_;
    w.autonomy = dec.autonomy;
    w.perceptionAgeMs = haveLatest_ ? fl(pi.perceptionAgeMs) : -1.f;
    w.perceptionFresh = haveLatest_ && pi.perceptionAgeMs <= cfg_.policy.perceptionStaleMs;
    w.cmdPct = cmdPct;
    w.cmdSteerDeg = cmdSteer;
    w.dStop = ad.dStop;
    w.setReason(now < noteUntilNs_ ? note_.c_str() : dec.reason);
    w.setAebReason(ad.reason);
    world_.store(w);
}

void PfcLoop::release(const std::string& why) {
    deadmanUntil_.store(0);   // a restart never inherits a live lease
    forwardUntil_.store(0);
    if (ownsVehicle_) {
        vehicle_.setOwner(CmdOwner::Manual, why);
        ownsVehicle_ = false;
    }
    if (beatRequired_) {
        vehicle_.requireHeartbeat("pfc", false);
        beatRequired_ = false;
    }
    setForwardInhibit("aeb", false, "", appliedAeb_);
    setForwardInhibit("perception", false, "", appliedPerc_);
    if (appliedCap_ >= 0.0) {
        vehicle_.setForwardCap("policy", -1.0);
        appliedCap_ = -1.0;
    }
    if (focusSet_ && src_.focus) src_.focus(nullptr, 0);
    focusSet_ = false;
    // A restart begins in MANUAL with no target (PERSON_FOLLOW must be requested again).
    policy_.reset();
    aeb_.setEnabled(false);
    lockedId_ = 0;
    lastDuty_ = 0.0;
    reqPolicy_.store(static_cast<int>(cfg_.startPolicy));
    work_.policy = work_.requested = PolicyMode::Manual;
    work_.follow = fusion::FollowState::Idle;
    work_.aeb = fusion::AebState::Off;
    work_.autonomy = false;
    work_.lockedId = 0;
    work_.cmdPct = 0.f;
    work_.setReason(why.c_str());
    world_.store(work_);
}

}  // namespace rc
