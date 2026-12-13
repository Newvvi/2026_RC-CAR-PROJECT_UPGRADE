#include "Tracker.h"

#include <algorithm>
#include <cmath>

namespace rc::perception {

const char* toString(TrackState s) {
    switch (s) {
        case TrackState::Tentative: return "TENT";
        case TrackState::Confirmed: return "CONF";
        case TrackState::Lost: return "LOST";
    }
    return "?";
}

float boxIou(float ax1, float ay1, float ax2, float ay2, float bx1, float by1, float bx2, float by2) {
    const float iw = std::min(ax2, bx2) - std::max(ax1, bx1);
    const float ih = std::min(ay2, by2) - std::max(ay1, by1);
    if (iw <= 0.f || ih <= 0.f) return 0.f;
    const float inter = iw * ih;
    const float uni = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter;
    return uni > 0.f ? inter / uni : 0.f;
}

Tracker::Tracker(TrackerConfig cfg) : cfg_(cfg) {}

void Tracker::reset() {
    n_ = 0;
    nextId_ = 1;
}

const Track* Tracker::find(std::uint32_t id) const {
    for (int i = 0; i < n_; ++i)
        if (tracks_[static_cast<std::size_t>(i)].id == id) return &tracks_[static_cast<std::size_t>(i)];
    return nullptr;
}

Track* Tracker::find(std::uint32_t id) {
    for (int i = 0; i < n_; ++i)
        if (tracks_[static_cast<std::size_t>(i)].id == id) return &tracks_[static_cast<std::size_t>(i)];
    return nullptr;
}

void Tracker::predictBox(const Track& t, std::int64_t tNs, float& x1, float& y1, float& x2, float& y2) const {
    KalmanBox k = t.kf;
    k.predict(static_cast<double>(tNs - t.tStateNs) * 1e-9, cfg_.noise);
    k.box(x1, y1, x2, y2);
}

void Tracker::applyMatch(Track& tr, const ai::Det& d, const ai::DetBatch& b) {
    tr.truncated = b.frameH > 0 && d.y2 >= static_cast<float>(b.frameH) - 2.f;
    tr.footValid = !tr.truncated && (d.flags & ai::kDetRoiEdgeB) == 0;
    tr.kf.update(KalmanBox::fromBox(d.x1, d.y1, d.x2, d.y2), cfg_.noise, tr.footValid);
    tr.tUpdateNs = b.tCaptureNs;
    tr.updated = true;
    if (tr.hits < 0xFFFF) ++tr.hits;
    tr.score = d.score;
    tr.detFlags = d.flags;
    tr.footU = 0.5f * (d.x1 + d.x2);
    tr.footV = d.y2;
    tr.boxH = d.y2 - d.y1;
    if (tr.state == TrackState::Lost) tr.state = TrackState::Confirmed;
    else if (tr.state == TrackState::Tentative && tr.hits >= cfg_.nInit) tr.state = TrackState::Confirmed;
}

void Tracker::update(const ai::DetBatch& b, float shiftU) {
    const std::int64_t t = b.tCaptureNs;
    if (b.footErr > 0.f) cfg_.noise.footErr = b.footErr;   // the model's prior travels with its batches
    if (!std::isfinite(shiftU)) shiftU = 0.f;

    // 0) predict to the capture time + camera motion
    for (int i = 0; i < n_; ++i) {
        Track& tr = tracks_[static_cast<std::size_t>(i)];
        const double dt = static_cast<double>(t - tr.tStateNs) * 1e-9;
        if (dt > 0.0) {
            tr.kf.predict(dt, cfg_.noise);
            tr.tStateNs = t;
        }
        tr.kf.shiftU(shiftU);
        tr.updated = false;
        matched_[static_cast<std::size_t>(i)] = false;
        dead_[static_cast<std::size_t>(i)] = false;
    }

    // 1) split detections by confidence (malformed boxes are ignored)
    int nHigh = 0, nLow = 0;
    const int count = std::min<int>(b.count, ai::DetBatch::kMaxDets);
    for (int j = 0; j < count; ++j) {
        const ai::Det& d = b.dets[static_cast<std::size_t>(j)];
        detUsed_[static_cast<std::size_t>(j)] = false;
        if (!std::isfinite(d.score + d.x1 + d.y1 + d.x2 + d.y2) || d.x2 - d.x1 <= 1.f || d.y2 - d.y1 <= 1.f) continue;
        if (d.score >= b.opThr) high_[static_cast<std::size_t>(nHigh++)] = j;
        else if (d.score >= b.thrLow) low_[static_cast<std::size_t>(nLow++)] = j;
    }

    // 2) stage 1: every track vs high-confidence detections
    if (n_ > 0 && nHigh > 0) {
        auto cost = [&](int r, int c) -> double {
            const Track& tr = tracks_[static_cast<std::size_t>(r)];
            const ai::Det& d = b.dets[static_cast<std::size_t>(high_[static_cast<std::size_t>(c)])];
            float x1, y1, x2, y2;
            tr.kf.box(x1, y1, x2, y2);
            const float iou = boxIou(x1, y1, x2, y2, d.x1, d.y1, d.x2, d.y2);
            if (iou >= cfg_.matchIou) return 1.0 - iou;
            const bool small = (d.y2 - d.y1) < cfg_.smallBoxPx || (y2 - y1) < cfg_.smallBoxPx;
            if (small && tr.kf.footMahalanobis(KalmanBox::fromBox(d.x1, d.y1, d.x2, d.y2), cfg_.noise) <= cfg_.chi2Gate)
                return cfg_.smallCost;
            return Hungarian::kForbidden;
        };
        const double gate = std::max(cfg_.smallCost, 1.0 - cfg_.matchIou) + 0.05;
        hung_.solve(n_, nHigh, cost, gate, assign_);
        for (int r = 0; r < n_; ++r) {
            const int c = assign_[static_cast<std::size_t>(r)];
            if (c < 0) continue;
            const int j = high_[static_cast<std::size_t>(c)];
            applyMatch(tracks_[static_cast<std::size_t>(r)], b.dets[static_cast<std::size_t>(j)], b);
            matched_[static_cast<std::size_t>(r)] = true;
            detUsed_[static_cast<std::size_t>(j)] = true;
        }
    }

    // 3) stage 2: remaining active (not LOST) tracks vs low-confidence detections
    int nRows = 0;
    for (int i = 0; i < n_; ++i)
        if (!matched_[static_cast<std::size_t>(i)] && tracks_[static_cast<std::size_t>(i)].state != TrackState::Lost)
            rows_[static_cast<std::size_t>(nRows++)] = i;
    if (nRows > 0 && nLow > 0) {
        auto cost = [&](int r, int c) -> double {
            const Track& tr = tracks_[static_cast<std::size_t>(rows_[static_cast<std::size_t>(r)])];
            const ai::Det& d = b.dets[static_cast<std::size_t>(low_[static_cast<std::size_t>(c)])];
            float x1, y1, x2, y2;
            tr.kf.box(x1, y1, x2, y2);
            const float iou = boxIou(x1, y1, x2, y2, d.x1, d.y1, d.x2, d.y2);
            return iou >= cfg_.lowIou ? 1.0 - iou : Hungarian::kForbidden;
        };
        hung_.solve(nRows, nLow, cost, 1.0 - cfg_.lowIou + 1e-6, assign_);
        for (int r = 0; r < nRows; ++r) {
            const int c = assign_[static_cast<std::size_t>(r)];
            if (c < 0) continue;
            const int i = rows_[static_cast<std::size_t>(r)];
            const int j = low_[static_cast<std::size_t>(c)];
            applyMatch(tracks_[static_cast<std::size_t>(i)], b.dets[static_cast<std::size_t>(j)], b);
            matched_[static_cast<std::size_t>(i)] = true;
            detUsed_[static_cast<std::size_t>(j)] = true;
        }
    }

    // 4) misses and expiry
    const std::int64_t maxAgeNs = static_cast<std::int64_t>(cfg_.maxAgeMs) * 1'000'000;
    for (int i = 0; i < n_; ++i) {
        Track& tr = tracks_[static_cast<std::size_t>(i)];
        if (!matched_[static_cast<std::size_t>(i)]) {
            if (tr.state == TrackState::Tentative) dead_[static_cast<std::size_t>(i)] = true;   // one-off: never confirmed
            else tr.state = TrackState::Lost;
        }
        if (t - tr.tUpdateNs > maxAgeNs) dead_[static_cast<std::size_t>(i)] = true;
    }
    compact();

    // 5) births from unmatched confident detections
    for (int c = 0; c < nHigh && n_ < kMaxTracks; ++c) {
        const int j = high_[static_cast<std::size_t>(c)];
        if (detUsed_[static_cast<std::size_t>(j)]) continue;
        const ai::Det& d = b.dets[static_cast<std::size_t>(j)];
        if (d.score < b.opThr + cfg_.newTrackMargin) continue;
        bool duplicate = false;   // same person twice in one batch (no NMS upstream, split boxes): one track only
        for (int i = 0; i < n_ && !duplicate; ++i) {
            const Track& o = tracks_[static_cast<std::size_t>(i)];
            if (!o.updated) continue;
            float x1, y1, x2, y2;
            o.kf.box(x1, y1, x2, y2);
            duplicate = boxIou(x1, y1, x2, y2, d.x1, d.y1, d.x2, d.y2) >= cfg_.duplicateIou;
        }
        if (duplicate) continue;
        Track& tr = tracks_[static_cast<std::size_t>(n_++)];
        tr = Track{};
        tr.id = nextId_++;
        tr.kf.init(KalmanBox::fromBox(d.x1, d.y1, d.x2, d.y2), cfg_.noise);
        tr.tStateNs = tr.tUpdateNs = tr.tBornNs = t;
        tr.hits = 1;
        tr.score = d.score;
        tr.detFlags = d.flags;
        tr.truncated = b.frameH > 0 && d.y2 >= static_cast<float>(b.frameH) - 2.f;
        tr.footValid = !tr.truncated && (d.flags & ai::kDetRoiEdgeB) == 0;
        tr.footU = 0.5f * (d.x1 + d.x2);
        tr.footV = d.y2;
        tr.boxH = d.y2 - d.y1;
        tr.updated = true;
        tr.state = cfg_.nInit <= 1 ? TrackState::Confirmed : TrackState::Tentative;
        detUsed_[static_cast<std::size_t>(j)] = true;
    }
}

void Tracker::compact() {
    int w = 0;
    for (int i = 0; i < n_; ++i) {
        if (dead_[static_cast<std::size_t>(i)]) continue;
        if (w != i) tracks_[static_cast<std::size_t>(w)] = tracks_[static_cast<std::size_t>(i)];
        ++w;
    }
    n_ = w;
}

}  // namespace rc::perception
