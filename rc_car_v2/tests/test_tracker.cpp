// ByteTrack-lite tracker (ARCHITECTURE_V3 §10). Synthetic 15 Hz detections with sigma = 2 px corner noise:
//  (a) 30 Hz interpolation: RMSE of box centre and foot point <= 1.5 px (5 % of the batches dropped)
//  (b) ID kept through 10 missed frames (camera rate and AI rate); deleted after the 0.7 s TTL
//  (c) two people crossing (the farther one hidden while they overlap): no ID switch
//  (d) low-confidence detections keep a track alive (stage 2) but never start one
//  (e) a one-frame false positive is never confirmed
//  (f) foot jitter: the range used by control (tracker + ground EKF, blueprint goal table) is >= 50 % steadier than
//      the raw per-frame range; the box filter alone must remove >= 25 %
//  (g) 90 deg/s camera yaw with the CameraMotion shift: one ID for the whole pass
//  edge: 0, 1, 128 detections, duplicate and malformed boxes, determinism
#include "TestUtil.h"
#include "V3TestUtil.h"
#include "perception/CameraMotion.h"
#include "perception/GroundEkf.h"
#include "perception/Tracker.h"

#include <cmath>
#include <numbers>
#include <random>
#include <set>
#include <vector>

namespace {

using rc::ai::DetBatch;
using rc::perception::Track;
using rc::perception::Tracker;
using rc::perception::TrackState;

constexpr std::int64_t kAiNs = 66'666'667;   // 15 Hz
constexpr std::int64_t kT0 = 1'000'000'000;

struct Box {
    float x1, y1, x2, y2;
    float cx() const { return 0.5f * (x1 + x2); }
};
Box boxAt(double cx, double foot, double h) {
    const double w = 0.4 * h;
    return {static_cast<float>(cx - w / 2), static_cast<float>(foot - h), static_cast<float>(cx + w / 2),
            static_cast<float>(foot)};
}

struct Batch {
    DetBatch b;
    Batch(std::uint64_t id, std::int64_t t) {
        b.frameId = id;
        b.tCaptureNs = b.tCommitNs = t;
        b.frameW = 448;
        b.frameH = 336;
        b.opThr = 0.25f;
        b.thrLow = 0.10f;
        b.footErr = 0.03f;
        b.count = 0;
    }
    void add(const Box& x, float score, std::uint8_t flags = 0) {
        if (b.count >= DetBatch::kMaxDets) return;
        b.dets[b.count++] = {x.x1, x.y1, x.x2, x.y2, score, flags};
    }
};

Box noisy(const Box& x, std::mt19937& rng, double sigma) {
    std::normal_distribution<double> n(0.0, sigma);
    return {static_cast<float>(x.x1 + n(rng)), static_cast<float>(x.y1 + n(rng)), static_cast<float>(x.x2 + n(rng)),
            static_cast<float>(x.y2 + n(rng))};
}

// Confirmed track whose box centre is closest to `truth` (within 0.5 box widths), or nullptr.
const Track* nearest(const Tracker& t, const Box& truth) {
    const Track* best = nullptr;
    double bestD = 0.5 * (truth.x2 - truth.x1);
    for (int i = 0; i < t.size(); ++i) {
        if (!t[i].confirmed()) continue;
        float x1, y1, x2, y2;
        t[i].kf.box(x1, y1, x2, y2);
        const double d = std::hypot(0.5 * (x1 + x2) - truth.cx(), y2 - truth.y2);
        if (d < bestD) {
            bestD = d;
            best = &t[i];
        }
    }
    return best;
}

int confirmedCount(const Tracker& t) {
    int n = 0;
    for (int i = 0; i < t.size(); ++i) n += t[i].confirmed() ? 1 : 0;
    return n;
}

}  // namespace

int main() {
    // ---------------------------------------------------------------- (a) interpolation RMSE + ID stability
    {
        std::mt19937 rng(7);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        Tracker tr;
        auto truth = [](double t) { return boxAt(100.0 + 22.0 * t, 250.0, 100.0); };   // 22 px/s for 10 s
        double se = 0.0;
        int n = 0;
        std::set<std::uint32_t> ids;
        for (int k = 0; k < 150; ++k) {
            const std::int64_t t = kT0 + k * kAiNs;
            const double ts = k / 15.0;
            if (k > 15 && tr.size() > 0) {   // 30 Hz instant between two batches: predicted box
                const Track* p = nearest(tr, truth(ts - 1.0 / 30.0));
                CHECK(p != nullptr);
                if (p) {
                    float x1, y1, x2, y2;
                    tr.predictBox(*p, t - kAiNs / 2, x1, y1, x2, y2);
                    const Box g = truth(ts - 1.0 / 30.0);
                    se += std::pow(0.5 * (x1 + x2) - g.cx(), 2) + std::pow(y2 - g.y2, 2);
                    n += 2;
                }
            }
            Batch b(static_cast<std::uint64_t>(k + 1), t);
            if (k < 3 || u01(rng) >= 0.05) b.add(noisy(truth(ts), rng, 2.0), 0.8f);
            tr.update(b.b, 0.f);
            if (k > 15) {
                const Track* p = nearest(tr, truth(ts));
                CHECK(p != nullptr);
                if (p) {
                    ids.insert(p->id);
                    float x1, y1, x2, y2;
                    p->kf.box(x1, y1, x2, y2);
                    const Box g = truth(ts);
                    se += std::pow(0.5 * (x1 + x2) - g.cx(), 2) + std::pow(y2 - g.y2, 2);
                    n += 2;
                }
            }
        }
        const double rmse = std::sqrt(se / std::max(1, n));
        std::printf("  (a) 30 Hz RMSE %.2f px over %d values, ids %zu\n", rmse, n, ids.size());
        CHECK(rmse <= 1.5);
        CHECK(ids.size() == 1);
    }

    // ---------------------------------------------------------------- (b) occlusion: camera and AI frames, TTL
    for (const int missed : {5, 10, 12}) {   // 10 camera frames = 5 batches, 10 AI frames, beyond the TTL
        std::mt19937 rng(11);
        Tracker tr;
        auto truth = [](double t) { return boxAt(150.0 + 30.0 * t, 260.0, 90.0); };
        std::uint32_t before = 0, after = 0;
        for (int k = 0; k < 60; ++k) {
            const std::int64_t t = kT0 + k * kAiNs;
            Batch b(static_cast<std::uint64_t>(k + 1), t);
            const bool hidden = k >= 20 && k < 20 + missed;
            if (!hidden) b.add(noisy(truth(k / 15.0), rng, 2.0), 0.8f);
            tr.update(b.b, 0.f);
            if (k == 19) before = nearest(tr, truth(k / 15.0)) ? nearest(tr, truth(k / 15.0))->id : 0;
            if (k == 20 + missed + 3) after = nearest(tr, truth(k / 15.0)) ? nearest(tr, truth(k / 15.0))->id : 0;
            if (missed > 10 && k == 20 + 11) CHECK(tr.find(before) == nullptr);   // 733 ms without update: deleted
            if (missed <= 10 && k == 20 + missed - 1) {
                const Track* lost = tr.find(before);
                CHECK(lost && lost->state == TrackState::Lost);
            }
        }
        CHECK(before != 0 && after != 0);
        if (missed <= 10) CHECK(after == before);
        else CHECK(after != before);
        std::printf("  (b) %2d missed batches: id %u -> %u\n", missed, before, after);
    }

    // ---------------------------------------------------------------- (c) crossing, farther person hidden
    {
        std::mt19937 rng(3);
        Tracker tr;
        auto a = [](double t) { return boxAt(120.0 + 50.0 * t, 280.0, 110.0); };   // nearer (bigger), going right
        auto c = [](double t) { return boxAt(330.0 - 50.0 * t, 262.0, 95.0); };    // farther, going left
        std::uint32_t idA = 0, idC = 0;
        int switches = 0, hiddenFrames = 0;
        for (int k = 0; k < 75; ++k) {
            const double ts = k / 15.0;
            Batch b(static_cast<std::uint64_t>(k + 1), kT0 + k * kAiNs);
            const Box ba = a(ts), bc = c(ts);
            b.add(noisy(ba, rng, 2.0), 0.85f);
            const float ov = rc::perception::boxIou(ba.x1, ba.y1, ba.x2, ba.y2, bc.x1, bc.y1, bc.x2, bc.y2);
            if (ov < 0.3f) b.add(noisy(bc, rng, 2.0), 0.8f);   // occluded by the nearer person
            else ++hiddenFrames;
            tr.update(b.b, 0.f);
            if (k < 4) continue;
            const Track* ta = nearest(tr, ba);
            const Track* tc = ov < 0.3f ? nearest(tr, bc) : nullptr;
            if (ta) {
                if (idA == 0) idA = ta->id;
                else if (ta->id != idA) ++switches;
            }
            if (tc) {
                if (idC == 0) idC = tc->id;
                else if (tc->id != idC) ++switches;
            }
        }
        std::printf("  (c) crossing: ids %u/%u, hidden %d batches, switches %d\n", idA, idC, hiddenFrames, switches);
        CHECK(hiddenFrames > 0);
        CHECK(idA != 0 && idC != 0 && idA != idC);
        CHECK(switches == 0);
    }

    // ---------------------------------------------------------------- (d) low-confidence stage, (e) one-off FP
    {
        std::mt19937 rng(5);
        Tracker tr;
        const Box person = boxAt(200.0, 250.0, 100.0);
        std::uint32_t id = 0;
        for (int k = 0; k < 40; ++k) {
            Batch b(static_cast<std::uint64_t>(k + 1), kT0 + k * kAiNs);
            const bool weak = k >= 10 && k < 20;
            b.add(noisy(person, rng, 2.0), weak ? 0.15f : 0.8f);
            if (k == 12) b.add(boxAt(380.0, 300.0, 80.0), 0.15f);   // low only: must not start a track
            if (k == 25) b.add(boxAt(60.0, 200.0, 70.0), 0.9f);    // one-off false positive
            tr.update(b.b, 0.f);
            const Track* p = nearest(tr, person);
            if (k == 5) id = p ? p->id : 0;
            if (weak) {
                CHECK(p && p->id == id && p->updated && p->state == TrackState::Confirmed);
                CHECK(tr.size() == 1);
            }
            if (k == 25) CHECK(tr.size() == 2 && confirmedCount(tr) == 1);   // FP is tentative
            if (k == 26) CHECK(tr.size() == 1);                              // and gone after one miss
        }
        CHECK(id != 0);
        CHECK(confirmedCount(tr) == 1);
        CHECK(tr.idsIssued() == 2);   // the person and the one-off FP; the weak boxes never started one
    }

    // ---------------------------------------------------------------- (f) foot jitter: box filter and range
    {
        const test::PinholeCam cam;
        const rc::ai::GroundProjector proj = cam.projector();
        rc::perception::GroundEkfConfig ekfCfg;
        double u = 0, v = 0;
        cam.project(2.0, 0.2, u, v);   // stationary person 2 m ahead
        const Box person = boxAt(u, v, 120.0);
        std::mt19937 rng(13);
        Tracker tr;
        std::vector<double> rawFoot, boxFoot, rawRange, ekfRange;
        std::int64_t tPrev = 0;
        for (int k = 0; k < 200; ++k) {
            const std::int64_t t = kT0 + k * kAiNs;
            Batch b(static_cast<std::uint64_t>(k + 1), t);
            const Box z = noisy(person, rng, 2.0);
            b.add(z, 0.8f);
            tr.update(b.b, 0.f);
            Track& tk = tr.at(0);
            if (tPrev) tk.ground.predict(static_cast<double>(t - tPrev) * 1e-9, 0.0, 0.0, 0.0, ekfCfg);
            tPrev = t;
            const float s = static_cast<float>(1.4826 * 0.03 * tk.boxH);   // PfcLoop: footSigmaK * footErr * h
            tk.ground.update(tk.footU, tk.footV, s, s, proj, {448, 336}, ekfCfg);
            if (k < 40) continue;   // converge first
            float x1, y1, x2, y2;
            tk.kf.box(x1, y1, x2, y2);
            rawFoot.push_back(z.y2);
            boxFoot.push_back(y2);
            const cv::Point2f m = proj.toMeters({0.5f * (z.x1 + z.x2), z.y2}, {448, 336});
            rawRange.push_back(std::hypot(m.x, m.y));
            ekfRange.push_back(tk.ground.range());
        }
        auto sd = [](const std::vector<double>& x) {
            double m = 0, s = 0;
            for (double e : x) m += e;
            m /= static_cast<double>(x.size());
            for (double e : x) s += (e - m) * (e - m);
            return std::sqrt(s / static_cast<double>(x.size()));
        };
        const double boxRed = 1.0 - sd(boxFoot) / sd(rawFoot), rangeRed = 1.0 - sd(ekfRange) / sd(rawRange);
        double mean = 0;
        for (double e : ekfRange) mean += e;
        mean /= static_cast<double>(ekfRange.size());
        std::printf("  (f) foot sd raw %.2f px -> box %.2f px (-%.0f%%); range sd raw %.3f m -> EKF %.3f m (-%.0f%%), mean %.3f m (truth %.3f)\n",
                    sd(rawFoot), sd(boxFoot), 100 * boxRed, sd(rawRange), sd(ekfRange), 100 * rangeRed, mean,
                    std::hypot(2.0, 0.2));
        CHECK(boxRed >= 0.25);
        CHECK(rangeRed >= 0.50);
        CHECK(std::abs(mean - std::hypot(2.0, 0.2)) <= 0.05 * std::hypot(2.0, 0.2));
    }

    // ---------------------------------------------------------------- (g) 90 deg/s yaw with camera-motion shift
    for (const bool cmc : {true, false}) {
        std::mt19937 rng(17);
        Tracker tr;
        const rc::perception::CameraMotion motion(227.5f);
        const float dPsi = static_cast<float>(std::numbers::pi / 2.0 / 15.0);   // per batch, turning right
        const float du = motion.shiftU(dPsi, 448);
        double cx = 420.0;
        std::set<std::uint32_t> ids;
        for (int k = 0; k < 16; ++k) {
            Batch b(static_cast<std::uint64_t>(k + 1), kT0 + k * kAiNs);
            b.add(noisy(boxAt(cx, 220.0, 80.0), rng, 2.0), 0.8f);
            tr.update(b.b, cmc && k > 0 ? du : 0.f);
            if (k >= 2) {
                const Track* p = nearest(tr, boxAt(cx, 220.0, 80.0));
                ids.insert(p ? p->id : 0);
            }
            cx += du;
        }
        std::printf("  (g) yaw 90 deg/s, shift %.1f px/batch, CMC %s: %zu id(s), %u issued\n", du, cmc ? "on " : "off",
                    ids.size(), tr.idsIssued());
        if (cmc) {
            CHECK(ids.size() == 1 && !ids.count(0));
            CHECK(tr.idsIssued() == 1);
        } else {
            CHECK(tr.idsIssued() > 1);   // negative control: without the shift the identity breaks
        }
    }

    // ---------------------------------------------------------------- edges
    {
        Tracker tr;
        Batch empty(1, kT0);
        tr.update(empty.b, 0.f);   // nothing at all
        CHECK(tr.size() == 0);
        Batch many(2, kT0 + kAiNs);   // 128 boxes, more than the track capacity
        for (int i = 0; i < DetBatch::kMaxDets; ++i) many.add(boxAt(14.0 + 28.0 * (i % 16), 40.0 + 40.0 * (i / 16), 35.0), 0.9f);
        tr.update(many.b, 0.f);
        CHECK(tr.size() == Tracker::kMaxTracks);
        Batch many2(3, kT0 + 2 * kAiNs);
        many2.b = many.b;
        many2.b.tCaptureNs = kT0 + 2 * kAiNs;
        tr.update(many2.b, 0.f);
        CHECK(tr.size() == Tracker::kMaxTracks);
        CHECK(confirmedCount(tr) == Tracker::kMaxTracks);
        tr.update(Batch(4, kT0 + 3 * kAiNs).b, 0.f);   // all missed: confirmed tracks become LOST, none deleted yet
        CHECK(tr.size() == Tracker::kMaxTracks);
        for (int i = 0; i < tr.size(); ++i) CHECK(tr[i].state == TrackState::Lost);

        Tracker d;
        Batch dup(1, kT0);
        const Box p = boxAt(200.0, 250.0, 100.0);
        dup.add(p, 0.9f);
        dup.add(p, 0.88f);                                                    // exact duplicate
        dup.add({p.x1 + 2.f, p.y1 + 1.f, p.x2 + 2.f, p.y2 + 1.f}, 0.85f);     // near duplicate
        dup.add({std::nanf(""), 10.f, 50.f, 100.f}, 0.9f);                    // malformed
        dup.add({300.f, 100.f, 300.5f, 200.f}, 0.9f);                         // width <= 1
        d.update(dup.b, 0.f);
        CHECK(d.size() == 1);

        // determinism: the same input twice gives the same IDs and boxes
        auto runOnce = [](std::vector<float>& out) {
            std::mt19937 rng(23);
            Tracker t;
            for (int k = 0; k < 30; ++k) {
                Batch b(static_cast<std::uint64_t>(k + 1), kT0 + k * kAiNs);
                b.add(noisy(boxAt(100.0 + 3.0 * k, 250.0, 100.0), rng, 2.0), 0.8f);
                b.add(noisy(boxAt(350.0 - 2.0 * k, 240.0, 90.0), rng, 2.0), 0.7f);
                t.update(b.b, 0.f);
            }
            for (int i = 0; i < t.size(); ++i) {
                float x1, y1, x2, y2;
                t[i].kf.box(x1, y1, x2, y2);
                out.insert(out.end(), {static_cast<float>(t[i].id), x1, y1, x2, y2});
            }
        };
        std::vector<float> r1, r2;
        runOnce(r1);
        runOnce(r2);
        CHECK(!r1.empty() && r1 == r2);
    }
    return test::finish("test_tracker");
}
