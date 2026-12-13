// FramePool (ARCHITECTURE_V3 §10): fixed buffers (no reallocation), a referenced slot is never overwritten,
// latest/byId semantics, writer starvation is a counted drop, close() wakes waiters, and a multi-reader stress run
// where every frame is filled with a pattern derived from its id.
#include "TestUtil.h"
#include "rt/FramePool.h"

#include <atomic>
#include <chrono>
#include <cstring>
#include <thread>
#include <vector>

namespace {

using rc::rt::FramePool;
using rc::rt::FrameMeta;
using rc::rt::FrameRef;

std::uint8_t pattern(std::uint64_t id) { return static_cast<std::uint8_t>(id * 37u + 11u); }

// Writes one frame filled with pattern(id). Returns the slot or -1 (starved).
int writeFrame(FramePool& pool, std::uint64_t id) {
    const int slot = pool.beginWrite();
    if (slot < 0) return -1;
    cv::Mat& m = pool.writeBuffer(slot);
    m.setTo(cv::Scalar::all(pattern(id)));
    FrameMeta meta;
    meta.id = id;
    pool.commit(slot, meta);
    return slot;
}

// Samples 17 bytes spread over the image (first, last and a stride in between).
bool frameMatches(const FrameRef& r) {
    const cv::Mat& m = r.mat();
    const std::uint8_t want = pattern(r.meta().id);
    const std::size_t total = m.total() * m.elemSize();
    for (std::size_t k = 0; k <= 16; ++k) {
        const std::size_t off = k == 16 ? total - 1 : k * (total / 16);
        if (m.data[off] != want) return false;
    }
    return true;
}

}  // namespace

int main() {
    const cv::Size size(448, 336);
    {   // slot count clamp, buffers allocated once
        FramePool tiny(1, size);
        CHECK(tiny.slots() == 2);
        FramePool big(100, size);
        CHECK(big.slots() == FramePool::kMaxSlots);
        FramePool zero(4, cv::Size(0, 0));
        CHECK(zero.size() == cv::Size(448, 336));
    }

    FramePool pool(4, size);
    CHECK(!pool.acquireLatest());   // nothing published yet
    CHECK(pool.latestId() == 0);
    std::vector<const void*> ptrs;
    for (int i = 0; i < pool.slots(); ++i) ptrs.push_back(pool.slotData(i));

    // zero readers: round robin, never the latest slot, never starved
    std::uint64_t id = 0;
    int prevSlot = -1;
    for (int i = 0; i < 100; ++i) {
        const int slot = writeFrame(pool, ++id);
        CHECK(slot >= 0);
        CHECK(slot != prevSlot);
        prevSlot = slot;
    }
    CHECK(pool.starved() == 0);
    CHECK(pool.commits() == 100);
    CHECK(pool.latestId() == id);
    {
        FrameRef r = pool.acquireLatest();
        CHECK(r && r.meta().id == id);
        CHECK(r && r.meta().w == 448 && r.meta().h == 336 && r.meta().tCommitNs > 0);
        CHECK(r && frameMatches(r));
    }

    // a held frame is never overwritten
    FrameRef held = pool.acquireLatest();
    const std::uint64_t heldId = held.meta().id;
    const int heldSlot = held.slot();
    for (int i = 0; i < 50; ++i) {
        const int slot = writeFrame(pool, ++id);
        CHECK(slot != heldSlot);
    }
    CHECK(held.meta().id == heldId);
    CHECK(frameMatches(held));
    held.reset();
    CHECK(!held);

    // byId: hit for a frame still in the pool, miss for overwritten, 0 and future ids
    {
        FrameRef hit = pool.acquireById(id);
        CHECK(hit && hit.meta().id == id && frameMatches(hit));
        CHECK(!pool.acquireById(id - 40));   // long overwritten (4 slots)
        CHECK(!pool.acquireById(0));
        CHECK(!pool.acquireById(id + 1));
    }

    // starvation with N-1 slots held: exactly one more frame can be written, then each beginWrite is a counted drop
    {
        std::vector<FrameRef> refs;
        for (int i = 0; i < pool.slots() - 1; ++i) {
            CHECK(writeFrame(pool, ++id) >= 0);
            refs.push_back(pool.acquireLatest());
        }
        CHECK(pool.referencedSlots() == pool.slots() - 1);
        const std::uint64_t starved0 = pool.starved();
        CHECK(writeFrame(pool, ++id) >= 0);   // the one free slot
        for (int i = 0; i < 5; ++i) CHECK(writeFrame(pool, id + 1) < 0);
        CHECK(pool.starved() == starved0 + 5);
        CHECK(pool.latestId() == id);         // dropped frames never became visible
        for (const FrameRef& r : refs) CHECK(frameMatches(r));
        refs.front().reset();
        CHECK(writeFrame(pool, ++id) >= 0);   // a released slot is reused
    }
    CHECK(pool.referencedSlots() == 0);

    // waitNewer: immediate when newer exists, empty on timeout
    {
        FrameRef r = pool.waitNewer(id - 1, 1000);
        CHECK(r && r.meta().id == id);
        const auto t0 = std::chrono::steady_clock::now();
        CHECK(!pool.waitNewer(id, 50));
        CHECK(std::chrono::steady_clock::now() - t0 >= std::chrono::milliseconds(40));
    }

    // buffers never reallocated
    for (int i = 0; i < pool.slots(); ++i) CHECK(pool.slotData(i) == ptrs[static_cast<std::size_t>(i)]);

    // close wakes a waiter
    {
        std::atomic<bool> woke{false}, inWait{false}, done{false};
        std::thread waiter([&] {
            inWait = true;
            FrameRef r = pool.waitNewer(pool.latestId(), 5000);
            woke = !r;
            done = true;
        });
        while (!inWait.load()) std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::milliseconds(100));   // let it block inside waitNewer
        CHECK(!done.load());                                         // no new frame, not closed: still waiting
        const auto t0 = std::chrono::steady_clock::now();
        pool.close();
        waiter.join();
        CHECK(woke.load());
        CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(3));   // woken, not the 5 s timeout
        CHECK(!pool.waitNewer(0, 1000));   // closed: returns immediately
    }

    // stress: 1 writer, 3 readers (latest, waitNewer, byId) for 1 s on 6 slots
    {
        FramePool sp(6, cv::Size(320, 240));
        std::atomic<bool> stop{false};
        std::atomic<std::uint64_t> bad{0}, reads{0}, backwards{0};
        std::thread writer([&] {
            std::uint64_t k = 0;
            while (!stop.load()) writeFrame(sp, ++k);
        });
        auto latestReader = [&] {
            std::uint64_t last = 0;
            while (!stop.load()) {
                FrameRef r = sp.acquireLatest();
                if (!r) continue;
                if (!frameMatches(r)) ++bad;
                if (r.meta().id < last) ++backwards;
                last = r.meta().id;
                ++reads;
            }
        };
        auto waitReader = [&] {
            std::uint64_t last = 0;
            while (!stop.load()) {
                FrameRef r = sp.waitNewer(last, 20);
                if (!r) continue;
                if (!frameMatches(r)) ++bad;
                if (r.meta().id <= last) ++backwards;
                last = r.meta().id;
                ++reads;
            }
        };
        auto byIdReader = [&] {
            while (!stop.load()) {
                const std::uint64_t want = sp.latestId();
                FrameRef r = sp.acquireById(want > 2 ? want - 2 : want);
                if (!r) continue;
                if (!frameMatches(r)) ++bad;
                ++reads;
            }
        };
        std::thread a(latestReader), b(waitReader), c(byIdReader);
        std::this_thread::sleep_for(std::chrono::seconds(1));
        stop = true;
        writer.join();
        a.join();
        b.join();
        c.join();
        std::printf("  stress: %llu frames, %llu reads, %llu starved\n", static_cast<unsigned long long>(sp.commits()),
                    static_cast<unsigned long long>(reads.load()), static_cast<unsigned long long>(sp.starved()));
        CHECK(bad.load() == 0);
        CHECK(backwards.load() == 0);
        CHECK(sp.commits() > 100);
        CHECK(reads.load() > 100);
        CHECK(sp.referencedSlots() == 0);
    }
    return test::finish("test_frame_pool");
}
