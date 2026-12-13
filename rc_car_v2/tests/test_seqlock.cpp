// Seqlock (ARCHITECTURE_V3 §10): one writer storing as fast as it can and two readers for 1 s. Every field of the
// payload is derived from one counter, so a torn read (fields from two different stores) is detected.
// The payload size (100 bytes, alignment 4) is not a multiple of 8, which exercises the partial last word.
#include "TestUtil.h"
#include "rt/Seqlock.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>
#include <type_traits>

namespace {

struct Payload {
    std::uint32_t w[24];
    std::uint8_t tail[3];
};
static_assert(sizeof(Payload) % 8 != 0, "payload should end in a partial word");
static_assert(std::is_trivially_copyable_v<Payload>);

Payload make(std::uint32_t k) {
    Payload p{};
    for (std::uint32_t i = 0; i < 24; ++i) p.w[i] = k + i;   // every word changes between two stores
    for (std::uint32_t i = 0; i < 3; ++i) p.tail[i] = static_cast<std::uint8_t>(k + i);
    return p;
}

bool consistent(const Payload& p) {   // all words and the partial tail come from the same k
    const std::uint32_t k = p.w[0];
    for (std::uint32_t i = 1; i < 24; ++i)
        if (p.w[i] != k + i) return false;
    for (std::uint32_t i = 0; i < 3; ++i)
        if (p.tail[i] != static_cast<std::uint8_t>(k + i)) return false;
    return true;
}

}  // namespace

int main() {
    {   // basics: zero initial value, even sequence, +2 per store
        rc::rt::Seqlock<Payload> s;
        const Payload z = s.load();
        CHECK(z.w[0] == 0 && z.w[23] == 0 && z.tail[2] == 0);
        CHECK(s.sequence() == 0);
        s.store(make(7));
        CHECK(s.sequence() == 2);
        Payload out{};
        std::uint64_t seq = 0;
        CHECK(s.tryLoad(out, &seq));
        CHECK(seq == 2);
        CHECK(consistent(out));
        CHECK(out.w[0] == 7 && out.tail[2] == 9);
    }

    rc::rt::Seqlock<Payload> s(make(1));
    std::atomic<bool> stop{false};
    std::atomic<std::uint64_t> writes{0};
    std::thread writer([&] {
        std::uint32_t k = 1;
        while (!stop.load(std::memory_order_relaxed)) {
            s.store(make(++k));
            writes.fetch_add(1, std::memory_order_relaxed);
        }
    });
    std::atomic<std::uint64_t> torn{0}, reads{0}, backwards{0};
    auto reader = [&] {
        std::uint64_t lastSeq = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            Payload p{};
            std::uint64_t seq = 0;
            if (!s.tryLoad(p, &seq)) continue;
            if (!consistent(p)) torn.fetch_add(1, std::memory_order_relaxed);
            if (seq < lastSeq) backwards.fetch_add(1, std::memory_order_relaxed);
            lastSeq = seq;
            reads.fetch_add(1, std::memory_order_relaxed);
            const Payload q = s.load();   // the blocking variant too
            if (!consistent(q)) torn.fetch_add(1, std::memory_order_relaxed);
        }
    };
    std::thread r1(reader), r2(reader);
    std::this_thread::sleep_for(std::chrono::seconds(1));
    stop = true;
    writer.join();
    r1.join();
    r2.join();
    std::printf("  writes %llu, reads %llu\n", static_cast<unsigned long long>(writes.load()),
                static_cast<unsigned long long>(reads.load()));
    CHECK(torn.load() == 0);
    CHECK(backwards.load() == 0);
    CHECK(writes.load() > 1000);
    CHECK(reads.load() > 100);
    CHECK(s.sequence() % 2 == 0);
    return test::finish("test_seqlock");
}
