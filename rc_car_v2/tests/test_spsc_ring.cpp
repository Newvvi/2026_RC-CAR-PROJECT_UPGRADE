// SpscRing (ARCHITECTURE_V3 §10): FIFO order, exact full/empty, index wraparound for capacities 1, 2 and 8,
// then 10^6 items between two threads with nothing lost, reordered or torn.
#include "TestUtil.h"
#include "rt/SpscRing.h"

#include <cstdint>
#include <thread>

namespace {

struct Item {
    std::uint64_t seq = 0, inv = 0;   // inv == ~seq: a torn copy breaks the pair
};

template <std::size_t N>
void singleThread() {
    rc::rt::SpscRing<Item, N> r;
    Item v;
    CHECK(r.capacity() == N);
    CHECK(r.empty());
    CHECK(!r.tryPop(v));
    std::uint64_t next = 1, expect = 1;
    for (int round = 0; round < 5; ++round) {   // fill to exactly full and drain, wrapping the indices
        for (std::size_t i = 0; i < N; ++i) {
            CHECK(r.tryPush({next, ~next}));
            ++next;
        }
        CHECK(r.size() == N);
        CHECK(!r.tryPush({999, ~999ull}));      // full: rejected, nothing overwritten
        for (std::size_t i = 0; i < N; ++i) {
            CHECK(r.tryPop(v));
            CHECK(v.seq == expect && v.inv == ~expect);
            ++expect;
        }
        CHECK(r.empty());
        CHECK(!r.tryPop(v));
    }
    for (int i = 0; i < 1000; ++i) {            // one in, one out across many wraps
        CHECK(r.tryPush({next, ~next}));
        ++next;
        CHECK(r.tryPop(v));
        CHECK(v.seq == expect);
        ++expect;
    }
    CHECK(r.empty());
}

}  // namespace

int main() {
    singleThread<1>();
    singleThread<2>();
    singleThread<8>();

    constexpr std::uint64_t kItems = 1'000'000;
    rc::rt::SpscRing<Item, 64> ring;
    std::thread producer([&] {
        for (std::uint64_t i = 1; i <= kItems;) {
            if (ring.tryPush({i, ~i})) ++i;
            else std::this_thread::yield();
        }
    });
    std::uint64_t expect = 1, received = 0, outOfOrder = 0, torn = 0;
    Item v;
    while (received < kItems) {
        if (!ring.tryPop(v)) {
            std::this_thread::yield();
            continue;
        }
        if (v.seq != expect) ++outOfOrder;
        if (v.inv != ~v.seq) ++torn;
        expect = v.seq + 1;
        ++received;
    }
    producer.join();
    CHECK(outOfOrder == 0);
    CHECK(torn == 0);
    CHECK(received == kItems);
    CHECK(expect == kItems + 1);
    CHECK(ring.empty());
    return test::finish("test_spsc_ring");
}
