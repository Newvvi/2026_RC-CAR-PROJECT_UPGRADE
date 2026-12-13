// CPU affinity helpers (ARCHITECTURE_V3 §10): pin to every allowed CPU and confirm with sched_getcpu, invalid
// CPUs fail without throwing, CPU list parsing, thread names, scheduling classes and enterThread descriptions.
// Works on a single-CPU machine or in a container (only the CPUs this process may use are tried).
#include "TestUtil.h"
#include "rt/CpuAffinity.h"

#include <algorithm>
#include <thread>
#include <vector>

namespace {

bool sameList(const std::vector<int>& a, const std::vector<int>& b) { return a == b; }

}  // namespace

int main() {
    using namespace rc::rt;

    // parseCpuList
    CHECK(sameList(parseCpuList("0-2,5"), {0, 1, 2, 5}));
    CHECK(sameList(parseCpuList(" 3 "), {3}));
    CHECK(sameList(parseCpuList("2,3"), {2, 3}));
    CHECK(sameList(parseCpuList("1-1"), {1}));
    CHECK(parseCpuList("").empty());
    CHECK(parseCpuList("2-1").empty());     // descending
    CHECK(parseCpuList("1,,2").empty());
    CHECK(parseCpuList("1,").empty());      // trailing comma
    CHECK(parseCpuList("a").empty());
    CHECK(parseCpuList("-1").empty());
    CHECK(parseCpuList("99999").empty());   // beyond CPU_SETSIZE

    CHECK(cpuCount() >= 1);
    CHECK(!cpuValid(-1));
    CHECK(!cpuValid(1 << 20));
    CHECK(cpuValid(0));

    const std::vector<int> allowed = affinitySelf();
    CHECK(!allowed.empty());
    std::printf("  %d cpus online, allowed:", cpuCount());
    for (const int c : allowed) std::printf(" %d", c);
    std::printf(", rtprio limit %d\n", rtprioLimit());

    // pin a helper thread to every allowed CPU in turn (the main thread's mask stays untouched)
    std::thread pinner([&] {
        for (const int c : allowed) {
            CHECK(pinSelf(c));
            CHECK(sameList(affinitySelf(), {c}));
            std::this_thread::yield();
            CHECK(currentCpu() == c);
        }
        CHECK(pinSelf(allowed));   // back to the full set
        CHECK(affinitySelf() == allowed);
        // invalid requests: false, no exception, mask unchanged
        CHECK(!pinSelf(-1));
        CHECK(!pinSelf(1 << 20));
        CHECK(!pinSelf(std::vector<int>{}));
        CHECK(affinitySelf() == allowed);
        CHECK(!pinThread(0, 0));
        CHECK(!pinThread(-5, 0));
        CHECK(pinThread(currentTid(), allowed.front()));
        CHECK(sameList(affinitySelf(), {allowed.front()}));
    });
    pinner.join();
    CHECK(affinitySelf() == allowed);

    // names: truncated to 15 bytes; visible in the thread table
    std::thread named([&allowed] {
        nameSelf("rc-test-affinity-long-name");
        CHECK_EQ_STR(selfName(), "rc-test-affinit");
        CHECK(pinSelf(allowed.front()));   // the table must show the mask and the CPU the thread runs on
        const int tid = currentTid();
        bool found = false;
        for (const ThreadInfo& t : threadTable())
            if (t.tid == tid)
                found = t.name == "rc-test-affinit" && t.cpusAllowed == std::to_string(allowed.front()) &&
                        t.lastCpu == allowed.front();
        CHECK(found);
        CHECK(coreMapText().find("rc-test-affinit") != std::string::npos);
    });
    named.join();

    // scheduling classes: Batch/Other with nice >= 0 always work; Fifo may be refused (then false, no throw)
    std::thread sched([] {
        CHECK(setSched(Sched::Batch, 0, 5));
        CHECK(setSched(Sched::Other, 0, 6));   // nice may only grow without privileges
        const bool fifo = setSched(Sched::Fifo, 10);
        CHECK(!fifo || rtprioLimit() >= 10);   // FIFO only within RLIMIT_RTPRIO (a cgroup may still refuse it)
        setSched(Sched::Other, 0, 6);
    });
    sched.join();

    // enterThread: no pinning while runtime pin is off; pins when on
    std::thread entered([&] {
        RuntimeConfig cfg;
        cfg.pin = false;
        setRuntimeConfig(cfg);
        std::string d = enterThread("rc-t-nopin", allowed.front(), Sched::Other);
        CHECK(d.find("rc-t-nopin") == 0);
        CHECK(d.find("cpu") == std::string::npos);
        CHECK(affinitySelf() == allowed);
        cfg.pin = true;
        setRuntimeConfig(cfg);
        d = enterThread("rc-t-pin", allowed.back(), Sched::Batch, 0, 10);
        CHECK(d.find("cpu" + std::to_string(allowed.back())) != std::string::npos);
        CHECK(d.find("failed") == std::string::npos);
        CHECK(sameList(affinitySelf(), {allowed.back()}));
        d = enterThread("rc-t-bad", 1 << 20, Sched::Other);
        CHECK(d.find("failed") != std::string::npos);   // reported, not thrown
        cfg.pin = false;
        setRuntimeConfig(cfg);
    });
    entered.join();
    CHECK(!runtimeConfig().pin);
    return test::finish("test_affinity");
}
