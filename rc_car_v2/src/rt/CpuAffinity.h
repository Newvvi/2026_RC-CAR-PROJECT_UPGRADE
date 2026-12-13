#pragma once
// CPU pinning, thread names and scheduling classes for the V3 core map (ARCHITECTURE_V3 §4).
//   CPU0 = I/O, UI, control (and every device IRQ)   CPU1 = rc-ai   CPU2-3 = ONNX Runtime workers
// Every call is best-effort: failures return false and never throw, so the runtime still works on a
// machine with fewer cores, without RLIMIT_RTPRIO, or inside a container.
#include <string>
#include <vector>

namespace rc::rt {

struct RtPriorities {
    int watchdog = 60, drive = 55, pfc = 50, imu = 45, capture = 40;   // SCHED_FIFO, used only if allowed
};

struct RuntimeConfig {
    bool pin = true;                     // false: no affinity calls at all (V2 behaviour)
    int ioCore = 0, aiCore = 1;
    std::vector<int> ortWorkerCores{2, 3};
    RtPriorities rt;
};

int cpuCount();                          // online CPUs
bool cpuValid(int cpu);
bool pinSelf(int cpu);                   // calling thread only
bool pinSelf(const std::vector<int>& cpus);
bool pinThread(int tid, int cpu);        // Linux thread id
std::vector<int> affinitySelf();
int currentCpu();                        // sched_getcpu(), -1 on error
int currentTid();
void nameSelf(const std::string& name);  // truncated to 15 bytes (kernel limit)
std::string selfName();

enum class Sched { Other, Batch, Idle, Fifo };
// Fifo needs RLIMIT_RTPRIO >= prio; otherwise the thread stays SCHED_OTHER and false is returned.
// Batch/Other apply `nice` (only >= 0 is possible without privileges).
bool setSched(Sched s, int prio = 0, int nice = 0);
int rtprioLimit();                       // RLIMIT_RTPRIO soft limit (0 = no real-time allowed)

// "0-2,5" -> {0,1,2,5}. Empty, malformed or descending ranges -> {}.
std::vector<int> parseCpuList(const std::string& s);

struct ThreadInfo {
    int tid = 0;
    std::string name, cpusAllowed;
    int lastCpu = -1;
};
std::vector<ThreadInfo> threadTable();   // /proc/self/task/*
std::string coreMapText();               // "tid name cpus=.. last=.." one per line

// Process bootstrap: call first in main(), before any thread exists. Pins the calling thread to the I/O core
// so that every thread created later (Qt, libcamera, GStreamer, OpenCV) inherits CPU0 (ARCHITECTURE_V3 §4.2).
void bootstrap(const RuntimeConfig& cfg, const std::string& mainName);
void setRuntimeConfig(const RuntimeConfig& cfg);
RuntimeConfig runtimeConfig();           // what bootstrap()/setRuntimeConfig() set; before that pin=false

// Service threads: name + optional pin (only when runtimeConfig().pin and core >= 0) + scheduling class.
// Returns a short description for the log ("rc-pfc cpu0 OTHER").
std::string enterThread(const std::string& name, int core, Sched s = Sched::Other, int prio = 0, int nice = 0);

}  // namespace rc::rt
