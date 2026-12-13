#pragma once
// Model hot swap (ARCHITECTURE_V3 §6.4). A request is loaded and contract-checked on the "rc-load" thread
// (idle class, I/O core) while the running model keeps serving; the AI thread then warms the candidate up and
// swaps it in between two frames. A candidate that fails anywhere never replaces the running model.
// Without the shared ORT pool, loading runs on the AI thread instead (V2 behaviour): per-session pools would
// otherwise inherit the loader's idle class and CPU0 affinity.
#include "PersonDetector.h"
#include "core/DeviceHealth.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace rc::ai {

enum class SwapState : std::uint8_t { Idle, Loading, Warming, Swapped, Failed };
const char* swapStateName(SwapState s);

struct SwapStatus {
    SwapState state = SwapState::Idle;
    std::string target;        // model being (or last) loaded
    std::string active;        // model serving now ("" = none)
    std::string message;       // failure reason, or the contract note of the active model
    std::uint32_t epoch = 0;   // +1 on every successful swap
    double loadMs = 0, warmMs = 0;
};

struct ModelEvent {
    enum Kind : std::uint8_t { None, Swapped, Failed } kind = None;
    DeviceStatus failStatus = DeviceStatus::Fault;   // Absent: runtime not built / model file missing
    std::string model, message;
    std::uint32_t epoch = 0;
};

struct ModelManagerOptions {
    bool asyncLoad = true;     // honoured only when ortSharedPool() (or a custom factory) allows it
    int loaderCore = 0;
    int warmupRuns = 2;
    std::function<std::unique_ptr<InferenceEngine>()> engineFactory;   // empty = makeOrtEngine
    bool forceAsync = false;   // tests with fake engines: use the loader thread regardless of the ORT pool
};

class ModelManager {
public:
    explicit ModelManager(ModelManagerOptions opt = {});
    ~ModelManager();
    ModelManager(const ModelManager&) = delete;
    ModelManager& operator=(const ModelManager&) = delete;

    void request(const ModelSpec& spec);   // any thread; replaces a request that has not started yet
    bool busy() const;                     // a request is pending, loading or waiting for poll()
    // AI thread, once per loop. Installs a ready candidate (warmup here, then swap) or reports its failure.
    ModelEvent poll();
    PersonDetector* active() { return active_.get(); }    // AI thread only
    const ModelSpec& activeSpec() const { return activeSpec_; }   // AI thread only
    void dropActive(const std::string& why);              // AI thread: retire the running model
    SwapStatus status() const;
    std::uint32_t epoch() const { return epoch_.load(std::memory_order_acquire); }
    bool asyncLoading() const { return async_; }
    void stop();   // after the AI thread has exited

private:
    struct LoadResult {
        ModelSpec spec;
        std::unique_ptr<PersonDetector> det;
        DeviceStatus failStatus = DeviceStatus::Fault;
        std::string error, note;
        double loadMs = 0;
    };
    void loaderLoop();
    LoadResult load(const ModelSpec& spec) const;
    void retire(std::unique_ptr<PersonDetector> det);

    ModelManagerOptions opt_;
    bool async_ = false;
    std::thread loader_;
    mutable std::mutex m_;
    std::condition_variable cv_;
    bool stopping_ = false, loading_ = false;
    std::optional<ModelSpec> pending_;
    std::optional<LoadResult> ready_;
    std::vector<std::unique_ptr<PersonDetector>> retired_;
    SwapStatus status_;
    std::atomic<std::uint32_t> epoch_{0};
    // AI thread only
    std::unique_ptr<PersonDetector> active_;
    ModelSpec activeSpec_;
};

}  // namespace rc::ai
