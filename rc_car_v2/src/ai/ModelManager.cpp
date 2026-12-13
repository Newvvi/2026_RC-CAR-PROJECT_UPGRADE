#include "ModelManager.h"

#include "core/Clock.h"
#include "core/Log.h"
#include "rt/CpuAffinity.h"

#include <chrono>
#include <filesystem>

namespace rc::ai {
namespace {
double msSince(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }
}  // namespace

const char* swapStateName(SwapState s) {
    switch (s) {
        case SwapState::Idle: return "IDLE";
        case SwapState::Loading: return "LOADING";
        case SwapState::Warming: return "WARMING";
        case SwapState::Swapped: return "SWAPPED";
        case SwapState::Failed: return "FAILED";
    }
    return "?";
}

ModelManager::ModelManager(ModelManagerOptions opt) : opt_(std::move(opt)) {
    if (!opt_.engineFactory) opt_.engineFactory = [] { return makeOrtEngine(); };
    async_ = opt_.forceAsync || (opt_.asyncLoad && ortSharedPool());
    if (async_) loader_ = std::thread([this] { loaderLoop(); });
}

ModelManager::~ModelManager() { stop(); }

void ModelManager::stop() {
    {
        std::lock_guard<std::mutex> lk(m_);
        stopping_ = true;
    }
    cv_.notify_all();
    if (loader_.joinable()) loader_.join();
    std::vector<std::unique_ptr<PersonDetector>> retired;
    std::optional<LoadResult> ready;
    {
        std::lock_guard<std::mutex> lk(m_);
        retired.swap(retired_);
        ready.swap(ready_);
        pending_.reset();
    }
    active_.reset();   // the AI thread is gone by now
}

void ModelManager::request(const ModelSpec& spec) {
    {
        std::lock_guard<std::mutex> lk(m_);
        pending_ = spec;
        status_.state = SwapState::Loading;
        status_.target = spec.name;
        status_.message.clear();
    }
    cv_.notify_all();
}

bool ModelManager::busy() const {
    std::lock_guard<std::mutex> lk(m_);
    return pending_.has_value() || loading_ || ready_.has_value();
}

SwapStatus ModelManager::status() const {
    std::lock_guard<std::mutex> lk(m_);
    SwapStatus s = status_;
    s.epoch = epoch();
    return s;
}

ModelManager::LoadResult ModelManager::load(const ModelSpec& spec) const {
    LoadResult r;
    r.spec = spec;
    const auto t0 = Clock::now();
    auto engine = opt_.engineFactory();
    if (!engine) {
        r.failStatus = DeviceStatus::Absent;
        r.error = "inference runtime not built";
        return r;
    }
    std::error_code ec;
    if (spec.path.empty() || !std::filesystem::exists(spec.path, ec)) {
        r.failStatus = DeviceStatus::Absent;
        r.error = "model file not found: " + spec.path;
        return r;
    }
    auto det = std::make_unique<PersonDetector>(std::move(engine), spec);
    std::string err;
    if (!det->load(err)) {
        r.error = "load failed: " + err;
        return r;
    }
    if (!det->validateContract(err, &r.note)) {
        r.error = "contract: " + err;
        return r;
    }
    r.det = std::move(det);
    r.loadMs = msSince(t0);
    return r;
}

void ModelManager::loaderLoop() {
    rt::enterThread("rc-load", opt_.loaderCore, rt::Sched::Idle);
    std::unique_lock<std::mutex> lk(m_);
    while (!stopping_) {
        cv_.wait(lk, [this] { return stopping_ || pending_.has_value() || !retired_.empty(); });
        if (stopping_) break;
        if (!retired_.empty()) {   // session teardown off the AI thread
            std::vector<std::unique_ptr<PersonDetector>> old;
            old.swap(retired_);
            lk.unlock();
            old.clear();
            lk.lock();
            continue;
        }
        ModelSpec spec = std::move(*pending_);
        pending_.reset();
        loading_ = true;
        lk.unlock();
        LoadResult r = load(spec);
        lk.lock();
        loading_ = false;
        if (pending_ || stopping_) {   // superseded while loading: discard (destroyed on the next pass)
            if (r.det) retired_.push_back(std::move(r.det));
            continue;
        }
        ready_ = std::move(r);
    }
}

void ModelManager::retire(std::unique_ptr<PersonDetector> det) {
    if (!det) return;
    if (!async_) return;   // synchronous mode: destroyed here, on the AI thread (V2 behaviour)
    {
        std::lock_guard<std::mutex> lk(m_);
        retired_.push_back(std::move(det));
    }
    cv_.notify_all();
}

ModelEvent ModelManager::poll() {
    std::optional<LoadResult> r;
    {
        std::unique_lock<std::mutex> lk(m_);
        if (!async_ && pending_) {
            ModelSpec spec = std::move(*pending_);
            pending_.reset();
            loading_ = true;
            lk.unlock();
            r = load(spec);
            lk.lock();
            loading_ = false;
        } else if (ready_) {
            r = std::move(ready_);
            ready_.reset();
        }
    }
    if (!r) return {};

    ModelEvent ev;
    ev.model = r->spec.name;
    auto fail = [&](DeviceStatus st, const std::string& msg) {
        ev.kind = ModelEvent::Failed;
        ev.failStatus = st;
        ev.message = msg;
        std::lock_guard<std::mutex> lk(m_);
        if (!pending_) {   // a newer request keeps showing LOADING
            status_.state = SwapState::Failed;
            status_.target = r->spec.name;
            status_.message = msg;
        }
        return ev;
    };
    if (!r->det) return fail(r->failStatus, r->error);

    {
        std::lock_guard<std::mutex> lk(m_);
        if (!pending_) status_.state = SwapState::Warming;
    }
    // Warm up on this thread: the first runs size the arena and pre-pack weights where they will be used.
    const auto t0 = Clock::now();
    std::string err;
    if (!r->det->warmup(opt_.warmupRuns, err)) {
        retire(std::move(r->det));
        return fail(DeviceStatus::Fault, "warmup failed: " + err);
    }
    const double warmMs = msSince(t0);
    std::unique_ptr<PersonDetector> old = std::move(active_);
    active_ = std::move(r->det);
    activeSpec_ = r->spec;
    const std::uint32_t epoch = epoch_.fetch_add(1, std::memory_order_acq_rel) + 1;
    retire(std::move(old));
    {
        std::lock_guard<std::mutex> lk(m_);
        status_.active = activeSpec_.name;
        status_.loadMs = r->loadMs;
        status_.warmMs = warmMs;
        if (!pending_) {
            status_.state = SwapState::Swapped;
            status_.target = activeSpec_.name;
            status_.message = r->note;
        }
    }
    logInfo("ai", "model " + activeSpec_.name + " active (epoch " + std::to_string(epoch) + ", load " +
                      std::to_string(static_cast<int>(r->loadMs)) + " ms, warmup " + std::to_string(static_cast<int>(warmMs)) +
                      " ms" + (r->note.empty() ? "" : ", " + r->note) + ")");
    ev.kind = ModelEvent::Swapped;
    ev.epoch = epoch;
    ev.message = r->note;
    return ev;
}

void ModelManager::dropActive(const std::string& why) {
    if (!active_) return;
    retire(std::move(active_));
    active_.reset();
    std::lock_guard<std::mutex> lk(m_);
    status_.active.clear();
    if (!pending_) {
        status_.state = SwapState::Failed;
        status_.message = why;
    }
}

}  // namespace rc::ai
