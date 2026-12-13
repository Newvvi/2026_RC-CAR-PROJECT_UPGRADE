// ONNX Runtime CPU backend. Compiled only when RC_WITH_ORT is ON.
#include "InferenceEngine.h"

#include "core/Log.h"
#include "rt/CpuAffinity.h"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <thread>

namespace rc::ai {
namespace {

// ---------------------------------------------------------------- process-wide runtime (ARCHITECTURE_V3 §4)
struct RuntimeState {
    std::mutex m;
    bool global = false;          // configureOrtRuntime() chose the shared pool
    OrtRuntimeOptions opt;
    Ort::Env* env = nullptr;      // leaked on purpose: lives until exit, no static-destruction ordering issues
    std::atomic<int> nextWorker{0};
};

RuntimeState& state() {
    static RuntimeState s;
    return s;
}

std::string describeLocked(const RuntimeState& st) {
    if (!st.global) return "per-session pools";
    std::string cores;
    for (const int c : st.opt.workerCores) cores += (cores.empty() ? "" : ",") + std::to_string(c);
    return "global pool x" + std::to_string(st.opt.intraThreads) + " (workers on " + (cores.empty() ? "any" : cores) +
           ", spin " + (st.opt.spin ? "on" : "off") + ")";
}

// ORT asks us to create its pool threads: pin each to the next worker core and give it a name (htop / perf).
// The scheduling class is reset explicitly because a new thread inherits the creator's class.
OrtCustomThreadHandle createWorker(void* options, OrtThreadWorkerFn fn, void* param) {
    auto* st = static_cast<RuntimeState*>(options);
    const int idx = st->nextWorker.fetch_add(1);
    const auto& cores = st->opt.workerCores;   // immutable once the env exists
    const int core = cores.empty() ? -1 : cores[static_cast<std::size_t>(idx) % cores.size()];
    try {
        auto* t = new std::thread([fn, param, core, idx] {
            rt::enterThread("ort-w" + std::to_string(core >= 0 ? core : idx), core, rt::Sched::Other, 0, 0);
            if (core < 0 && rt::runtimeConfig().pin) {   // no worker core: any CPU but the creator's I/O core
                std::vector<int> cpus;
                for (int c = 0; c < rt::cpuCount(); ++c)
                    if (c != rt::runtimeConfig().ioCore) cpus.push_back(c);
                if (!cpus.empty()) rt::pinSelf(cpus);
            }
            fn(param);
        });
        return reinterpret_cast<OrtCustomThreadHandle>(t);
    } catch (const std::exception& e) {
        logError("ai", std::string("cannot create ORT worker: ") + e.what());
        return nullptr;
    }
}

void joinWorker(OrtCustomThreadHandle h) {
    auto* t = reinterpret_cast<std::thread*>(const_cast<OrtCustomHandleType*>(h));
    if (!t) return;
    if (t->joinable()) t->join();
    delete t;
}

// Must be called with st.m held.
Ort::Env& envLocked(RuntimeState& st) {
    if (!st.env) {
        if (st.global) {
            Ort::ThreadingOptions tp;
            tp.SetGlobalIntraOpNumThreads(st.opt.intraThreads);   // includes the calling thread (rc-ai)
            tp.SetGlobalInterOpNumThreads(1);
            tp.SetGlobalSpinControl(st.opt.spin ? 1 : 0);
            // No SetGlobalDenormalAsZero: it would apply to the workers but not to the caller and make results
            // depend on which thread ran a chunk.
            tp.SetGlobalCustomCreateThreadFn(createWorker);
            tp.SetGlobalCustomThreadCreationOptions(&st);
            tp.SetGlobalCustomJoinThreadFn(joinWorker);
            st.env = new Ort::Env(tp, ORT_LOGGING_LEVEL_WARNING, "rc_car_v3");
        } else {
            st.env = new Ort::Env(ORT_LOGGING_LEVEL_WARNING, "rc_car_v2");
        }
    }
    return *st.env;
}

Ort::Env& env(bool& global) {
    auto& st = state();
    std::lock_guard lk(st.m);
    global = st.global;
    return envLocked(st);
}

std::size_t elementCount(const std::vector<std::int64_t>& shape) {
    std::size_t n = 1;
    for (const auto d : shape) n *= static_cast<std::size_t>(d);
    return n;
}

// ---------------------------------------------------------------- engine
class OrtEngine : public InferenceEngine {
public:
    ~OrtEngine() override { reset(); }

    bool load(const ModelSpec& spec, std::string& error) override {
        reset();
        try {
            bool global = false;
            Ort::Env& e = env(global);
            const int intra = spec.intraThreads > 0 ? spec.intraThreads : 2;
            Ort::SessionOptions opts;
            if (global) {
                opts.DisablePerSessionThreads();   // use the env's pinned pool
            } else {
                opts.SetIntraOpNumThreads(intra);
                opts.SetInterOpNumThreads(spec.interThreads > 0 ? spec.interThreads : 1);
                if (!spec.allowSpinning) {
                    opts.AddConfigEntry("session.intra_op.allow_spinning", "0");
                    opts.AddConfigEntry("session.inter_op.allow_spinning", "0");
                }
            }
            opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            std::string provider = "CPU";
            if (spec.provider == "xnnpack") {
                try {
                    // XNNPACK runs its own thread pool; ORT recommends intra_op=1 for the session itself.
                    opts.AppendExecutionProvider("XNNPACK", {{"intra_op_num_threads", std::to_string(intra)}});
                    if (!global) opts.SetIntraOpNumThreads(1);
                    provider = "XNNPACK";
                } catch (const std::exception& ex) {
                    provider = std::string("CPU (xnnpack unavailable: ") + ex.what() + ")";
                }
            }
            session_ = std::make_unique<Ort::Session>(e, spec.path.c_str(), opts);

            Ort::AllocatorWithDefaultOptions alloc;
            if (session_->GetInputCount() != 1) {
                error = "expected 1 input, model has " + std::to_string(session_->GetInputCount());
                reset();
                return false;
            }
            inputName_ = session_->GetInputNameAllocated(0, alloc).get();
            const Ort::TypeInfo inType = session_->GetInputTypeInfo(0);   // keep alive while its views are used
            const auto inInfo = inType.GetTensorTypeAndShapeInfo();
            if (inInfo.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                error = "input " + inputName_ + " is not float32";
                reset();
                return false;
            }
            const auto shape = inInfo.GetShape();
            if (shape.size() == 4 && shape[1] > 0 && shape[1] != 3) {
                error = "input " + inputName_ + " must have 3 channels";
                reset();
                return false;
            }
            size_ = cv::Size(spec.inputWidth, spec.inputHeight);
            if (spec.inputFromModel && shape.size() == 4 && shape[2] > 0 && shape[3] > 0)
                size_ = cv::Size(static_cast<int>(shape[3]), static_cast<int>(shape[2]));
            outputNames_.clear();
            for (std::size_t i = 0; i < session_->GetOutputCount(); ++i)
                outputNames_.push_back(session_->GetOutputNameAllocated(i, alloc).get());
            inPtr_ = {inputName_.c_str()};
            outPtr_.clear();
            for (const auto& n : outputNames_) outPtr_.push_back(n.c_str());
            if (!bindStatic(error)) {
                reset();
                return false;
            }
            describe_ = "onnxruntime " + std::string(Ort::GetVersionString()) + " " + provider +
                        (global ? " global-pool" : " x" + std::to_string(intra)) + (dynamicOut_ ? "" : " iobind") +
                        " input " + inputName_ + " " + std::to_string(size_.width) + "x" + std::to_string(size_.height);
            return true;
        } catch (const std::exception& ex) {
            error = ex.what();
            reset();
            return false;
        }
    }

    cv::Size inputSize() const override { return size_; }

    // V2 path (reference; bench and tests): plain Run() with ORT-allocated outputs copied into `outputs`.
    bool run(const std::vector<float>& input, std::vector<Tensor>& outputs, std::string& error) override {
        if (!session_) {
            error = "session not loaded";
            return false;
        }
        try {
            const std::int64_t shape[4] = {1, 3, size_.height, size_.width};
            auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            Ort::Value in = Ort::Value::CreateTensor<float>(mem, const_cast<float*>(input.data()), input.size(), shape, 4);
            auto res = session_->Run(Ort::RunOptions{nullptr}, inPtr_.data(), &in, 1, outPtr_.data(), outPtr_.size());
            outputs.resize(res.size());
            for (std::size_t i = 0; i < res.size(); ++i) {
                auto info = res[i].GetTensorTypeAndShapeInfo();
                outputs[i].name = outputNames_[i];
                outputs[i].shape = info.GetShape();
                if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                    error = "output " + outputNames_[i] + " is not float32";
                    return false;
                }
                const float* p = res[i].GetTensorData<float>();
                outputs[i].data.assign(p, p + info.GetElementCount());
            }
            return true;
        } catch (const std::exception& e) {
            error = e.what();
            return false;
        }
    }

    // V3 path: IoBinding over engine-owned buffers, bound once at load (ARCHITECTURE_V3 §6.3).
    float* inputBuffer() override { return in_.empty() ? nullptr : in_.data(); }

    bool runInPlace(std::string& error) override {
        if (!session_ || !binding_) {
            error = "session not loaded";
            return false;
        }
        try {
            session_->Run(runOpts_, *binding_);
            if (dynamicOut_) {   // shapes unknown at load: ORT allocated the outputs, copy them out
                std::vector<Ort::Value> vals = binding_->GetOutputValues();
                if (vals.size() != out_.size()) {
                    error = "output count changed";
                    return false;
                }
                for (std::size_t i = 0; i < vals.size(); ++i) {
                    auto info = vals[i].GetTensorTypeAndShapeInfo();
                    out_[i].shape = info.GetShape();
                    const float* p = vals[i].GetTensorData<float>();
                    out_[i].data.assign(p, p + info.GetElementCount());
                }
            }
            return true;
        } catch (const std::exception& e) {
            error = e.what();
            return false;
        }
    }

    const std::vector<Tensor>& outputs() const override { return out_; }
    bool zeroCopy() const override { return binding_ && !dynamicOut_; }
    std::string describe() const override { return describe_; }

private:
    bool bindStatic(std::string& error) {
        mem_ = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        runOpts_ = Ort::RunOptions();
        in_.assign(static_cast<std::size_t>(3) * static_cast<std::size_t>(size_.area()), 0.f);
        inShape_ = {1, 3, size_.height, size_.width};
        inValue_ = Ort::Value::CreateTensor<float>(mem_, in_.data(), in_.size(), inShape_.data(), inShape_.size());
        binding_ = std::make_unique<Ort::IoBinding>(*session_);
        binding_->BindInput(inputName_.c_str(), inValue_);
        out_.assign(outputNames_.size(), Tensor{});
        outValues_.clear();
        outValues_.reserve(outputNames_.size());
        dynamicOut_ = false;
        for (std::size_t i = 0; i < outputNames_.size(); ++i) {
            const Ort::TypeInfo type = session_->GetOutputTypeInfo(i);
            const auto info = type.GetTensorTypeAndShapeInfo();
            if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                error = "output " + outputNames_[i] + " is not float32";
                return false;
            }
            Tensor& t = out_[i];
            t.name = outputNames_[i];
            t.shape = info.GetShape();
            if (!t.shape.empty() && t.shape[0] < 0) t.shape[0] = 1;   // dynamic batch: we always run batch 1
            const bool fixed = !t.shape.empty() &&
                               std::all_of(t.shape.begin(), t.shape.end(), [](std::int64_t d) { return d > 0; });
            if (fixed) {
                t.data.assign(elementCount(t.shape), 0.f);
                outValues_.push_back(
                    Ort::Value::CreateTensor<float>(mem_, t.data.data(), t.data.size(), t.shape.data(), t.shape.size()));
                binding_->BindOutput(t.name.c_str(), outValues_.back());
            } else {
                dynamicOut_ = true;
                binding_->BindOutput(t.name.c_str(), mem_);
            }
        }
        return true;
    }

    void reset() {
        binding_.reset();
        outValues_.clear();
        inValue_ = Ort::Value{nullptr};
        session_.reset();
        in_.clear();
        out_.clear();
        dynamicOut_ = false;
    }

    // Declaration order = reverse destruction order: the binding goes before the values, buffers and session.
    std::unique_ptr<Ort::Session> session_;
    std::vector<float> in_;
    std::vector<Tensor> out_;
    std::vector<std::int64_t> inShape_;
    Ort::MemoryInfo mem_{nullptr};
    Ort::RunOptions runOpts_{nullptr};
    Ort::Value inValue_{nullptr};
    std::vector<Ort::Value> outValues_;
    std::unique_ptr<Ort::IoBinding> binding_;
    bool dynamicOut_ = false;

    cv::Size size_{448, 336};
    std::string inputName_;
    std::vector<std::string> outputNames_;
    std::vector<const char*> inPtr_, outPtr_;
    std::string describe_;
};

}  // namespace

std::unique_ptr<InferenceEngine> makeOrtEngine() { return std::make_unique<OrtEngine>(); }
bool ortAvailable() { return true; }

bool configureOrtRuntime(const OrtRuntimeOptions& options, std::string& info) {
    auto& st = state();
    std::lock_guard lk(st.m);
    if (st.env) {
        info = "onnxruntime already initialised (" + describeLocked(st) + ")";
        return false;
    }
    st.opt = options;
    st.opt.intraThreads = std::clamp(st.opt.intraThreads, 1, 16);
    std::erase_if(st.opt.workerCores, [](int c) { return !rt::cpuValid(c); });
    if (!st.opt.workerCores.empty())   // one worker per core that exists here (a smaller machine drops some)
        st.opt.intraThreads = std::min(st.opt.intraThreads, 1 + static_cast<int>(st.opt.workerCores.size()));
    st.global = st.opt.globalPool;
    try {
        // Created here, on the calling (normal-priority) thread, so the pool threads never inherit the idle
        // class of the model loader: an unprivileged thread cannot leave SCHED_IDLE again.
        envLocked(st);
    } catch (const std::exception& e) {
        st.env = nullptr;
        st.global = false;
        info = std::string("onnxruntime env failed: ") + e.what();
        return false;
    }
    info = describeLocked(st);
    return true;
}

std::string ortRuntimeInfo() {
    auto& st = state();
    std::lock_guard lk(st.m);
    return describeLocked(st);
}

bool ortSharedPool() {
    auto& st = state();
    std::lock_guard lk(st.m);
    return st.global && st.env != nullptr;
}

}  // namespace rc::ai
