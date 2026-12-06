// ONNX Runtime CPU backend. Compiled only when RC_WITH_ORT is ON.
#include "InferenceEngine.h"

#include <onnxruntime_cxx_api.h>

namespace rc::ai {
namespace {

class OrtEngine : public InferenceEngine {
public:
    bool load(const ModelSpec& spec, std::string& error) override {
        try {
            Ort::SessionOptions opts;
            opts.SetIntraOpNumThreads(spec.intraThreads > 0 ? spec.intraThreads : 2);
            opts.SetInterOpNumThreads(spec.interThreads > 0 ? spec.interThreads : 1);
            if (!spec.allowSpinning) {
                opts.AddConfigEntry("session.intra_op.allow_spinning", "0");
                opts.AddConfigEntry("session.inter_op.allow_spinning", "0");
            }
            opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            std::string provider = "CPU";
            if (spec.provider == "xnnpack") {
                try {
                    // XNNPACK runs its own thread pool; ORT recommends intra_op=1 for the session itself.
                    opts.AppendExecutionProvider("XNNPACK",
                        {{"intra_op_num_threads", std::to_string(spec.intraThreads > 0 ? spec.intraThreads : 2)}});
                    opts.SetIntraOpNumThreads(1);
                    provider = "XNNPACK";
                } catch (const std::exception& e) {
                    provider = std::string("CPU (xnnpack unavailable: ") + e.what() + ")";
                }
            }
            session_ = std::make_unique<Ort::Session>(env_, spec.path.c_str(), opts);

            Ort::AllocatorWithDefaultOptions alloc;
            if (session_->GetInputCount() != 1) {
                error = "expected 1 input, model has " + std::to_string(session_->GetInputCount());
                session_.reset();
                return false;
            }
            inputName_ = session_->GetInputNameAllocated(0, alloc).get();
            const auto shape = session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
            size_ = cv::Size(spec.inputWidth, spec.inputHeight);
            if (spec.inputFromModel && shape.size() == 4 && shape[2] > 0 && shape[3] > 0)
                size_ = cv::Size(static_cast<int>(shape[3]), static_cast<int>(shape[2]));
            outputNames_.clear();
            for (std::size_t i = 0; i < session_->GetOutputCount(); ++i)
                outputNames_.push_back(session_->GetOutputNameAllocated(i, alloc).get());
            inPtr_ = {inputName_.c_str()};
            outPtr_.clear();
            for (const auto& n : outputNames_) outPtr_.push_back(n.c_str());
            describe_ = "onnxruntime " + std::string(Ort::GetVersionString()) + " " + provider + " x" +
                        std::to_string(spec.intraThreads) + " input " + inputName_ + " " +
                        std::to_string(size_.width) + "x" + std::to_string(size_.height);
            return true;
        } catch (const std::exception& e) {
            error = e.what();
            session_.reset();
            return false;
        }
    }

    cv::Size inputSize() const override { return size_; }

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

    std::string describe() const override { return describe_; }

private:
    Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "rc_car_v2"};
    std::unique_ptr<Ort::Session> session_;
    cv::Size size_{448, 336};
    std::string inputName_;
    std::vector<std::string> outputNames_;
    std::vector<const char*> inPtr_, outPtr_;
    std::string describe_;
};

}  // namespace

std::unique_ptr<InferenceEngine> makeOrtEngine() { return std::make_unique<OrtEngine>(); }
bool ortAvailable() { return true; }

}  // namespace rc::ai
