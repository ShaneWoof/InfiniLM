#include "rmsnorm.hpp"
#include "../../execution/submit.hpp"
#include "../../weights/weights.hpp"
#include "checks.hpp"
#include "runtime/runtime.hpp"
#include <cmath>
#include <exception>
#include <stdexcept>

namespace infinilm::layers {
using infinilm::runtime::DataType;
using infinilm::runtime::Device;
using infinilm::runtime::Runtime;
using infinilm::runtime::Shape;
using infinilm::runtime::Size;
using infinilm::runtime::Tensor;

RMSNorm::RMSNorm(Runtime &runtime, size_t normalized_shape, double eps, const DataType &dtype)
    : normalized_shape_(normalized_shape), eps_(eps), dtype_(dtype) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("RMSNorm construction requires eager Runtime");
    }
    if (!normalized_shape || !std::isfinite(eps) || eps <= 0) {
        throw std::invalid_argument("Invalid explicit RMSNorm construction geometry");
    }
    device_ = runtime.device();
    try {
        weight_ = infinilm::weights::Weight(runtime, {normalized_shape}, dtype_);
        this->bind_weight("weight", weight_);
    } catch (...) {
        const auto failure = std::current_exception();
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        std::rethrow_exception(failure);
    }
}

Tensor RMSNorm::forward(Runtime &runtime, const Tensor &x) const {
    const Tensor weight = weight_.tensor();
    const float epsilon = static_cast<float>(eps_);
    auto y = Tensor::empty(runtime, x->shape(), x->dtype());
    infinilm::execution::submit<infini::ops::RmsNorm>(runtime,
                                                      infini::ops::RmsNorm::DefaultConfig(runtime.device().type()), x, weight, epsilon, y);
    INFINILM_TRACE_OP(RMSNorm, y);
    return y;
}

void RMSNorm::forward_inplace(Runtime &runtime, Tensor &x, Tensor &residual) const {
    if (!residual) {
        residual = x;
        x = forward(runtime, x);
    } else {
        if (device_.type() == Device::Type::kCpu
            || device_.type() == Device::Type::kNvidia
            || device_.type() == Device::Type::kIluvatar
            || device_.type() == Device::Type::kMetax
            || device_.type() == Device::Type::kMoore
            || device_.type() == Device::Type::kCambricon
            || device_.type() == Device::Type::kHygon
            || device_.type() == Device::Type::kAscend) {
            const Tensor weight = weight_.tensor();
            const float epsilon = static_cast<float>(eps_);
            infinilm::layers::check_add_rms_norm(runtime, x, residual, x, residual, weight);
            const std::optional<Tensor> ops_weight{weight};
            infinilm::execution::submit<infini::ops::FusedAddRmsNorm>(runtime,
                                                                      infinilm::execution::implicit_config<infini::ops::FusedAddRmsNorm>(
                                                                          runtime.device().type()),
                                                                      x, residual, ops_weight, epsilon);
            INFINILM_TRACE_OP(AddRMSNorm, x);
        } else {
            const Tensor weight = weight_.tensor();
            const float epsilon = static_cast<float>(eps_);
            infinilm::execution::submit<infini::ops::Add>(runtime,
                                                          infini::ops::Add::DefaultConfig(runtime.device().type()), x, residual, residual);
            INFINILM_TRACE_OP(Add, residual);
            infinilm::execution::submit<infini::ops::RmsNorm>(runtime,
                                                              infini::ops::RmsNorm::DefaultConfig(runtime.device().type()), residual, weight, epsilon, x);
            INFINILM_TRACE_OP(RMSNorm, x);
        }
    }
}

void RMSNorm::forward_inplace_quant(Runtime &runtime, Tensor &x, Tensor &residual,
                                   const Tensor &packed, const Tensor &scale) const {
    runtime.assertOwnerThread();
    if (!residual) {
        throw std::logic_error("fused add+RMSNorm+quant requires an existing residual");
    }
    if (runtime.device() != device_ || x->device() != device_ ||
        residual->device() != device_ || packed->device() != device_ ||
        scale->device() != device_) {
        throw std::invalid_argument("RMSNorm fused quantization devices differ");
    }
    if (x->ndim() == 0 || x->size(x->ndim() - 1) != normalized_shape_ ||
        residual->numel() != x->numel()) {
        throw std::invalid_argument("RMSNorm fused quantization geometry differs");
    }
    const size_t cols = normalized_shape_;
    const size_t rows = x->numel() / cols;
    const Tensor weight = weight_.tensor();
    auto x_flat = x->is_contiguous() ? x->view({rows, cols}) : x->contiguous(runtime)->view({rows, cols});
    auto residual_flat = residual->is_contiguous()
                             ? residual->view({rows, cols})
                             : residual->contiguous(runtime)->view({rows, cols});
    if (packed->ndim() != 2 || packed->size(0) != rows || packed->size(1) != cols ||
        scale->ndim() != 2 || scale->size(0) != rows || scale->size(1) != 1) {
        throw std::invalid_argument("RMSNorm fused quantization output geometry differs");
    }
    auto x_out = Tensor::empty(runtime, x->shape(), x->dtype());
    auto x_out_flat = x_out->view({rows, cols});
    infinilm::execution::submit<infini::ops::AddRmsNormDynamicQuant>(
        runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
        infini::ops::AddRmsNormDynamicQuant::DefaultConfig(runtime.device().type()),
        x_flat, residual_flat, weight, packed, x_out_flat, scale, eps_);
    INFINILM_TRACE_OP(AddRmsNormDynamicQuant, x_out);
    residual = x_out;
}

std::string RMSNorm::extra_repr() const {
    return "RMSNorm(normalized_shape=" + std::to_string(normalized_shape_) + ", eps=" + std::to_string(eps_) + ", dtype=" + std::to_string(static_cast<int>(dtype_)) + ")";
}

} // namespace infinilm::layers
