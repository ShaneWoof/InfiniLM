#include "mlp.hpp"
#include "../../global_state/global_state.hpp"
#include "../../weights/weights.hpp"
#include "../moe/ep/ep_config.hpp"
#include "fused_activation.hpp"
#include "runtime/runtime.hpp"
#include <exception>
#include <limits>
#include <unordered_map>

namespace infinilm::layers::mlp {

MLP::MLP(infinilm::runtime::Runtime &runtime, std::shared_ptr<config::ModelConfig> model_config,
         size_t layer_idx, const engine::distributed::RankInfo &rank_info,
         backends::AttentionBackend attention_backend, const layers::moe::EPConfig &ep_config) {
    (void)layer_idx;
    (void)attention_backend;
    (void)ep_config; // MLP does not consume EP resources.
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("MLP construction requires eager Runtime");
    }
    if (!model_config || rank_info.device != runtime.device() || rank_info.tp_size <= 0
        || rank_info.tp_rank < 0 || rank_info.tp_rank >= rank_info.tp_size
        || (rank_info.tp_size > 1 && !rank_info.comm)) {
        throw std::invalid_argument("Invalid explicit MLP construction resources");
    }
    if (model_config->get<int64_t>("hidden_size") <= 0 || model_config->get<int64_t>("intermediate_size") <= 0) {
        throw std::invalid_argument("Explicit MLP requires positive dimensions");
    }
    hidden_size_ = model_config->get<size_t>("hidden_size");
    intermediate_size_ = model_config->get<size_t>("intermediate_size");
    const auto dtype = model_config->get_dtype();
    const size_t bytes = infinilm::runtime::dsize(dtype), limit = std::numeric_limits<size_t>::max();
    if (intermediate_size_ % static_cast<size_t>(rank_info.tp_size) != 0 || intermediate_size_ > limit / 2
        || hidden_size_ > limit / (2 * intermediate_size_)
        || 2 * intermediate_size_ * hidden_size_ > limit / bytes) {
        throw std::length_error("Explicit MLP projection size or TP geometry is invalid");
    }
    use_bias_ = model_config->get_or<bool>("mlp_bias", false);
    auto quantization_method = model_config->get_quantization_method();
    try {
        auto register_fn = [this](const std::string &n, infinilm::weights::Weight p) { this->bind_weight(n, std::move(p)); };
        // Failed GateUp construction drains its own still-live BaseLinear parameters before returning an error.
        gate_up_proj_ = std::make_shared<layers::linear::GateUpParallelLinear>(
            runtime, hidden_size_, intermediate_size_, "gate_proj", "up_proj", register_fn,
            quantization_method, use_bias_, dtype, rank_info);
        down_proj_ = std::make_shared<layers::linear::RowParallelLinear>(
            runtime, intermediate_size_, hidden_size_, quantization_method,
            use_bias_, dtype, rank_info.tp_rank, rank_info.tp_size, rank_info.comm);
        // Keep the member owner alive if map insertion throws.
        this->bind_child("down_proj", down_proj_);
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

infinilm::runtime::Tensor MLP::forward(infinilm::runtime::Runtime &runtime,
                                       const infinilm::runtime::Tensor &hidden_states) const {
    auto hidden_states_mutable = hidden_states;
    // GateUpParallelLinear produces the packed [gate, up] layout expected here.
    auto gate_up = gate_up_proj_->forward(runtime, hidden_states_mutable);
    auto activation_shape = gate_up->shape();
    if (activation_shape.empty() || activation_shape.back() % 2 != 0) {
        throw std::runtime_error("SiluAndMul input last dim must be even.");
    }
    activation_shape.back() /= 2;
    auto intermediate = infinilm::runtime::Tensor::empty(runtime, activation_shape, gate_up->dtype());
    infinilm::layers::mlp::packed_activation_into(runtime, intermediate, gate_up);
    auto output = down_proj_->forward(runtime, intermediate);
    return output;
}
infinilm::runtime::Tensor MLP::forward_quantized(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &packed,
    const infinilm::runtime::Tensor &scale) const {
    auto gate_up_2d = gate_up_proj_->forward_quantized(runtime, packed, scale);
    if (gate_up_2d->ndim() != 2 || gate_up_2d->size(1) % 2 != 0) {
        throw std::runtime_error("SiluAndMul input last dim must be even.");
    }
    const auto rows = gate_up_2d->size(0);
    const auto cols = gate_up_2d->size(1) / 2;
    if (!use_bias_ && runtime.device().type() == infinilm::runtime::Device::Type::kAscend
        && rows <= 16 && cols % 16 == 0) {
        auto activation_packed = infinilm::runtime::Tensor::empty(
            runtime, {rows, cols}, infinilm::runtime::DataType::kInt8);
        auto activation_scale = infinilm::runtime::Tensor::empty(
            runtime, {rows, 1}, infinilm::runtime::DataType::kFloat32);
        struct SwigluCountsCacheEntry {
            int64_t value{0};
            infinilm::runtime::Tensor device;
        };
        static thread_local std::unordered_map<size_t, SwigluCountsCacheEntry> *swiglu_counts = nullptr;
        if (swiglu_counts == nullptr) {
            swiglu_counts = new std::unordered_map<size_t, SwigluCountsCacheEntry>();
        }
        auto it = swiglu_counts->find(rows);
        if (it == swiglu_counts->end()) {
            SwigluCountsCacheEntry entry;
            entry.value = static_cast<int64_t>(rows);
            entry.device = infinilm::runtime::Tensor::empty(
                runtime, {1}, infinilm::runtime::DataType::kInt64);
            runtime.memcpyH2D(entry.device->data(), &entry.value,
                              sizeof(entry.value), false);
            it = swiglu_counts->emplace(rows, std::move(entry)).first;
        }
        const auto &counts = it->second.device;
        infinilm::execution::submit<infini::ops::SwigluQuant>(
            runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
            infini::ops::SwigluQuant::DefaultConfig(runtime.device().type()),
            gate_up_2d, counts, activation_packed, activation_scale);
        INFINILM_TRACE_OP(SwigluQuant, activation_packed);
        auto output = down_proj_->forward_quantized(runtime, activation_packed, activation_scale);
        return output->view({1, output->size(0), output->size(1)});
    }
    auto gate_up = gate_up_2d->view({1, gate_up_2d->size(0), gate_up_2d->size(1)});
    auto activation_shape = gate_up->shape();
    activation_shape.back() /= 2;
    auto intermediate = infinilm::runtime::Tensor::empty(
        runtime, activation_shape, gate_up->dtype());
    infinilm::layers::mlp::packed_activation_into(runtime, intermediate, gate_up);
    auto output = down_proj_->forward(runtime, intermediate);
    return output;
}

} // namespace infinilm::layers::mlp
