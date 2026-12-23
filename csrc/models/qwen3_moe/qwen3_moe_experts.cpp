#include "qwen3_moe_experts.hpp"
#include "../../weights/weights.hpp"
#include "../models_registry.hpp"
#include <exception>

#include "../../config/model_config.hpp"
#include "../../global_state/global_state.hpp"
#include "../../layers/moe/ep/ep_config.hpp"
#include "ascend_quant_expert_layout.hpp"
#include "runtime/runtime.hpp"
#include <stdexcept>

#include <cstdlib>
#include <cstring>
#include <optional>
#include <vector>
#include <string>

namespace infinilm::models::qwen3_moe {

Qwen3MoeExperts::Qwen3MoeExperts(infinilm::runtime::Runtime &runtime, std::shared_ptr<config::ModelConfig> model_config,
                                 const engine::distributed::RankInfo &rank_info, const layers::moe::EPConfig &ep_config) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    try {

        const auto &dtype = model_config->get_dtype();
        const int tp_rank = rank_info.tp_rank;
        tp_size_ = rank_info.tp_size;

        num_experts_ = model_config->get<size_t>("num_experts");
        num_experts_per_tok_ = model_config->get<size_t>("num_experts_per_tok");
        hidden_size_ = model_config->get<size_t>("hidden_size");
        const size_t intermediate_size = model_config->get<size_t>("moe_intermediate_size");

        const bool ascend_ep = runtime.device().type() == infinilm::runtime::Device::Type::kAscend
                               && ep_config.backend != layers::moe::EPBackend::Disabled;
        if (ascend_ep) {
            const char *setting = std::getenv("INFINILM_ASCEND_EXPERT_SHARDS");
            ascend_layout_ = ascend_expert_layout(
                ep_config, num_experts_, intermediate_size, setting ? setting : "1");
            if (ascend_layout_.shards > 1 && dtype != infinilm::runtime::DataType::kBFloat16) {
                throw std::invalid_argument("Sharded Ascend experts require BF16");
            }
        }
        const auto placement = ascend_ep
                                   ? ascend_layout_.placement
                                   : layers::moe::make_expert_placement({}, num_experts_);
        const int shard_rank = ascend_ep ? static_cast<int>(ascend_layout_.shard_rank) : tp_rank;
        const int shard_count = ascend_ep ? static_cast<int>(ascend_layout_.shards) : tp_size_;
        ASSERT((num_experts_ > 0) && (num_experts_per_tok_ > 0) && (num_experts_per_tok_ <= num_experts_));
        ASSERT(intermediate_size % static_cast<size_t>(shard_count) == 0);
        intermediate_size_per_partition_ = intermediate_size / static_cast<size_t>(shard_count);

        quantized_ = model_config->get_quant_scheme() == infinilm::quantization::QuantScheme::COMPRESSED_TENSOR_W8A8I8
            && std::getenv("INFINILM_W8A8_EXPERTS_BF16") == nullptr;
        if (quantized_) {
            if (runtime.device().type() != infinilm::runtime::Device::Type::kAscend) {
                throw std::invalid_argument("Qwen3MoE W8A8 requires the Ascend backend");
            }
            if (ascend_ep) {
                throw std::invalid_argument("Qwen3MoE W8A8 requires --moe-ep-backend=disabled (TP expert sharding)");
            }
            std::string_view shard_setting = "8";
            if (const char *env = std::getenv("INFINILM_ASCEND_EXPERT_SHARDS")) {
                shard_setting = env;
            }
            const auto layout = ascend_quant_expert_layout(
                static_cast<size_t>(tp_rank), tp_size_, num_experts_, intermediate_size,
                shard_setting);
            local_expert_start_ = layout.placement.local_expert_start;
            local_expert_count_ = layout.placement.local_num_experts;
            expert_shard_rank_ = layout.shard_rank;
            expert_shards_ = layout.shards;
            intermediate_size_per_partition_ = intermediate_size / expert_shards_;
            const size_t experts_count = local_expert_count_;
            const size_t hidden = hidden_size_;
            const size_t local_i = intermediate_size_per_partition_;
            q_w13_bank_ = infinilm::weights::Weight(
                runtime, {experts_count, hidden, 2 * local_i}, infinilm::runtime::DataType::kInt8);
            this->bind_derived_weight("q_w13_bank", q_w13_bank_);
            q_w13_scale_bank_ = infinilm::weights::Weight(
                runtime, {experts_count, 2 * local_i}, infinilm::runtime::DataType::kBFloat16);
            this->bind_derived_weight("q_w13_scale_bank", q_w13_scale_bank_);
            q_w2_bank_ = infinilm::weights::Weight(
                runtime, {experts_count, local_i, hidden}, infinilm::runtime::DataType::kInt8);
            this->bind_derived_weight("q_w2_bank", q_w2_bank_);
            q_w2_scale_bank_ = infinilm::weights::Weight(
                runtime, {experts_count, hidden}, infinilm::runtime::DataType::kBFloat16);
            this->bind_derived_weight("q_w2_scale_bank", q_w2_scale_bank_);

            auto w13_tensor = static_cast<infinilm::runtime::Tensor>(q_w13_bank_);
            auto w13_scale_tensor = static_cast<infinilm::runtime::Tensor>(q_w13_scale_bank_);
            auto w2_tensor = static_cast<infinilm::runtime::Tensor>(q_w2_bank_);
            auto w2_scale_tensor = static_cast<infinilm::runtime::Tensor>(q_w2_scale_bank_);
            for (size_t expert = 0; expert < experts_count; ++expert) {
                auto w13_expert = w13_tensor->narrow({{0, expert, 1}})->squeeze(0);
                auto gate_view = w13_expert->narrow({{1, 0, local_i}})->permute({1, 0});
                auto up_view = w13_expert->narrow({{1, local_i, local_i}})->permute({1, 0});
                auto scale_expert = w13_scale_tensor->narrow({{0, expert, 1}})->squeeze(0);
                auto gate_scale_view = scale_expert->narrow({{0, 0, local_i}})->view({local_i, 1});
                auto up_scale_view = scale_expert->narrow({{0, local_i, local_i}})->view({local_i, 1});
                auto w2_expert = w2_tensor->narrow({{0, expert, 1}})->squeeze(0);
                auto down_view = w2_expert->permute({1, 0});
                auto w2_scale_expert = w2_scale_tensor->narrow({{0, expert, 1}})->squeeze(0);
                auto down_scale_view = w2_scale_expert->view({hidden, 1});

                const std::string prefix = std::to_string(local_expert_start_ + expert) + ".";
                this->bind_weight(prefix + "gate_proj.weight",
                    infinilm::weights::Weight(gate_view, 0, expert_shard_rank_, expert_shards_));
                this->bind_weight(prefix + "gate_proj.weight_scale",
                    infinilm::weights::Weight(gate_scale_view, 0, expert_shard_rank_, expert_shards_));
                this->bind_weight(prefix + "up_proj.weight",
                    infinilm::weights::Weight(up_view, 0, expert_shard_rank_, expert_shards_));
                this->bind_weight(prefix + "up_proj.weight_scale",
                    infinilm::weights::Weight(up_scale_view, 0, expert_shard_rank_, expert_shards_));
                this->bind_weight(prefix + "down_proj.weight",
                    infinilm::weights::Weight(down_view, 1, expert_shard_rank_, expert_shards_));
                this->bind_weight(prefix + "down_proj.weight_scale",
                    infinilm::weights::Weight(down_scale_view, -1, 0, 1));
            }
            if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
                runtime.syncStream();
            }
            return;
        }

        w1_ = infinilm::weights::Weight(runtime, {placement.local_num_experts, 2 * intermediate_size_per_partition_, hidden_size_}, dtype);
        this->bind_derived_weight("w1", w1_);
        if (ascend_layout_.shards >= 4) {
            // Keep output channels contiguous for the narrow down projection.
            auto packed = infinilm::runtime::Tensor::empty_parameter(
                runtime, {placement.local_num_experts, intermediate_size_per_partition_, hidden_size_}, dtype);
            w2_ = infinilm::weights::Weight(packed->permute({0, 2, 1}));
        } else {
            w2_ = infinilm::weights::Weight(runtime, {placement.local_num_experts, hidden_size_, intermediate_size_per_partition_}, dtype);
        }
        this->bind_derived_weight("w2", w2_);

        for (size_t expert = 0; expert < placement.local_num_experts; ++expert) {
            auto gate_weight = w1_
                                   ->narrow({{0, expert, 1}, {1, 0, intermediate_size_per_partition_}})
                                   ->squeeze(0);
            auto up_weight = w1_
                                 ->narrow({{0, expert, 1}, {1, intermediate_size_per_partition_, intermediate_size_per_partition_}})
                                 ->squeeze(0);
            auto down_weight = w2_
                                   ->narrow({{0, expert, 1}})
                                   ->squeeze(0);

            const std::string prefix = std::to_string(placement.local_expert_start + expert) + ".";
            this->bind_weight(
                prefix + "gate_proj.weight",
                infinilm::weights::Weight(gate_weight, 0, shard_rank, shard_count));
            this->bind_weight(
                prefix + "up_proj.weight",
                infinilm::weights::Weight(up_weight, 0, shard_rank, shard_count));
            this->bind_weight(
                prefix + "down_proj.weight",
                infinilm::weights::Weight(down_weight, 1, shard_rank, shard_count));
        }
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            try {
                runtime.syncStream();
            } catch (...) { std::terminate(); }
        }
        throw;
    }
}

namespace {
void permute_experts_weight_to_nz_inplace(infinilm::runtime::Runtime &runtime,
                                          const infinilm::runtime::Tensor &tensor) {
    const size_t experts = tensor->size(0);
    const size_t k = tensor->size(1);
    const size_t n = tensor->size(2);
    if (k % 16 != 0 || n % 32 != 0) {
        throw std::invalid_argument("Qwen3MoE W8A8 expert NZ weight requires K%16==0 and N%32==0");
    }
    const size_t nbytes = tensor->nbytes();
    std::vector<int8_t> host_src(nbytes);
    std::vector<int8_t> host_dst(nbytes);
    runtime.memcpyD2H(host_src.data(), tensor->data(), nbytes);
    const size_t k1 = k / 16;
    const size_t n1 = n / 32;
    const int8_t *src = host_src.data();
    int8_t *dst = host_dst.data();
    for (size_t e = 0; e < experts; ++e) {
        const int8_t *e_src = src + e * k * n;
        int8_t *e_dst = dst + e * k * n;
        for (size_t nb = 0; nb < n1; ++nb) {
            for (size_t kb = 0; kb < k1; ++kb) {
                int8_t *out = e_dst + (nb * k1 + kb) * 16 * 32;
                const int8_t *in_base = e_src + kb * 16 * n + nb * 32;
                for (size_t k0 = 0; k0 < 16; ++k0) {
                    std::memcpy(out + k0 * 32, in_base + k0 * n, 32);
                }
            }
        }
    }
    runtime.memcpyH2D(const_cast<void *>(static_cast<const void *>(tensor->data())), host_dst.data(), nbytes, false);
    runtime.syncStream();
}

infinilm::runtime::Tensor make_experts_nz_view(const infinilm::runtime::Tensor &tensor) {
    const size_t experts = tensor->size(0);
    const size_t k = tensor->size(1);
    const size_t n = tensor->size(2);
    if (k % 16 != 0 || n % 32 != 0) {
        throw std::invalid_argument("Qwen3MoE W8A8 expert NZ view requires K%16==0 and N%32==0");
    }
    return infinilm::runtime::Tensor::from_blob(
        const_cast<void *>(static_cast<const void *>(tensor->data())),
        {experts, n / 32, k / 16, 16, 32},
        tensor->dtype(), tensor->device());
}
} // namespace

void Qwen3MoeExperts::process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool pre_transpose) {
    (void)pre_transpose;
    if (!quantized_) {
        return;
    }
    const char *nz_env = std::getenv("INFINILM_W8A8_EXPERTS_NZ");
    if (nz_env != nullptr && std::string(nz_env) == "0") {
        return;
    }
    runtime.assertOwnerThread();
    // Drop per-expert loading views before changing layout metadata.
    for (auto it = local_weights_.begin(); it != local_weights_.end();) {
        const std::string &key = it->first;
        if (key.size() >= 17 && (key.compare(key.size() - 17, 17, ".gate_proj.weight") == 0 ||
                                 key.compare(key.size() - 15, 15, ".up_proj.weight") == 0 ||
                                 key.compare(key.size() - 17, 17, ".down_proj.weight") == 0)) {
            it = local_weights_.erase(it);
        } else {
            ++it;
        }
    }
    auto w13 = static_cast<infinilm::runtime::Tensor>(q_w13_bank_);
    auto w2 = static_cast<infinilm::runtime::Tensor>(q_w2_bank_);
    permute_experts_weight_to_nz_inplace(runtime, w13);
    permute_experts_weight_to_nz_inplace(runtime, w2);
    q_w13_nz_view_ = make_experts_nz_view(w13);
    q_w2_nz_view_ = make_experts_nz_view(w2);
}

infinilm::layers::moe::MoeWeights Qwen3MoeExperts::moe_weights(infinilm::runtime::Runtime &runtime) const {
    runtime.assertOwnerThread();
    if (quantized_) {
        throw std::logic_error("Qwen3MoE W8A8 weights must be consumed via quant_weights()");
    }
    if (w1_->device() != runtime.device() || w2_->device() != runtime.device()) {
        throw std::invalid_argument("Legacy MoE packed weights device mismatch");
    }
    return {static_cast<infinilm::runtime::Tensor>(w1_), static_cast<infinilm::runtime::Tensor>(w2_)};
}

Qwen3MoeExperts::QuantWeights Qwen3MoeExperts::quant_weights(infinilm::runtime::Runtime &runtime) const {
    runtime.assertOwnerThread();
    if (!quantized_) {
        throw std::logic_error("Qwen3MoE experts are not W8A8 quantized");
    }
    if (q_w13_bank_->device() != runtime.device() || q_w2_bank_->device() != runtime.device()
        || q_w13_scale_bank_->device() != runtime.device() || q_w2_scale_bank_->device() != runtime.device()) {
        throw std::invalid_argument("Qwen3MoE quantized expert bank device mismatch");
    }
    return {
        q_w13_nz_view_ ? q_w13_nz_view_ : static_cast<infinilm::runtime::Tensor>(q_w13_bank_),
        static_cast<infinilm::runtime::Tensor>(q_w13_scale_bank_),
        q_w2_nz_view_ ? q_w2_nz_view_ : static_cast<infinilm::runtime::Tensor>(q_w2_bank_),
        static_cast<infinilm::runtime::Tensor>(q_w2_scale_bank_),
        intermediate_size_per_partition_,
    };
}

} // namespace infinilm::models::qwen3_moe
