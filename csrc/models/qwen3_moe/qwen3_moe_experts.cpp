#include "qwen3_moe_experts.hpp"
#include "../../weights/weights.hpp"
#include "../models_registry.hpp"
#include <exception>

#include "../../config/model_config.hpp"
#include "../../global_state/global_state.hpp"
#include "../../layers/moe/ep/ep_config.hpp"
#include "runtime/runtime.hpp"
#include <stdexcept>

#include <optional>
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

        ASSERT((num_experts_ > 0) && (num_experts_per_tok_ > 0) && (num_experts_per_tok_ <= num_experts_));
        ASSERT(intermediate_size % static_cast<size_t>(tp_size_) == 0);
        intermediate_size_per_partition_ = intermediate_size / static_cast<size_t>(tp_size_);

        // W8A8 (int8 weight + per-token dynamic activation): non-grouped expert banks
        if (model_config->get_quant_scheme() == infinilm::quantization::QuantScheme::COMPRESSED_TENSOR_W8A8I8) {
            quantized_ = true;
            const int64_t E = static_cast<int64_t>(num_experts_);
            const int64_t Il = static_cast<int64_t>(intermediate_size);
            const int64_t Hh = static_cast<int64_t>(hidden_size_);
            const auto i8 = infinilm::runtime::DataType::kInt8;
            const auto f32 = infinilm::runtime::DataType::kFloat32;
            qw1_ = infinilm::weights::Weight(runtime, {E, Il, Hh}, i8, 1, tp_rank, tp_size_);
            this->bind_weight("w1_bank", qw1_);
            qw1s_ = infinilm::weights::Weight(runtime, {E, Il, 1}, f32, 1, tp_rank, tp_size_);
            this->bind_weight("w1_scale_bank", qw1s_);
            qw3_ = infinilm::weights::Weight(runtime, {E, Il, Hh}, i8, 1, tp_rank, tp_size_);
            this->bind_weight("w3_bank", qw3_);
            qw3s_ = infinilm::weights::Weight(runtime, {E, Il, 1}, f32, 1, tp_rank, tp_size_);
            this->bind_weight("w3_scale_bank", qw3s_);
            qw2_ = infinilm::weights::Weight(runtime, {E, Hh, Il}, i8, 2, tp_rank, tp_size_);
            this->bind_weight("w2_bank", qw2_);
            qw2s_ = infinilm::weights::Weight(runtime, {E, Hh, 1}, f32);
            this->bind_weight("w2_scale_bank", qw2s_);
            if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
                runtime.syncStream();
            }
            return;
        }

        w1_ = infinilm::weights::Weight(runtime, {num_experts_, 2 * intermediate_size_per_partition_, hidden_size_}, dtype);
        this->bind_derived_weight("w1", w1_);
        w2_ = infinilm::weights::Weight(runtime, {num_experts_, hidden_size_, intermediate_size_per_partition_}, dtype);
        this->bind_derived_weight("w2", w2_);

        for (size_t expert = 0; expert < num_experts_; ++expert) {
            auto gate_weight = w1_
                                   ->narrow({{0, expert, 1}, {1, 0, intermediate_size_per_partition_}})
                                   ->squeeze(0);
            auto up_weight = w1_
                                 ->narrow({{0, expert, 1}, {1, intermediate_size_per_partition_, intermediate_size_per_partition_}})
                                 ->squeeze(0);
            auto down_weight = w2_
                                   ->narrow({{0, expert, 1}})
                                   ->squeeze(0);

            const std::string prefix = std::to_string(expert) + ".";
            this->bind_weight(
                prefix + "gate_proj.weight",
                infinilm::weights::Weight(gate_weight, 0, tp_rank, tp_size_));
            this->bind_weight(
                prefix + "up_proj.weight",
                infinilm::weights::Weight(up_weight, 0, tp_rank, tp_size_));
            this->bind_weight(
                prefix + "down_proj.weight",
                infinilm::weights::Weight(down_weight, 1, tp_rank, tp_size_));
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

infinilm::layers::moe::MoeWeights Qwen3MoeExperts::moe_weights(infinilm::runtime::Runtime &runtime) const {
    runtime.assertOwnerThread();
    if (quantized_) {
        if (!qw1_ || !qw3_ || !qw2_ || !qw1s_ || !qw3s_ || !qw2s_) {
            throw std::invalid_argument("Qwen3MoE quantized expert banks are missing");
        }
        infinilm::layers::moe::MoeWeights w{};
        w.quant_w1 = static_cast<infinilm::runtime::Tensor>(qw1_);
        w.quant_w1_scale = static_cast<infinilm::runtime::Tensor>(qw1s_);
        w.quant_w3 = static_cast<infinilm::runtime::Tensor>(qw3_);
        w.quant_w3_scale = static_cast<infinilm::runtime::Tensor>(qw3s_);
        w.quant_w2 = static_cast<infinilm::runtime::Tensor>(qw2_);
        w.quant_w2_scale = static_cast<infinilm::runtime::Tensor>(qw2s_);
        return w;
    }
    if (w1_->device() != runtime.device() || w2_->device() != runtime.device()) {
        throw std::invalid_argument("Legacy MoE packed weights device mismatch");
    }
    return {static_cast<infinilm::runtime::Tensor>(w1_), static_cast<infinilm::runtime::Tensor>(w2_)};
}

} // namespace infinilm::models::qwen3_moe
