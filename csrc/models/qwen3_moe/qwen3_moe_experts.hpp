#include "../models_registry.hpp"
#pragma once

#include "../../layers/moe/common/moe_types.hpp"
#include "ascend_expert_layout.hpp"

#include "../../weights/weights.hpp"
#include "runtime/tensor.hpp"

#include <cstddef>
#include <memory>

namespace infinilm::config {
class ModelConfig;
}

namespace infinilm::models::qwen3_moe {

class Qwen3MoeExperts : public infinilm::weights::ModelWeights {
public:
    Qwen3MoeExperts(infinilm::runtime::Runtime &, std::shared_ptr<config::ModelConfig>,
                    const engine::distributed::RankInfo &, const layers::moe::EPConfig &);

    infinilm::layers::moe::MoeWeights moe_weights(infinilm::runtime::Runtime &runtime) const;

    void process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool pre_transpose) override;

    struct QuantWeights {
        infinilm::runtime::Tensor w13_bank;
        infinilm::runtime::Tensor w13_scale_bank;
        infinilm::runtime::Tensor w2_bank;
        infinilm::runtime::Tensor w2_scale_bank;
        size_t intermediate_size_per_partition{0};
    };
    bool is_quantized() const { return quantized_; }
    QuantWeights quant_weights(infinilm::runtime::Runtime &runtime) const;
    const AscendExpertLayout &ascend_layout() const { return ascend_layout_; }
    size_t local_expert_start() const { return local_expert_start_; }
    size_t local_expert_count() const { return local_expert_count_; }
    size_t expert_shards() const { return expert_shards_; }

protected:
    infinilm::weights::Weight w1_;
    infinilm::weights::Weight w2_;
    infinilm::weights::Weight q_w13_bank_;
    infinilm::weights::Weight q_w13_scale_bank_;
    infinilm::weights::Weight q_w2_bank_;
    infinilm::weights::Weight q_w2_scale_bank_;
    infinilm::runtime::Tensor q_w13_nz_view_;
    infinilm::runtime::Tensor q_w2_nz_view_;
    AscendExpertLayout ascend_layout_{};
    bool quantized_{false};
    size_t local_expert_start_{0};
    size_t local_expert_count_{0};
    size_t expert_shard_rank_{0};
    size_t expert_shards_{1};

    size_t num_experts_per_tok_{0};
    size_t num_experts_{0};
    size_t hidden_size_{0};
    size_t intermediate_size_per_partition_{0};
    int tp_size_{1};
};

} // namespace infinilm::models::qwen3_moe
