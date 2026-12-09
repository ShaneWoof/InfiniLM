#include "../models_registry.hpp"
#pragma once

#include "../../layers/moe/common/moe_types.hpp"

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

protected:
    infinilm::weights::Weight w1_;
    infinilm::weights::Weight w2_;

    // W8A8 expert banks (int8 weight + per-channel scale); TP split is done at load time.
    infinilm::weights::Weight qw1_;      // int8 [E, I, H]  (gate)
    infinilm::weights::Weight qw1s_;     // fp32 [E, I, 1]
    infinilm::weights::Weight qw3_;      // int8 [E, I, H]  (up)
    infinilm::weights::Weight qw3s_;     // fp32 [E, I, 1]
    infinilm::weights::Weight qw2_;      // int8 [E, H, I]  (down)
    infinilm::weights::Weight qw2s_;     // fp32 [E, H, 1]
    bool quantized_{false};

    size_t num_experts_per_tok_{0};
    size_t num_experts_{0};
    size_t hidden_size_{0};
    size_t intermediate_size_per_partition_{0};
    int tp_size_{1};
};

} // namespace infinilm::models::qwen3_moe
