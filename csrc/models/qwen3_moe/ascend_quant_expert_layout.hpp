#pragma once

#include "../../layers/moe/ep/ep_config.hpp"

#include <stdexcept>
#include <string_view>

namespace infinilm::models::qwen3_moe {

struct AscendQuantExpertLayout {
    layers::moe::ExpertPlacement placement;
    size_t shard_rank{0};
    size_t shards{1};
};

// W8A8 Ascend expert layout: adjacent ranks own the same experts and disjoint
// intermediate channels. shards=8 matches the original TP8 TP-expert layout;
// shards=4/2/1 assigns fewer experts with wider per-rank intermediate slices.
inline AscendQuantExpertLayout ascend_quant_expert_layout(
    size_t tp_rank, size_t tp_size, size_t experts, size_t intermediate,
    std::string_view setting) {
    if (setting != "1" && setting != "2" && setting != "4" && setting != "8") {
        throw std::invalid_argument("INFINILM_ASCEND_EXPERT_SHARDS must be 1, 2, 4 or 8");
    }
    const size_t shards = static_cast<size_t>(setting.front() - '0');
    if (tp_size == 0 || tp_rank >= tp_size || tp_size % shards != 0 ||
        experts % (tp_size / shards) != 0 || intermediate == 0 ||
        intermediate % shards != 0) {
        throw std::invalid_argument("Invalid Ascend W8A8 expert sharding geometry");
    }
    layers::moe::EPConfig ep;
    ep.backend = layers::moe::EPBackend::LocalAllReduce;
    ep.ep_size = tp_size / shards;
    ep.ep_rank = tp_rank / shards;
    auto placement = layers::moe::make_expert_placement(ep, experts);
    return {placement, tp_rank % shards, shards};
}

}  // namespace infinilm::models::qwen3_moe
