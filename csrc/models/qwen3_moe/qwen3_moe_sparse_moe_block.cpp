#include "qwen3_moe_sparse_moe_block.hpp"
#include "../models_registry.hpp"

#include "../../engine/distributed/communication_group.hpp"
#include "../../execution/submit.hpp"
#include "../../layers/mlp/fused_activation.hpp"
#include <base/cast.h>
#include <base/deepseek_v4_moe_grouped_matmul.h>
#include <base/deepseek_v4_moe_init_routing_quant.h>
#include <base/deepseek_v4_moe_token_unpermute.h>
#include <base/fill.h>
#include <base/moe_distribute_combine.h>
#include <base/moe_distribute_dispatch.h>
#include <base/moe_grouped_matmul.h>
#include <base/moe_init_routing.h>
#include <base/moe_local_combine.h>
#include <base/moe_local_dispatch.h>
#include <base/moe_local_dispatch_quant.h>
#include <base/deepseek_v4_moe_token_unpermute.h>
#include <base/per_channel_quant_i8.h>
#include <base/swiglu_quant.h>
#include <hccl_comm_name.h>
#include <algorithm>
#include <cstdlib>

#include "../../layers/moe/ep/ep_config.hpp"
#include "runtime/runtime.hpp"
#include <exception>
#include <stdexcept>
#include <string>

namespace infinilm::models::qwen3_moe {

Qwen3MoeSparseMoeBlock::Qwen3MoeSparseMoeBlock(infinilm::runtime::Runtime &runtime,
                                               std::shared_ptr<config::ModelConfig> model_config, size_t layer_idx,
                                               const engine::distributed::RankInfo &rank_info, backends::AttentionBackend attention_backend,
                                               const layers::moe::EPConfig &ep_config) {
    (void)attention_backend;
    models::validate_runtime_construction(model_config, runtime, rank_info);
    try {
        gate_ = this->bind_child("gate", std::make_shared<Qwen3MoeTopKRouter>(runtime, model_config, rank_info, ep_config));
        experts_ = this->bind_child("experts", std::make_shared<Qwen3MoeExperts>(runtime, model_config, rank_info, ep_config));
        const bool is_w8a8 = model_config->get_quant_scheme()
                == infinilm::quantization::QuantScheme::COMPRESSED_TENSOR_W8A8I8
            && std::getenv("INFINILM_W8A8_EXPERTS_BF16") == nullptr;
        if (is_w8a8) {
            if (runtime.device().type() != infinilm::runtime::Device::Type::kAscend) {
                throw std::invalid_argument("Qwen3MoE W8A8 requires the Ascend backend");
            }
            if (ep_config.backend != layers::moe::EPBackend::Disabled) {
                throw std::invalid_argument("Qwen3MoE W8A8 requires --moe-ep-backend=disabled");
            }
            quantized_ = true;
            tp_size_ = static_cast<size_t>(rank_info.tp_size);
            tp_comm_ = rank_info.comm;
            expert_count_ = model_config->get<int64_t>("num_experts");
            top_k_ = model_config->get<size_t>("num_experts_per_tok");
            local_expert_start_ = experts_->local_expert_start();
            local_expert_count_ = experts_->local_expert_count();
            w8a8_local_moe_ = true;
            if (const char *local_env = std::getenv("INFINILM_W8A8_LOCAL_MOE")) {
                w8a8_local_moe_ = std::string(local_env) != "0";
            }
        } else if (runtime.device().type() == infinilm::runtime::Device::Type::kAscend
            && ep_config.backend != layers::moe::EPBackend::Disabled) {
            ep_size_ = ep_config.ep_size;
            ep_rank_ = ep_config.ep_rank;
            expert_count_ = model_config->get<int64_t>("num_experts");
            top_k_ = model_config->get<size_t>("num_experts_per_tok");
            if (ep_size_ <= 1 || ep_size_ != rank_info.tp_size || ep_rank_ != rank_info.tp_rank
                || expert_count_ % ep_size_ != 0 || !rank_info.comm) {
                throw std::invalid_argument("Ascend Qwen3 MoE requires equal, intra-node TP and EP groups");
            }
            ascend_comm_ = rank_info.comm;
            char group[128]{};
            if (infinicclGetHcclCommName(ascend_comm_, group, sizeof(group)) != infinicclSuccess) {
                throw std::runtime_error("Cannot query the Ascend MoE HCCL group name");
            }
            ascend_group_ = group;
        } else if (runtime.device().type() == infinilm::runtime::Device::Type::kAscend
            && ep_config.backend == layers::moe::EPBackend::Disabled) {
            tp_size_ = static_cast<size_t>(rank_info.tp_size);
            tp_comm_ = rank_info.comm;
            tp_ascend_ = true;
            expert_count_ = model_config->get<int64_t>("num_experts");
            top_k_ = model_config->get<size_t>("num_experts_per_tok");
        } else {
            fused_moe_ = this->bind_child("fused_moe", std::make_shared<layers::moe::FusedMoE>(runtime, model_config, rank_info, ep_config, layer_idx));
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

infinilm::runtime::Tensor Qwen3MoeSparseMoeBlock::forward(
    infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &hidden_states) const {
    if (quantized_) {
        return forward_quantized_ascend(runtime, hidden_states);
    }
    if (tp_ascend_) {
        return forward_bf16_tp_ascend(runtime, hidden_states);
    }
    gate_->validate_runtime(runtime, hidden_states, !ascend_group_.empty());
    if (!ascend_group_.empty()) {
        return forward_ascend(runtime, hidden_states);
    }
    const auto weights = experts_->moe_weights(runtime);
    ASSERT(hidden_states->ndim() == 3);
    const auto shape = hidden_states->shape();
    infinilm::runtime::Tensor flattened, routing_weights, selected_experts, borrowed, independent, result;
    infinilm::layers::moe::TopKOutput topk;
    try {
        flattened = hidden_states->view({shape[0] * shape[1], shape[2]});
        std::tie(routing_weights, selected_experts) = gate_->forward(runtime, flattened);
        topk = {routing_weights, selected_experts, infinilm::runtime::Tensor()};
        borrowed = fused_moe_->forward(runtime, flattened, topk, weights);
        independent = infinilm::runtime::Tensor::empty(runtime, borrowed->shape(), borrowed->dtype());
        independent->copy_from(runtime, borrowed);
        result = independent->view({shape[0], shape[1], shape[2]});
        runtime.syncStream();
        return result;
    } catch (...) {
        if (runtime.isGraphRecording()) {
            runtime.cancelGraphRecording();
            if (runtime.isGraphRecording()) {
                std::terminate();
            }
        }
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

infinilm::runtime::Tensor Qwen3MoeSparseMoeBlock::forward_quantized_ascend(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states) const {
    using namespace infinilm::runtime;
    const auto shape = hidden_states->shape();
    if (shape.size() != 3) {
        throw std::invalid_argument("Ascend W8A8 Qwen3 MoE requires [batch, tokens, hidden]");
    }
    const size_t tokens = shape[0] * shape[1];
    if (tokens == 0) return hidden_states;
    const size_t hidden = shape[2];
    if (hidden_states->dtype() != DataType::kBFloat16) {
        throw std::invalid_argument("Ascend W8A8 Qwen3 MoE requires bfloat16 activations");
    }
    const auto flat = hidden_states->view({tokens, hidden});
    const auto dev = runtime.device().type();
    const size_t topk = top_k_;
    const size_t experts_count = static_cast<size_t>(expert_count_);
    const size_t expanded = tokens * topk;

    if (w8a8_local_moe_) {
        auto [topk_weights, topk_ids] = gate_->forward_ascend(runtime, flat, true);
        const size_t local_experts = local_expert_count_;
        auto expanded_x = Tensor::empty(runtime, {expanded, hidden}, DataType::kInt8);
        auto expanded_row_idx = Tensor::empty(runtime, {expanded}, DataType::kInt32);
        auto expert_counts = Tensor::empty(runtime, {local_experts}, DataType::kInt64);
        auto input_scale = Tensor::empty(runtime, {expanded}, DataType::kFloat32);
        execution::submit<infini::ops::MoeLocalDispatchQuant>(
            runtime, infini::ops::MoeLocalDispatchQuant::DefaultConfig(dev),
            flat, topk_ids, static_cast<int64_t>(expert_count_),
            static_cast<int64_t>(local_expert_start_), expanded_x,
            expanded_row_idx, expert_counts, input_scale);

        const auto qw = experts_->quant_weights(runtime);
        const size_t local_i = qw.intermediate_size_per_partition;
        auto gate_up = Tensor::empty(runtime, {expanded, 2 * local_i}, DataType::kBFloat16);
        const auto grouped_cfg = infini::ops::DeepseekV4MoeGroupedMatmul::DefaultConfig(dev);
        execution::submit<infini::ops::DeepseekV4MoeGroupedMatmul>(
            runtime, grouped_cfg, gate_up, expanded_x, qw.w13_bank,
            std::optional<Tensor>{qw.w13_scale_bank},
            std::optional<Tensor>{input_scale}, expert_counts, int64_t{1});

        auto activated_i8 = Tensor::empty(runtime, {expanded, local_i}, DataType::kInt8);
        auto activated_scale = Tensor::empty(runtime, {expanded, 1}, DataType::kFloat32);
        execution::submit<infini::ops::SwigluQuant>(
            runtime, infini::ops::SwigluQuant::DefaultConfig(dev),
            gate_up, expert_counts, activated_i8, activated_scale);
        auto activated_scale_1d = activated_scale->view({expanded});

        auto expert_output = Tensor::empty(runtime, {expanded, hidden}, DataType::kBFloat16);
        execution::submit<infini::ops::DeepseekV4MoeGroupedMatmul>(
            runtime, grouped_cfg, expert_output, activated_i8, qw.w2_bank,
            std::optional<Tensor>{qw.w2_scale_bank},
            std::optional<Tensor>{activated_scale_1d}, expert_counts, int64_t{1});

        auto routed = Tensor::empty(runtime, {tokens, hidden}, DataType::kBFloat16);
        auto projected = expert_output->view({tokens, topk, hidden});
        execution::submit<infini::ops::MoeLocalCombine>(
            runtime, infini::ops::MoeLocalCombine::DefaultConfig(dev),
            projected, expanded_row_idx, topk_weights, routed);
        if (tp_size_ > 1 && tp_comm_ != nullptr) {
            engine::distributed::allreduce_(runtime, routed, routed, infinicclSum, tp_comm_);
        }
        return routed->view(shape);
    }

    auto [topk_weights, topk_ids] = gate_->forward_ascend(runtime, flat, false);
    auto expanded_x = Tensor::empty(runtime, {expanded, hidden}, DataType::kInt8);
    auto expanded_row_idx = Tensor::empty(runtime, {expanded}, DataType::kInt32);
    auto expert_counts_i32 = Tensor::empty(runtime, {experts_count}, DataType::kInt32);
    auto input_scale = Tensor::empty(runtime, {expanded}, DataType::kFloat32);
    execution::submit<infini::ops::DeepseekV4MoeInitRoutingQuant>(
        runtime, infini::ops::DeepseekV4MoeInitRoutingQuant::DefaultConfig(dev),
        expanded_x, expanded_row_idx, expert_counts_i32, input_scale, flat, topk_ids);

    auto group_list = Tensor::empty(runtime, {experts_count}, DataType::kInt64);
    execution::submit<infini::ops::Cast>(
        runtime, infini::ops::Cast::DefaultConfig(dev), expert_counts_i32, group_list);

    const auto qw = experts_->quant_weights(runtime);
    const size_t local_i = qw.intermediate_size_per_partition;
    auto gate_up = Tensor::empty(runtime, {expanded, 2 * local_i}, DataType::kBFloat16);
    const auto grouped_cfg = infini::ops::DeepseekV4MoeGroupedMatmul::DefaultConfig(dev);
    execution::submit<infini::ops::DeepseekV4MoeGroupedMatmul>(
        runtime, grouped_cfg, gate_up, expanded_x, qw.w13_bank,
        std::optional<Tensor>{qw.w13_scale_bank},
        std::optional<Tensor>{input_scale}, group_list, int64_t{1});

    auto activated = Tensor::empty(runtime, {expanded, local_i}, DataType::kBFloat16);
    layers::mlp::packed_activation_into(runtime, activated, gate_up);

    auto activated_i8 = Tensor::empty(runtime, {expanded, local_i}, DataType::kInt8);
    auto activated_scale = Tensor::empty(runtime, {expanded, 1}, DataType::kFloat32);
    execution::submit<infini::ops::PerChannelQuantI8>(
        runtime, infini::ops::PerChannelQuantI8::DefaultConfig(dev),
        activated, activated_i8, activated_scale);
    auto activated_scale_1d = activated_scale->view({expanded});

    auto expert_output = Tensor::empty(runtime, {expanded, hidden}, DataType::kBFloat16);
    execution::submit<infini::ops::DeepseekV4MoeGroupedMatmul>(
        runtime, grouped_cfg, expert_output, activated_i8, qw.w2_bank,
        std::optional<Tensor>{qw.w2_scale_bank},
        std::optional<Tensor>{activated_scale_1d}, group_list, int64_t{1});

    auto routed = Tensor::empty(runtime, {tokens, hidden}, DataType::kBFloat16);
    execution::submit<infini::ops::DeepseekV4MoeTokenUnpermute>(
        runtime, infini::ops::DeepseekV4MoeTokenUnpermute::DefaultConfig(dev),
        routed, expert_output, expanded_row_idx, topk_weights);
    if (tp_size_ > 1 && tp_comm_ != nullptr) {
        engine::distributed::allreduce_(runtime, routed, routed, infinicclSum, tp_comm_);
    }
    return routed->view(shape);
}

infinilm::runtime::Tensor Qwen3MoeSparseMoeBlock::forward_bf16_tp_ascend(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states) const {
    using namespace infinilm::runtime;
    const auto shape = hidden_states->shape();
    if (shape.size() != 3) {
        throw std::invalid_argument("Ascend BF16 TP Qwen3 MoE requires [batch, tokens, hidden]");
    }
    const size_t tokens = shape[0] * shape[1];
    if (tokens == 0) return hidden_states;
    const size_t hidden = shape[2];
    const auto dtype = hidden_states->dtype();
    const auto dev = runtime.device().type();
    const size_t topk = top_k_;
    const size_t experts_count = static_cast<size_t>(expert_count_);
    const size_t expanded = tokens * topk;
    const auto flat = hidden_states->view({tokens, hidden});
    auto [topk_weights, topk_ids] = gate_->forward_ascend(runtime, flat, false);

    auto expanded_x = Tensor::empty(runtime, {expanded, hidden}, dtype);
    auto expanded_row_idx = Tensor::empty(runtime, {expanded}, DataType::kInt32);
    auto expert_counts_i32 = Tensor::empty(runtime, {experts_count}, DataType::kInt32);
    execution::submit<infini::ops::MoeInitRouting>(
        runtime, infini::ops::MoeInitRouting::DefaultConfig(dev),
        expanded_x, expanded_row_idx, expert_counts_i32, flat, topk_ids);
    auto expert_counts = Tensor::empty(runtime, {experts_count}, DataType::kInt64);
    execution::submit<infini::ops::Cast>(
        runtime, infini::ops::Cast::DefaultConfig(dev), expert_counts_i32, expert_counts);

    const auto weights = experts_->moe_weights(runtime);
    const size_t local_i = weights.packed_w13->size(1) / 2;
    const auto grouped_cfg = infini::ops::MoeGroupedMatmul::DefaultConfig(dev);
    auto gate_up = Tensor::empty(runtime, {expanded, 2 * local_i}, dtype);
    execution::submit<infini::ops::MoeGroupedMatmul>(
        runtime, grouped_cfg, expanded_x, weights.packed_w13, expert_counts, gate_up);
    auto activated = Tensor::empty(runtime, {expanded, local_i}, dtype);
    layers::mlp::packed_activation_into(runtime, activated, gate_up);
    auto projected = Tensor::empty(runtime, {expanded, hidden}, dtype);
    execution::submit<infini::ops::MoeGroupedMatmul>(
        runtime, grouped_cfg, activated, weights.packed_w2, expert_counts, projected);

    auto routed = Tensor::empty(runtime, {tokens, hidden}, dtype);
    execution::submit<infini::ops::DeepseekV4MoeTokenUnpermute>(
        runtime, infini::ops::DeepseekV4MoeTokenUnpermute::DefaultConfig(dev),
        routed, projected, expanded_row_idx, topk_weights);
    if (tp_size_ > 1 && tp_comm_ != nullptr) {
        engine::distributed::allreduce_(runtime, routed, routed, infinicclSum, tp_comm_);
    }
    return routed->view(shape);
}

infinilm::runtime::Tensor Qwen3MoeSparseMoeBlock::forward_ascend(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states) const {
    using namespace infinilm::runtime;
    const auto shape = hidden_states->shape();
    if (shape.size() != 3) {
        throw std::invalid_argument("Ascend Qwen3 MoE requires [batch, tokens, hidden]");
    }
    const size_t tokens = shape[0] * shape[1];
    if (tokens == 0) return hidden_states;
    const size_t hidden = shape[2];
    const size_t ranks = static_cast<size_t>(ep_size_);
    const size_t rows = (tokens + ranks - 1) / ranks;
    const size_t begin = static_cast<size_t>(ep_rank_) * rows;
    const size_t valid = begin < tokens ? std::min(rows, tokens - begin) : 0;
    const size_t local_experts = static_cast<size_t>(expert_count_) / ranks;
    const size_t expanded_rows = ranks * rows * std::min(top_k_, local_experts);
    const auto dtype = hidden_states->dtype();
    const auto dev = runtime.device().type();
    const auto weights = experts_->moe_weights(runtime);
    const auto flat = hidden_states->view({tokens, hidden});

    // Sharded/local routing path: each shard contributes a partial down
    // projection; one all-reduce combines expert and channel partitions.
    const auto &layout = experts_->ascend_layout();
    const char *local_setting = std::getenv("INFINILM_ASCEND_LOCAL_MOE");
    const std::string_view local = local_setting ? local_setting : "";
    if (dtype == DataType::kBFloat16
        && (layout.shards > 1 || local == "all" || (tokens <= 16 && local == "1"))) {
        auto [scores, ids] = gate_->forward_ascend(runtime, flat);
        const size_t assignments = tokens * top_k_;
        auto expanded = Tensor::empty(runtime, {assignments, hidden}, dtype);
        auto indices = Tensor::empty(runtime, {assignments}, DataType::kInt32);
        auto counts = Tensor::empty(runtime, {layout.placement.local_num_experts}, DataType::kInt64);
        execution::submit<infini::ops::MoeLocalDispatch>(
            runtime, infini::ops::MoeLocalDispatch::DefaultConfig(dev),
            flat, ids, expert_count_,
            static_cast<int64_t>(layout.placement.local_expert_start),
            expanded, indices, counts);
        auto projected = compute_experts(runtime, expanded, counts, weights);
        auto result = Tensor::empty(runtime, {tokens, hidden}, dtype);
        execution::submit<infini::ops::MoeLocalCombine>(
            runtime, infini::ops::MoeLocalCombine::DefaultConfig(dev),
            projected->view({tokens, top_k_, hidden}), indices, scores, result);
        engine::distributed::allreduce_(runtime, result, result, infinicclSum, ascend_comm_);
        return result->view(shape);
    }

    Tensor tokens_local;
    const auto fill = infini::ops::Fill::DefaultConfig(dev);
    if (valid == rows) {
        tokens_local = flat->narrow({{0, begin, rows}});
    } else {
        tokens_local = Tensor::empty(runtime, {rows, hidden}, dtype);
        execution::submit<infini::ops::Fill>(
            runtime, fill, tokens_local, 0.0, tokens_local);
        if (valid != 0) {
            tokens_local->narrow({{0, 0, valid}})->copy_from(
                runtime, flat->narrow({{0, begin, valid}}));
        }
    }

    auto [scores, ids] = gate_->forward_ascend(runtime, tokens_local);
    auto gathered = Tensor::empty(runtime, {ranks * rows, hidden}, dtype);
    // Capture up to 16 decode tokens on TP8, matching the two-token MC2
    // capacity per EP rank. Larger prefills use AllToAllV.
    if (rows > 2) {
        if (runtime.isGraphRecording()) {
            throw std::logic_error("Ascend Qwen3 MoE captures only the MC2 decode path");
        }
        auto combined = forward_prefill(runtime, tokens_local, scores, ids, weights);
        engine::distributed::allgather_(runtime, gathered, combined, ascend_comm_);
        return gathered->narrow({{0, 0, tokens}})->view(shape);
    }

    auto mask = Tensor::empty(runtime, {rows}, DataType::kBool);
    execution::submit<infini::ops::Fill>(runtime, fill, mask, valid == rows ? 1.0 : 0.0, mask);
    if (valid != 0 && valid != rows) {
        auto active = mask->narrow({{0, 0, valid}});
        execution::submit<infini::ops::Fill>(runtime, fill, active, 1.0, active);
    }
    auto expanded = Tensor::empty(runtime, {expanded_rows, hidden}, dtype);
    auto dynamic_scales = Tensor::empty(runtime, {expanded_rows}, DataType::kFloat32);
    constexpr size_t assist_elements_per_row = 128;
    auto assist = Tensor::empty(runtime, {expanded_rows * assist_elements_per_row}, DataType::kInt32);
    auto groups = Tensor::empty(runtime, {local_experts}, DataType::kInt64);
    auto ep_counts = Tensor::empty(runtime, {ranks * local_experts}, DataType::kInt32);
    auto tp_counts = Tensor::empty(runtime, {1}, DataType::kInt32);
    auto scales = Tensor::empty(runtime, {expanded_rows}, DataType::kFloat32);
    execution::submit<infini::ops::MoeDistributeDispatch>(
        runtime, infini::ops::MoeDistributeDispatch::DefaultConfig(dev),
        tokens_local, ids, mask, ascend_group_, ep_size_, ep_rank_,
        expert_count_, expanded, dynamic_scales, assist, groups, ep_counts,
        tp_counts, scales);

    auto projected = compute_experts(runtime, expanded, groups, weights);

    auto combined = Tensor::empty(runtime, {rows, hidden}, dtype);
    execution::submit<infini::ops::MoeDistributeCombine>(
        runtime, infini::ops::MoeDistributeCombine::DefaultConfig(dev),
        projected, ids, assist, ep_counts, scores, tp_counts, mask, scales,
        ascend_group_, ep_size_, ep_rank_, expert_count_, combined);

    if (std::getenv("INFINILM_DIAG_MOE_ALLREDUCE") != nullptr) {
      // Diagnostic experiment: reconstruct full tokens by zero-padded allreduce
      // instead of allgather (same payload, may use the faster AIV allreduce path).
      auto contribution = Tensor::empty(runtime, {ranks * rows, hidden}, dtype);
      execution::submit<infini::ops::Fill>(runtime, fill, contribution, 0.0, contribution);
      if (valid != 0) {
        contribution->narrow({{0, begin, valid}})
            ->copy_from(runtime, combined->narrow({{0, 0, valid}}));
      }
      engine::distributed::allreduce_(runtime, gathered, contribution, infinicclSum, ascend_comm_);
    } else {
      engine::distributed::allgather_(runtime, gathered, combined, ascend_comm_, true);
    }
    return gathered->narrow({{0, 0, tokens}})->view(shape);
}

infinilm::runtime::Tensor Qwen3MoeSparseMoeBlock::compute_experts(
    infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &tokens,
    const infinilm::runtime::Tensor &counts, const layers::moe::MoeWeights &weights) const {
    using namespace infinilm::runtime;
    const size_t rows = tokens->size(0);
    const size_t intermediate = weights.packed_w2->size(2);
    auto gate_up = Tensor::empty(runtime, {rows, 2 * intermediate}, tokens->dtype());
    auto activated = Tensor::empty(runtime, {rows, intermediate}, tokens->dtype());
    auto projected = Tensor::empty(runtime, tokens->shape(), tokens->dtype());
    const auto config = infini::ops::MoeGroupedMatmul::DefaultConfig(runtime.device().type());
    execution::submit<infini::ops::MoeGroupedMatmul>(
        runtime, config, tokens, weights.packed_w13, counts, gate_up);
    layers::mlp::packed_activation_into(runtime, activated, gate_up);
    execution::submit<infini::ops::MoeGroupedMatmul>(
        runtime, config, activated, weights.packed_w2, counts, projected);
    return projected;
}

} // namespace infinilm::models::qwen3_moe
