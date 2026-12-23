#include "../../layers/normalization/rmsnorm.hpp"
#include "../../layers/rotary_embedding/rope.hpp"
#include "../../weights/weights.hpp"
#include "../models_registry.hpp"
#pragma once
#include <typeinfo>

#include "../../global_state/forward_context.hpp"
#include "../../layers/common_modules.hpp"

namespace infinilm::models::qwen3 {

// Per-runtime shared buffers for the fused QKV RMSNorm+RoPE path. The RoPE
// cosine/sine rows are gathered once per forward by layer 0 and reused by all
// decoder layers; the negative-index tensor disables the PA_NZ cache writes.
struct Qwen3RopeShared {
    bool has_layer0{false};
    size_t capacity{0};
    size_t head_dim{0};
    size_t kv_heads{0};
    infinilm::runtime::DataType dtype{infinilm::runtime::DataType::kFloat32};
    infinilm::runtime::Tensor cos;
    infinilm::runtime::Tensor sin;
    infinilm::runtime::Tensor zero_index;
    infinilm::runtime::Tensor dummy_k_cache;
    infinilm::runtime::Tensor dummy_v_cache;
};

class Qwen3Attention : public infinilm::weights::ModelWeights {
public:
    Qwen3Attention(infinilm::runtime::Runtime &, std::shared_ptr<config::ModelConfig>, size_t,
                   const engine::distributed::RankInfo &, backends::AttentionBackend, const layers::moe::EPConfig &);

    infinilm::runtime::Tensor forward(
        const infinilm::runtime::Tensor &positions,
        const infinilm::runtime::Tensor &hidden_states,
        infinilm::global_state::ForwardContext &forward_context) const;

    std::vector<std::shared_ptr<infinilm::weights::ModelWeights>> loading_children() const override {
        auto result = ModelWeights::loading_children();
        result.push_back(qkv_proj_);
        return result;
    }

    size_t layer_idx() const { return layer_idx_; }
    size_t num_heads() const { return num_attention_heads_; }
    size_t num_kv_heads() const { return num_key_value_heads_; }
    size_t head_dim() const { return head_dim_; }
    size_t hidden_size() const { return hidden_size_; }

private:
    infinilm::runtime::Tensor forward_static_(const infinilm::runtime::Tensor &positions,
                                              const infinilm::runtime::Tensor &hidden_states,
                                              infinilm::global_state::ForwardContext &forward_context) const;

    infinilm::runtime::Tensor forward_paged_(const infinilm::runtime::Tensor &positions,
                                             const infinilm::runtime::Tensor &hidden_states,
                                             infinilm::global_state::ForwardContext &forward_context) const;

    std::tuple<infinilm::runtime::Tensor, infinilm::runtime::Tensor, infinilm::runtime::Tensor>
    forward_split_fused_qk_(infinilm::runtime::Runtime &runtime,
                            const infinilm::runtime::Tensor &qkv,
                            size_t token_count) const;

    std::tuple<infinilm::runtime::Tensor, infinilm::runtime::Tensor, infinilm::runtime::Tensor>
    forward_split_fused_qk_rms_norm_(infinilm::runtime::Runtime &runtime,
                                     const infinilm::runtime::Tensor &qkv,
                                     size_t token_count) const;

protected:
    std::shared_ptr<infinilm::layers::linear::QKVParallelLinear> qkv_proj_;
    std::shared_ptr<infinilm::layers::linear::RowParallelLinear> o_proj_;
    std::shared_ptr<infinilm::layers::RMSNorm> q_norm_;
    std::shared_ptr<infinilm::layers::RMSNorm> k_norm_;
    std::shared_ptr<infinilm::layers::RoPE> rotary_emb_;

    std::shared_ptr<infinilm::layers::attention::AttentionLayer> attn_;
    ::infinilm::backends::AttentionBackend attention_backend_;
    size_t layer_idx_;
    size_t num_attention_heads_;
    size_t num_key_value_heads_;
    size_t hidden_size_;
    size_t head_dim_;
    infinilm::runtime::Device device_;
    bool use_fused_qk_norm_{false};
    bool use_fused_qk_rms_norm_{false};
    bool use_fused_qkv_rope_{false};
    std::shared_ptr<Qwen3RopeShared> rope_shared_;

    // For off-line kv cache quantization
    infinilm::weights::Weight kv_cache_k_scale_;
    infinilm::weights::Weight kv_cache_v_scale_;
};
} // namespace infinilm::models::qwen3
