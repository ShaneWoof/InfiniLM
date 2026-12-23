#include "qwen3_attention.hpp"
#include "../../execution/submit.hpp"
#include <base/qkv_rms_norm_rope.h>
#include <base/qk_decode.h>
#include <base/rope_cos_sin_gather.h>
#include <algorithm>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>
#include "../../global_state/global_state.hpp"
#include "../../layers/attention/attention.hpp"
#include "../../utils.hpp"
#include "../../weights/weights.hpp"
#include "../models_registry.hpp"
#include <exception>

namespace infinilm::models::qwen3 {
namespace {

size_t fused_rope_capacity() {
    const char *raw = std::getenv("INFINILM_MAX_NUM_BATCHED_TOKENS");
    size_t requested = 0;
    if (raw != nullptr) {
        try {
            requested = static_cast<size_t>(std::stoull(raw));
        } catch (...) {
            requested = 0;
        }
    }
    return std::max<size_t>(requested, 8192);
}

std::shared_ptr<Qwen3RopeShared> get_rope_shared(infinilm::runtime::Runtime &runtime,
                                                 size_t head_dim, size_t kv_heads,
                                                 infinilm::runtime::DataType dtype,
                                                 bool has_layer0) {
    const size_t capacity = fused_rope_capacity();
    using Key = std::tuple<const infinilm::runtime::Runtime *, size_t, size_t, int, size_t>;
    static std::mutex mutex;
    static std::map<Key, std::weak_ptr<Qwen3RopeShared>> shared_map;
    const Key key{&runtime, head_dim, kv_heads, static_cast<int>(dtype), capacity};
    std::lock_guard<std::mutex> lock(mutex);
    std::shared_ptr<Qwen3RopeShared> shared = shared_map[key].lock();
    if (!shared) {
        shared = std::make_shared<Qwen3RopeShared>();
        shared->capacity = capacity;
        shared->head_dim = head_dim;
        shared->kv_heads = kv_heads;
        shared->dtype = dtype;
        shared->cos = infinilm::runtime::Tensor::empty(runtime, {capacity, head_dim}, dtype);
        shared->sin = infinilm::runtime::Tensor::empty(runtime, {capacity, head_dim}, dtype);
        shared->zero_index = infinilm::runtime::Tensor::empty(
            runtime, {capacity}, infinilm::runtime::DataType::kInt64);
        std::vector<int64_t> host_index(capacity, int64_t{-1});
        runtime.memcpyH2D(const_cast<void *>(static_cast<const void *>(shared->zero_index->data())),
                          host_index.data(), host_index.size() * sizeof(int64_t), false);
        if (kv_heads == 0 || head_dim % 16 != 0) {
            throw std::invalid_argument("Qwen3 fused RoPE requires head_dim % 16 == 0");
        }
        const size_t d1 = kv_heads * (head_dim / 16);
        // CANN QkvRmsNormRopeCache tiling requires
        // blockNum >= ceil(Sqkv / blockSize) * Bqkv even when every index is -1
        // (cache writes skipped). Size the shared dummy cache for the full
        // fused capacity so prefill lengths up to capacity pass validation.
        const size_t dummy_blocks = (capacity + size_t{127}) / size_t{128};
        shared->dummy_k_cache = infinilm::runtime::Tensor::empty(
            runtime, {dummy_blocks, d1, size_t{128}, size_t{16}}, dtype);
        shared->dummy_v_cache = infinilm::runtime::Tensor::empty(
            runtime, {dummy_blocks, d1, size_t{128}, size_t{16}}, dtype);
        runtime.syncStream();
        shared_map[key] = shared;
    }
    if (has_layer0) {
        shared->has_layer0 = true;
    }
    return shared;
}

} // namespace

Qwen3Attention::Qwen3Attention(infinilm::runtime::Runtime &runtime, std::shared_ptr<config::ModelConfig> model_config,
                               size_t layer_idx, const engine::distributed::RankInfo &rank_info, backends::AttentionBackend attention_backend, const layers::moe::EPConfig &ep_config) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    try {

        layer_idx_ = layer_idx;
        hidden_size_ = model_config->get<size_t>("hidden_size");
        head_dim_ = model_config->get<size_t>("head_dim");

        const auto &dtype{model_config->get_dtype()};
        size_t total_num_heads = model_config->get<size_t>("num_attention_heads");
        size_t total_num_kv_heads = model_config->get<size_t>("num_key_value_heads");
        bool use_bias = model_config->get_or<bool>("attention_bias", true);
        bool use_output_bias = model_config->get_or<bool>("attention_output_bias", false);
        double rms_norm_eps = model_config->get<double>("rms_norm_eps");

        attention_backend_ = attention_backend;
        device_ = runtime.device();
        int tp_rank = rank_info.tp_rank;
        int tp_size = rank_info.tp_size;
        num_attention_heads_ = total_num_heads / tp_size;
        num_key_value_heads_ = total_num_kv_heads < static_cast<size_t>(tp_size)
                                 ? 1
                                 : total_num_kv_heads / tp_size;

        auto quantization_method = model_config->get_quantization_method();
        auto register_fn = [this](const std::string &n, infinilm::weights::Weight p) { this->bind_weight(n, std::move(p)); };
        qkv_proj_ = std::make_shared<layers::linear::QKVParallelLinear>(
            runtime, hidden_size_, head_dim_, total_num_heads, total_num_kv_heads,
            "q_proj", "k_proj", "v_proj", register_fn,
            quantization_method, use_bias, dtype, rank_info);
        o_proj_ = this->bind_child("o_proj", std::make_shared<layers::linear::RowParallelLinear>(runtime, total_num_heads * head_dim_, hidden_size_, quantization_method, use_output_bias, dtype, tp_rank, tp_size, rank_info.comm));

        rotary_emb_ = infinilm::layers::rotary_embedding::get_rope(runtime, model_config, runtime.device());

        float scaling = 1.0f / std::sqrt(static_cast<float>(head_dim_));
        attn_ = std::make_shared<infinilm::layers::attention::AttentionLayer>(num_attention_heads_, head_dim_, scaling, num_key_value_heads_, layer_idx_,
                                                                              kv_cache_k_scale_, kv_cache_v_scale_, attention_backend_,
                                                                              model_config->get_kv_quant_scheme());

        q_norm_ = this->bind_child("q_norm", std::make_shared<std::remove_reference_t<decltype(*q_norm_)>>(runtime, head_dim_, rms_norm_eps, dtype));
        k_norm_ = this->bind_child("k_norm", std::make_shared<std::remove_reference_t<decltype(*k_norm_)>>(runtime, head_dim_, rms_norm_eps, dtype));
#if defined(INFINI_OPS_HAS_FUSED_QK_NORM)
        use_fused_qk_norm_ = device_.type() == infinilm::runtime::Device::Type::kNvidia && head_dim_ == 128 && dtype == infinilm::runtime::DataType::kBFloat16 && !infini::ops::FusedQkNorm::active_implementation_indices(device_.type()).empty();
#endif
#if defined(INFINI_OPS_HAS_FUSED_QK_RMS_NORM)
        use_fused_qk_rms_norm_ = device_.type() == infinilm::runtime::Device::Type::kNvidia && head_dim_ == 128 && dtype == infinilm::runtime::DataType::kBFloat16 && num_attention_heads_ == 16 && num_key_value_heads_ == 8 && !infini::ops::FusedQkRmsNorm::active_implementation_indices(device_.type()).empty();
#endif
        const bool fused_qkv_rope_candidate =
            device_.type() == infinilm::runtime::Device::Type::kAscend
            && dtype == infinilm::runtime::DataType::kBFloat16
            && head_dim_ == 128 && rotary_emb_
            && rotary_emb_->rotary_dim() == head_dim_
            && !rotary_emb_->mrope_section().has_value()
            && rotary_emb_->algo() == infinilm::layers::RoPE::Algo::GPT_NEOX
            && static_cast<bool>(rotary_emb_->cos_sin_cache())
            && attention_backend_ != backends::AttentionBackend::STATIC_ATTN;
        if (fused_qkv_rope_candidate) {
            rope_shared_ = get_rope_shared(runtime, head_dim_, num_key_value_heads_, dtype, layer_idx_ == 0);
            use_fused_qkv_rope_ = rope_shared_ && rope_shared_->has_layer0;
        }

        // NONE KV scales remain the original null Parameters; no Device allocation.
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

infinilm::runtime::Tensor Qwen3Attention::forward(
    const infinilm::runtime::Tensor &positions,
    const infinilm::runtime::Tensor &hidden_states,
    infinilm::global_state::ForwardContext &forward_context) const {
    if (!forward_context.runtime) {
        throw std::invalid_argument("attention forward requires its worker Runtime");
    }
    if (::infinilm::backends::AttentionBackend::STATIC_ATTN == attention_backend_) {
        return forward_static_(positions, hidden_states, forward_context);
    }
    return forward_paged_(positions, hidden_states, forward_context);
}

infinilm::runtime::Tensor Qwen3Attention::forward_static_(const infinilm::runtime::Tensor &position_ids,
                                                          const infinilm::runtime::Tensor &hidden_states,
                                                          infinilm::global_state::ForwardContext &forward_context) const {

    // hidden_states shape: [batch, seq_len, hidden_size]
    auto hidden_states_mutable = hidden_states;
    auto shape = hidden_states->shape();
    size_t batch_size = shape[0];
    size_t seq_len = shape[1];

    // 1. Project Q, K, V
    auto qkv_split =
#if defined(INFINI_OPS_HAS_FUSED_QK_RMS_NORM)
        use_fused_qk_rms_norm_
            ? forward_split_fused_qk_rms_norm_(*forward_context.runtime,
                                               qkv_proj_->forward(*forward_context.runtime, hidden_states_mutable),
                                               batch_size * seq_len)
        :
#endif
#if defined(INFINI_OPS_HAS_FUSED_QK_NORM)
        use_fused_qk_norm_
            ? forward_split_fused_qk_(*forward_context.runtime,
                                      qkv_proj_->forward(*forward_context.runtime, hidden_states_mutable),
                                      batch_size * seq_len)
            :
#endif
            qkv_proj_->forward_split(*forward_context.runtime, hidden_states_mutable);
    auto [q, k, v] = qkv_split;

    if (!use_fused_qk_rms_norm_ && !use_fused_qk_norm_) {
        q = q_norm_->forward(*forward_context.runtime, q->view({batch_size * seq_len, num_attention_heads_, head_dim_}));
        k = k_norm_->forward(*forward_context.runtime, k->view({batch_size * seq_len, num_key_value_heads_, head_dim_}));
    }

    // 2. Reshape for multi-head attention
    auto q_reshaped = q->view({batch_size, seq_len, num_attention_heads_, head_dim_});
    auto k_reshaped = k->view({batch_size, seq_len, num_key_value_heads_, head_dim_});
    auto v_reshaped = v->view({batch_size, seq_len, num_key_value_heads_, head_dim_});

    // 3. Prepare position_ids for RoPE
    auto pos_shape = position_ids->shape();
    infinilm::runtime::Tensor pos_ids_for_rope = position_ids;
    if (pos_shape.size() == 2) {
        ASSERT_EQ(pos_shape[0], batch_size);
        ASSERT_EQ(pos_shape[1], seq_len);
        pos_ids_for_rope = position_ids->contiguous(*forward_context.runtime);
    } else if (pos_shape.size() == 1) {
        ASSERT_EQ(batch_size, 1);
        ASSERT_EQ(pos_shape[0], seq_len);
        pos_ids_for_rope = position_ids->contiguous(*forward_context.runtime)->view({1, seq_len});
    } else {
        throw std::runtime_error("infinilm::models::qwen3::Qwen3Attention: Unexpected position_ids shape");
    }

    // 4. Apply RoPE to QK in one fused Q/K call.
    rotary_emb_->forward(*forward_context.runtime, q_reshaped, k_reshaped,
                         q_reshaped, k_reshaped, pos_ids_for_rope);

    // 6. Attn Backend calculate
    auto attn_output = attn_->forward(q_reshaped, k_reshaped, v_reshaped, forward_context);

    // 7. Project output
    auto output = o_proj_->forward(*forward_context.runtime, attn_output);
    return output;
}

infinilm::runtime::Tensor Qwen3Attention::forward_paged_(const infinilm::runtime::Tensor &position_ids,
                                                         const infinilm::runtime::Tensor &hidden_states,
                                                         infinilm::global_state::ForwardContext &forward_context) const {

    // hidden_states shape: [batch, seq_len, hidden_size]
    auto hidden_states_mutable = hidden_states;
    auto shape = hidden_states->shape();
    size_t batch_size = shape[0];
    size_t seq_len = shape[1];

    // Only support batchsize==1, all requests should be flattened along seqlen dimension
    ASSERT_EQ(batch_size, 1);

    // Prepare flattened 1D position ids for both RoPE paths.
    auto pos_shape = position_ids->shape();
    infinilm::runtime::Tensor pos_ids_for_rope = position_ids;
    if (pos_shape.size() == 2) {
        auto pos_narrowed = position_ids->narrow({{0, 0, 1}});
        pos_ids_for_rope = pos_narrowed->view({pos_shape[1]});
    } else if (pos_shape.size() == 1) {
        pos_ids_for_rope = position_ids;
    } else {
        throw std::runtime_error("Unexpected position_ids shape");
    }

    infinilm::runtime::Tensor q_reshaped, k_reshaped, v_reshaped;
    const char *qk_decode_env = std::getenv("INFINILM_ASCEND_QK_DECODE");
    auto &attn_meta_for_cache = forward_context.attn_metadata;
    const bool has_kv_cache = layer_idx_ < forward_context.kv_cache_vec.size()
                              && static_cast<bool>(forward_context.kv_cache_vec[layer_idx_])
                              && forward_context.kv_cache_vec[layer_idx_]->ndim() == 5
                              && attn_meta_for_cache.slot_mapping
                              && static_cast<bool>(*attn_meta_for_cache.slot_mapping);
    const bool use_qk_decode = device_.type() == infinilm::runtime::Device::Type::kAscend
                               && qk_decode_env && std::string(qk_decode_env) == "1"
                               && seq_len > 0 && seq_len <= 16
                               && num_attention_heads_ == 8 && num_key_value_heads_ == 1
                               && head_dim_ == 128 && rotary_emb_ && has_kv_cache
                               && hidden_states->dtype() == infinilm::runtime::DataType::kBFloat16
                               && rotary_emb_->algo() == infinilm::layers::RoPE::Algo::GPT_NEOX
                               && rotary_emb_->rotary_dim() == head_dim_
                               && static_cast<bool>(rotary_emb_->cos_sin_cache())
                               && pos_ids_for_rope->dtype() == infinilm::runtime::DataType::kInt64
                               && pos_ids_for_rope->numel() == seq_len
                               && pos_ids_for_rope->is_contiguous();
    if (use_qk_decode) {
        auto *runtime = forward_context.runtime;
        auto &kv_cache = forward_context.kv_cache_vec[layer_idx_];
        auto k_cache_layer = kv_cache->narrow({{0, 0, 1}})->squeeze(0);
        auto v_cache_layer = kv_cache->narrow({{0, 1, 1}})->squeeze(0);
        auto packed_qkv = qkv_proj_->forward(*runtime, hidden_states_mutable)->view({seq_len, 1280});
        auto query = infinilm::runtime::Tensor::empty(*runtime, {seq_len, 8, 128}, hidden_states->dtype());
        auto key = infinilm::runtime::Tensor::empty(*runtime, {seq_len, 1, 128}, hidden_states->dtype());
        auto value = infinilm::runtime::Tensor::empty(*runtime, {seq_len, 1, 128}, hidden_states->dtype());
        infinilm::execution::submit<infini::ops::QkDecode>(
            *runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
            infini::ops::QkDecode::DefaultConfig(runtime->device().type()),
            packed_qkv, q_norm_->weight(), k_norm_->weight(), pos_ids_for_rope,
            rotary_emb_->cos_sin_cache(), attn_meta_for_cache.slot_mapping.value(),
            k_cache_layer, v_cache_layer, static_cast<float>(q_norm_->eps()),
            query, key, value);
        auto attn_output = attn_->forward(query, key, value, forward_context, true);
        return o_proj_->forward(*runtime, attn_output);
    }
    const bool use_fused_qkv = use_fused_qkv_rope_ && rope_shared_
                               && seq_len > 0 && seq_len <= rope_shared_->capacity;
    if (use_fused_qkv) {
        auto *runtime = forward_context.runtime;
        const auto pos_flat = pos_ids_for_rope->is_contiguous()
                                  ? pos_ids_for_rope
                                  : pos_ids_for_rope->contiguous(*runtime);
        auto qkv_out = qkv_proj_->forward(*runtime, hidden_states_mutable);
        const size_t total_width = qkv_out->shape().back();
        auto qkv_2d = qkv_out->view({seq_len, total_width});
        auto cos_view = rope_shared_->cos->narrow({{0, 0, seq_len}});
        auto sin_view = rope_shared_->sin->narrow({{0, 0, seq_len}});
        if (layer_idx_ == 0) {
            infinilm::execution::submit<infini::ops::RopeCosSinGather>(
                *runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
                infini::ops::RopeCosSinGather::DefaultConfig(runtime->device().type()),
                cos_view, sin_view, rotary_emb_->cos_sin_cache(), pos_flat);
        }
        const auto q_width = num_attention_heads_ * head_dim_;
        const auto kv_width = num_key_value_heads_ * head_dim_;
        auto q_out = infinilm::runtime::Tensor::empty(*runtime, {seq_len, q_width}, qkv_out->dtype());
        auto k_out = infinilm::runtime::Tensor::empty(*runtime, {seq_len, kv_width}, qkv_out->dtype());
        auto v_out = infinilm::runtime::Tensor::empty(*runtime, {seq_len, kv_width}, qkv_out->dtype());
        auto index_view = rope_shared_->zero_index->narrow({{0, 0, seq_len}});
        infinilm::execution::submit<infini::ops::QkvRmsNormRope>(
            *runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
            infini::ops::QkvRmsNormRope::DefaultConfig(runtime->device().type()),
            q_out, k_out, v_out, qkv_2d, q_norm_->weight(), k_norm_->weight(),
            cos_view, sin_view, index_view,
            rope_shared_->dummy_k_cache, rope_shared_->dummy_v_cache,
            static_cast<int64_t>(num_attention_heads_),
            static_cast<int64_t>(num_key_value_heads_),
            static_cast<int64_t>(head_dim_), q_norm_->eps());
        q_reshaped = q_out->view({seq_len, num_attention_heads_, head_dim_});
        k_reshaped = k_out->view({seq_len, num_key_value_heads_, head_dim_});
        v_reshaped = v_out->view({seq_len, num_key_value_heads_, head_dim_});
    } else {
        // 1. Project Q, K, V
        auto qkv_split =
#if defined(INFINI_OPS_HAS_FUSED_QK_RMS_NORM)
            use_fused_qk_rms_norm_
                ? forward_split_fused_qk_rms_norm_(*forward_context.runtime,
                                                   qkv_proj_->forward(*forward_context.runtime, hidden_states_mutable),
                                                   seq_len)
            :
#endif
#if defined(INFINI_OPS_HAS_FUSED_QK_NORM)
            use_fused_qk_norm_
                ? forward_split_fused_qk_(*forward_context.runtime,
                                          qkv_proj_->forward(*forward_context.runtime, hidden_states_mutable),
                                          seq_len)
                :
#endif
                qkv_proj_->forward_split(*forward_context.runtime, hidden_states_mutable);
        auto [q, k, v] = qkv_split;

        // 2. Reshape for multi-head attention
        q_reshaped = q->view({seq_len, num_attention_heads_, head_dim_});
        k_reshaped = k->view({seq_len, num_key_value_heads_, head_dim_});
        v_reshaped = v->view({seq_len, num_key_value_heads_, head_dim_});
        if (!use_fused_qk_rms_norm_ && !use_fused_qk_norm_) {
            q_reshaped = q_norm_->forward(*forward_context.runtime, q_reshaped);
            k_reshaped = k_norm_->forward(*forward_context.runtime, k_reshaped);
        }

        // 3. Apply RoPE to QK in one fused Q/K call.
        rotary_emb_->forward(*forward_context.runtime, q_reshaped, k_reshaped,
                             q_reshaped, k_reshaped, pos_ids_for_rope);
    }

    // 5. Attn Backend calculate
    auto attn_output = attn_->forward(q_reshaped, k_reshaped, v_reshaped, forward_context);

    // 6. Project output
    auto output = o_proj_->forward(*forward_context.runtime, attn_output);
    return output;
}

#if defined(INFINI_OPS_HAS_FUSED_QK_NORM)

std::tuple<infinilm::runtime::Tensor, infinilm::runtime::Tensor, infinilm::runtime::Tensor>
Qwen3Attention::forward_split_fused_qk_(infinilm::runtime::Runtime &runtime,
                                        const infinilm::runtime::Tensor &qkv,
                                        size_t token_count) const {
    const size_t q_width = num_attention_heads_ * head_dim_;
    const size_t k_width = num_key_value_heads_ * head_dim_;
    const size_t total_width = qkv->shape()[2];

    auto packed_qkv = qkv->view({token_count, total_width});
    infinilm::execution::submit<infini::ops::FusedQkNorm>(
        runtime, infini::ops::FusedQkNorm::DefaultConfig(runtime.device().type()),
        packed_qkv, static_cast<int64_t>(num_attention_heads_),
        static_cast<int64_t>(num_key_value_heads_),
        static_cast<int64_t>(num_key_value_heads_),
        static_cast<int64_t>(head_dim_),
        static_cast<float>(q_norm_->eps()), q_norm_->weight(), k_norm_->weight());

    auto q = qkv->narrow({{2, 0, q_width}})
                 ->view({token_count, num_attention_heads_, head_dim_});
    auto k = qkv->narrow({{2, q_width, k_width}})
                 ->view({token_count, num_key_value_heads_, head_dim_});
    auto v = qkv->narrow({{2, q_width + k_width, qkv->shape()[2] - q_width - k_width}});
    return {q, k, v};
}
#endif

#if defined(INFINI_OPS_HAS_FUSED_QK_RMS_NORM)
std::tuple<infinilm::runtime::Tensor, infinilm::runtime::Tensor, infinilm::runtime::Tensor>
Qwen3Attention::forward_split_fused_qk_rms_norm_(infinilm::runtime::Runtime &runtime,
                                                 const infinilm::runtime::Tensor &qkv,
                                                 size_t token_count) const {
    const size_t q_width = num_attention_heads_ * head_dim_;
    const size_t k_width = num_key_value_heads_ * head_dim_;

    auto q_input = qkv->narrow({{2, 0, q_width}})
                       ->view({token_count, num_attention_heads_, head_dim_});
    auto k_input = qkv->narrow({{2, q_width, k_width}})
                       ->view({token_count, num_key_value_heads_, head_dim_});
    auto q_output = infinilm::runtime::Tensor::empty(runtime, {token_count, num_attention_heads_, head_dim_}, qkv->dtype());
    auto k_output = infinilm::runtime::Tensor::empty(runtime, {token_count, num_key_value_heads_, head_dim_}, qkv->dtype());
    infinilm::execution::submit<infini::ops::FusedQkRmsNorm>(
        runtime, infini::ops::FusedQkRmsNorm::DefaultConfig(runtime.device().type()),
        q_input, k_input, q_norm_->weight(), k_norm_->weight(),
        static_cast<float>(q_norm_->eps()), q_output, k_output);

    auto v = qkv->narrow({{2, q_width + k_width, qkv->shape()[2] - q_width - k_width}});
    return {q_output, k_output, v};
}
#endif
} // namespace infinilm::models::qwen3
