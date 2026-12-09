#include "quant_moe_runner.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_index_add.h"
#include "aclnnop/aclnn_mul.h"

#include "../../../execution/submit.hpp"
#include "../../mlp/fused_activation.hpp"
#include "base/embedding.h"
#include "base/i8_gemm.h"
#include "base/per_channel_quant_i8.h"
#include "runtime/runtime.hpp"

namespace infinilm::layers::moe {

namespace {

void log_env(const char *k) { (void)k; }

void check_bank(const infinilm::runtime::Tensor &t, const char *name,
                const infinilm::runtime::Device &device) {
    if (!t || t->device() != device) {
        throw std::runtime_error(std::string("QuantFusedMoeRunner requires ") + name +
                                 " on the runtime device");
    }
}

void copy_to_host(const infinilm::runtime::Runtime &runtime,
                  const infinilm::runtime::Tensor &src, void *dst, size_t bytes) {
    auto stream = reinterpret_cast<aclrtStream>(const_cast<infinilm::runtime::Runtime &>(runtime).stream());
    aclrtMemcpyAsync(dst, bytes, src->data(), bytes, ACL_MEMCPY_DEVICE_TO_HOST, stream);
    aclrtSynchronizeStream(stream);
}

// 复用 device workspace，避免每次算子调用都 aclrtMalloc/Free
void *cached_ws(size_t bytes) {
    static thread_local void *buf = nullptr;
    static thread_local size_t cap = 0;
    if (bytes == 0) return nullptr;
    if (buf == nullptr || bytes > cap) {
        if (buf != nullptr) aclrtFree(buf);
        aclrtMalloc(&buf, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
        cap = bytes;
    }
    return buf;
}

void copy_to_device(const infinilm::runtime::Runtime &runtime,
                    void *src, infinilm::runtime::Tensor &dst, size_t bytes) {
    auto stream = reinterpret_cast<aclrtStream>(const_cast<infinilm::runtime::Runtime &>(runtime).stream());
    aclrtMemcpyAsync(dst->data(), bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream);
    aclrtSynchronizeStream(stream);
}

aclTensor *make_tensor(const std::vector<int64_t> &shape, aclDataType dtype,
                       void *data, bool row_major_nz = false) {
    static thread_local std::vector<int64_t> shape_buf;
    static thread_local std::vector<int64_t> stride_buf;
    shape_buf = shape;
    stride_buf.resize(shape.size());
    int64_t s = 1;
    for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
        stride_buf[i] = s;
        s *= shape[i];
    }
    (void)row_major_nz;
    return aclCreateTensor(shape_buf.data(), shape_buf.size(), dtype,
                           stride_buf.data(), 0, ACL_FORMAT_ND,
                           shape_buf.data(), shape_buf.size(), data);
}

// 逐行加权并累加到 out[index[r], :]
void scale_rows(const infinilm::runtime::Runtime &runtime, infinilm::runtime::Tensor &y,
                infinilm::runtime::Tensor &w) {
    auto stream = reinterpret_cast<aclrtStream>(const_cast<infinilm::runtime::Runtime &>(runtime).stream());
    std::vector<int64_t> ys(y->shape().begin(), y->shape().end());
    std::vector<int64_t> ws(w->shape().begin(), w->shape().end());
    auto *ty = make_tensor(ys, ACL_BF16, y->data());
    auto *tw = make_tensor(ws, ACL_BF16, w->data());
    uint64_t ws_size = 0;
    aclOpExecutor *ex = nullptr;
    aclnnMulGetWorkspaceSize(ty, tw, ty, &ws_size, &ex);
    void *buf = nullptr;
    if (ws_size > 0) aclrtMalloc(&buf, ws_size, ACL_MEM_MALLOC_HUGE_FIRST);
    aclnnMul(buf, ws_size, ex, stream);
    aclrtSynchronizeStream(stream);
    if (buf != nullptr) aclrtFree(buf);
    aclDestroyTensor(ty);
    aclDestroyTensor(tw);
}

void index_add_rows(const infinilm::runtime::Runtime &runtime,
                    infinilm::runtime::Tensor &out, infinilm::runtime::Tensor &idx,
                    infinilm::runtime::Tensor &src) {
    auto stream = reinterpret_cast<aclrtStream>(const_cast<infinilm::runtime::Runtime &>(runtime).stream());
    std::vector<int64_t> os(out->shape().begin(), out->shape().end());
    std::vector<int64_t> is(idx->shape().begin(), idx->shape().end());
    std::vector<int64_t> ss(src->shape().begin(), src->shape().end());
    auto *to = make_tensor(os, ACL_BF16, out->data());
    auto *ti = make_tensor(is, ACL_INT32, idx->data());
    auto *ts = make_tensor(ss, ACL_BF16, src->data());
    float one = 1.0f;
    aclScalar *alpha = aclCreateScalar(&one, ACL_FLOAT);
    uint64_t ws_size = 0;
    aclOpExecutor *ex = nullptr;
    aclnnIndexAddGetWorkspaceSize(to, 0, ti, ts, alpha, to, &ws_size, &ex);
    void *buf = nullptr;
    if (ws_size > 0) aclrtMalloc(&buf, ws_size, ACL_MEM_MALLOC_HUGE_FIRST);
    aclnnIndexAdd(buf, ws_size, ex, stream);
    aclrtSynchronizeStream(stream);
    if (buf != nullptr) aclrtFree(buf);
    aclDestroyScalar(alpha);
    aclDestroyTensor(to);
    aclDestroyTensor(ti);
    aclDestroyTensor(ts);
}

} // namespace

QuantFusedMoeRunner::QuantFusedMoeRunner(size_t num_local_experts,
                                         size_t hidden_size,
                                         size_t intermediate_size_per_partition,
                                         size_t align_block_size)
    : num_local_experts_(num_local_experts),
      hidden_size_(hidden_size),
      intermediate_size_per_partition_(intermediate_size_per_partition),
      align_block_size_(align_block_size) {}

CombineInput QuantFusedMoeRunner::run(infinilm::runtime::Runtime &runtime,
                                      const DispatchOutput &dispatch_output,
                                      const MoeWeights &weights,
                                      MoeWorkspace &workspace) const {
    runtime.assertOwnerThread();
    if (!weights.has_quant_weights()) {
        throw std::runtime_error("QuantFusedMoeRunner requires int8 expert banks");
    }
    const auto device = runtime.device();
    check_bank(weights.quant_w1, "w1_bank", device);
    check_bank(weights.quant_w3, "w3_bank", device);
    check_bank(weights.quant_w2, "w2_bank", device);

    const size_t H = hidden_size_;
    const size_t I = intermediate_size_per_partition_;
    const size_t E = num_local_experts_;
    const auto &topk = dispatch_output.topk_output;
    const auto &topk_ids = topk.topk_ids;
    const auto &topk_weights = topk.topk_weights;
    auto hidden = dispatch_output.hidden_states;   // [tokens, H]
    if (!topk_ids || topk_ids->ndim() != 2 || !topk_weights) {
        throw std::invalid_argument("QuantFusedMoeRunner requires topk ids/weights");
    }
    const size_t tokens = topk_ids->shape()[0];
    const size_t K = topk_ids->shape()[1];
    const size_t pairs = tokens * K;

    // ---- 1) 路由：host 侧按 topk 直接按专家分组（不依赖块对齐，避免 padding 计算） ----
    std::vector<int32_t> ids_host(pairs, 0);
    std::vector<float> wflat_host(pairs, 0.0f);
    copy_to_host(runtime, topk_ids, ids_host.data(), pairs * sizeof(int32_t));
    copy_to_host(runtime, topk_weights, wflat_host.data(), pairs * sizeof(float));

    std::vector<std::vector<std::pair<int32_t, float>>> buckets(E);
    for (size_t i = 0; i < pairs; ++i) {
        const int32_t e = ids_host[i];
        if (e < 0 || static_cast<size_t>(e) >= E) continue;
        buckets[static_cast<size_t>(e)].emplace_back(static_cast<int32_t>(i / K), wflat_host[i]);
    }

    // ---- 2) 输出 [tokens, H]，累加所有专家的贡献 ----
    if (!workspace.fused_moe_output || workspace.fused_moe_output->shape() != hidden->shape()
        || workspace.fused_moe_output->dtype() != hidden->dtype()) {
        workspace.fused_moe_output = infinilm::runtime::Tensor::empty(
            runtime, hidden->shape(), hidden->dtype());
    }
    auto out = workspace.fused_moe_output;
    runtime.setDeviceMemoryAsync(out->data(), 0, out->numel() * out->element_size(), runtime.stream());

    // ---- 3) 汇总所有 (token, weight) 并一次性 H2D（避免逐专家同步） ----
    std::vector<int32_t> all_idx;
    std::vector<uint16_t> all_w;
    all_idx.reserve(pairs);
    all_w.reserve(pairs);
    std::vector<std::pair<size_t, size_t>> segs(E, {0, 0});   // (offset, rows)
    bool any = false;
    for (size_t e = 0; e < E; ++e) {
        const auto &bk = buckets[e];
        if (bk.empty()) continue;
        segs[e] = {all_idx.size(), bk.size()};
        for (const auto &kv : bk) {
            all_idx.push_back(kv.first);
            const uint32_t u = *reinterpret_cast<const uint32_t *>(&kv.second);
            all_w.push_back(static_cast<uint16_t>(u >> 16));   // fp32 -> bf16（截断）
        }
        any = true;
    }
    if (!any) {
        runtime.syncStream();
        CombineInput empty;
        empty.format = CombineInputFormat::Standard;
        empty.hidden_states = out;
        empty.topk_output = topk;
        return empty;
    }
    const size_t total_rows = all_idx.size();
    auto idx_all = infinilm::runtime::Tensor::empty(runtime, {static_cast<int64_t>(total_rows)},
                                                    infinilm::runtime::DataType::kInt32);
    auto w_all = infinilm::runtime::Tensor::empty(runtime, {static_cast<int64_t>(total_rows), 1},
                                                  infinilm::runtime::DataType::kBFloat16);
    copy_to_device(runtime, all_idx.data(), idx_all, total_rows * sizeof(int32_t));
    copy_to_device(runtime, all_w.data(), w_all, total_rows * sizeof(uint16_t));

    auto w1_all = weights.quant_w1, w3_all = weights.quant_w3, w2_all = weights.quant_w2;
    auto w1s_all = weights.quant_w1_scale, w3s_all = weights.quant_w3_scale, w2s_all = weights.quant_w2_scale;

    // ---- 4) 逐专家：gather → int8 gate/up → SiLU → int8 down → 加权 → 按 token 累加 ----
    for (size_t e = 0; e < E; ++e) {
        const size_t rows = segs[e].second;
        if (rows == 0) continue;
        const size_t off = segs[e].first;

        auto idx_dev = idx_all->narrow({{0, static_cast<int64_t>(off), static_cast<int64_t>(rows)}});
        auto w_dev = w_all->narrow({{0, static_cast<int64_t>(off), static_cast<int64_t>(rows)}});

        auto x = infinilm::runtime::Tensor::empty(runtime, {static_cast<int64_t>(rows), static_cast<int64_t>(H)},
                                                  hidden->dtype());
        infinilm::execution::submit<infini::ops::Embedding>(
            runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
            infini::ops::Embedding::DefaultConfig(device.type()),
            idx_dev, hidden, std::nullopt, std::nullopt, 2.0, false, false, x);

        auto x8 = infinilm::runtime::Tensor::empty(runtime, {static_cast<int64_t>(rows), static_cast<int64_t>(H)},
                                                   infinilm::runtime::DataType::kInt8);
        auto xs = infinilm::runtime::Tensor::empty(runtime, {static_cast<int64_t>(rows), 1},
                                                    infinilm::runtime::DataType::kFloat32);
        infinilm::execution::submit<infini::ops::PerChannelQuantI8>(
            runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
            infini::ops::PerChannelQuantI8::DefaultConfig(device.type()), x, x8, xs);

        auto w1 = w1_all->narrow({{0, static_cast<int64_t>(e), 1}})->view({static_cast<int64_t>(I), static_cast<int64_t>(H)});
        auto w3 = w3_all->narrow({{0, static_cast<int64_t>(e), 1}})->view({static_cast<int64_t>(I), static_cast<int64_t>(H)});
        auto w1s = w1s_all->narrow({{0, static_cast<int64_t>(e), 1}})->view({static_cast<int64_t>(I), 1});
        auto w3s = w3s_all->narrow({{0, static_cast<int64_t>(e), 1}})->view({static_cast<int64_t>(I), 1});
        auto gate = infinilm::runtime::Tensor::empty(runtime, {static_cast<int64_t>(rows), static_cast<int64_t>(I)},
                                                      infinilm::runtime::DataType::kBFloat16);
        auto up = infinilm::runtime::Tensor::empty(runtime, {static_cast<int64_t>(rows), static_cast<int64_t>(I)},
                                                    infinilm::runtime::DataType::kBFloat16);
        infinilm::execution::submit<infini::ops::I8Gemm>(
            runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
            infini::ops::I8Gemm::DefaultConfig(device.type()),
            gate, x8, xs, w1->permute({1, 0}), w1s, std::nullopt);
        infinilm::execution::submit<infini::ops::I8Gemm>(
            runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
            infini::ops::I8Gemm::DefaultConfig(device.type()),
            up, x8, xs, w3->permute({1, 0}), w3s, std::nullopt);

        auto act = infinilm::runtime::Tensor::empty(runtime, {static_cast<int64_t>(rows), static_cast<int64_t>(I)},
                                                     infinilm::runtime::DataType::kBFloat16);
        auto gate_up = infinilm::runtime::Tensor::empty(runtime, {static_cast<int64_t>(rows), static_cast<int64_t>(2 * I)},
                                                         infinilm::runtime::DataType::kBFloat16);
        gate_up->narrow({{1, 0, static_cast<int64_t>(I)}})->copy_from(runtime, gate);
        gate_up->narrow({{1, static_cast<int64_t>(I), static_cast<int64_t>(I)}})->copy_from(runtime, up);
        infinilm::layers::mlp::packed_activation_into(runtime, act, gate_up);

        auto a8 = infinilm::runtime::Tensor::empty(runtime, {static_cast<int64_t>(rows), static_cast<int64_t>(I)},
                                                    infinilm::runtime::DataType::kInt8);
        auto as = infinilm::runtime::Tensor::empty(runtime, {static_cast<int64_t>(rows), 1},
                                                    infinilm::runtime::DataType::kFloat32);
        infinilm::execution::submit<infini::ops::PerChannelQuantI8>(
            runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
            infini::ops::PerChannelQuantI8::DefaultConfig(device.type()), act, a8, as);
        auto w2 = w2_all->narrow({{0, static_cast<int64_t>(e), 1}})->view({static_cast<int64_t>(H), static_cast<int64_t>(I)});
        auto w2s = w2s_all->narrow({{0, static_cast<int64_t>(e), 1}})->view({static_cast<int64_t>(H), 1});
        auto expert_out = infinilm::runtime::Tensor::empty(runtime, {static_cast<int64_t>(rows), static_cast<int64_t>(H)},
                                                            infinilm::runtime::DataType::kBFloat16);
        infinilm::execution::submit<infini::ops::I8Gemm>(
            runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
            infini::ops::I8Gemm::DefaultConfig(device.type()),
            expert_out, a8, as, w2->permute({1, 0}), w2s, std::nullopt);

        scale_rows(runtime, expert_out, w_dev);
        index_add_rows(runtime, out, idx_dev, expert_out);
    }
    runtime.syncStream();

    CombineInput result;
    result.format = CombineInputFormat::Standard;
    result.hidden_states = out;
    result.topk_output = topk;
    return result;
}

} // namespace infinilm::layers::moe
