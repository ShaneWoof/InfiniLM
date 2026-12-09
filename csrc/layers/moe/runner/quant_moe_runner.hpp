#ifndef INFINILM_LAYERS_MOE_RUNNER_QUANT_MOE_RUNNER_HPP_
#define INFINILM_LAYERS_MOE_RUNNER_QUANT_MOE_RUNNER_HPP_

#include "../common/moe_types.hpp"

namespace infinilm::layers::moe {

// W8A8（int8 权重 + per-token 动态激活量化）MoE 核心计算：
//   复用 dispatcher 的 dispatch/combine，把中间的 MoeFusedDense（bf16 打包权重）
//   替换为“按专家分段的三段 int8 GEMM（gate → up → SiLU → down）”。
// 权重布局与 DeepSeek-V4 的非 grouped bank 一致：
//   w1_bank[E,I,H](gate) / w3_bank[E,I,H](up) / w2_bank[E,H,I](down)
//   w1_scale_bank[E,I,1] / w3_scale_bank[E,I,1] / w2_scale_bank[E,H,1]
class QuantFusedMoeRunner final {
public:
    QuantFusedMoeRunner(size_t num_local_experts,
                        size_t hidden_size,
                        size_t intermediate_size_per_partition,
                        size_t align_block_size);

    CombineInput run(infinilm::runtime::Runtime &runtime,
                     const DispatchOutput &dispatch_output,
                     const MoeWeights &weights,
                     MoeWorkspace &workspace) const;

private:
    size_t num_local_experts_ = 0;
    size_t hidden_size_ = 0;
    size_t intermediate_size_per_partition_ = 0;
    size_t align_block_size_ = 16;
};

} // namespace infinilm::layers::moe

#endif
