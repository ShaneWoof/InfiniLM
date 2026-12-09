# -*- coding: utf-8 -*-
"""
从 bf16 原始权重直接生成 InfiniLM 可用的 W8A8 量化权重（标准 per-channel 对称 int8）。

背景：msmodelslim 产物带 m4 离群值抑制（对权重做逐输入通道平滑缩放，缩放向量不落盘），
InfiniLM 未实现该变换，因此直接使用会精度崩坏。这里改为直接从 bf16 权重做标准
per-output-channel（激活 per-token 动态）量化，与 InfiniLM 的 compressed-tensors
W8A8 路径完全对齐。

输出（OUT）：
  config.json（含 compressed-tensors quantization_config）
  model-xxxxx.safetensors + model.safetensors.index.json
  tokenizer 等辅助文件
张量规范：
  Attention: model.layers.N.self_attn.{q,k,v,o}_proj.weight(int8[out,in]) + .weight_scale(fp32[out,1])
  MoE bank : model.layers.N.mlp.experts.w13_bank(int8[E,H,2I]) / w13_scale_bank(fp32[E,2I])
             model.layers.N.mlp.experts.w2_bank(int8[E,I,H]) / w2_scale_bank(fp32[E,H])
  其余     : 原样复制 bf16（norm / embed / lm_head / mlp.gate / attention bias）
"""
import json, os, shutil, time
import torch
from safetensors import safe_open
from safetensors.torch import save_file

SRC_B = "/mnt/models/Qwen3-235B-A22B-Instruct-2507"
OUT = os.environ.get("Q5_OUT", "/mnt/models/Qwen3-235B-A22B-Instruct-2507-w8a8-il")
MODE = os.environ.get("Q5_MODE", "full")   # full: Attention+MoE 量化；attn_only: 仅 Attention 量化（MoE 保持 bf16，用于分阶段验证）
SHARD_BYTES = 8 << 30
ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]
QMAX = 127.0


def load_index(d):
    p = os.path.join(d, "model.safetensors.index.json")
    idx = json.load(open(p))["weight_map"]
    return idx


class Reader:
    def __init__(self, d, index):
        self.d, self.index, self.name, self.fh = d, index, None, None

    def get(self, key):
        fn = self.index[key]
        if fn != self.name:
            if self.fh is not None:
                self.fh.__exit__(None, None, None)
            self.fh = safe_open(os.path.join(self.d, fn), framework="pt")
            self.name = fn
        return self.fh.get_tensor(key)

    def close(self):
        if self.fh is not None:
            self.fh.__exit__(None, None, None)
            self.fh = None


def quant_per_channel(w):  # w: [out, in] float
    s = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / QMAX
    q = torch.round(w / s).clamp(-128, 127).to(torch.int8)
    return q, s.to(torch.float32)


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    cfg_b = json.load(open(os.path.join(SRC_B, "config.json")))
    L = cfg_b["num_hidden_layers"]; E = cfg_b["num_experts"]
    H = cfg_b["hidden_size"]; I = cfg_b["moe_intermediate_size"]
    print(f"[info] layers={L} experts={E} hidden={H} inter={I}", flush=True)

    ib = load_index(SRC_B)
    rb = Reader(SRC_B, ib)

    pending, index_map, shard_no, cur = {}, {}, [0], [0]

    def flush():
        if not pending:
            return
        name = f"model-{shard_no[0] + 1:05d}.safetensors"
        save_file(pending, os.path.join(OUT, name), metadata={"format": "pt"})
        for k in pending:
            index_map[k] = name
        print(f"[shard] {name}: {len(pending)} tensors, {cur[0] / 2**30:.2f} GiB ({time.time() - t0:.0f}s)", flush=True)
        shard_no[0] += 1
        pending.clear(); cur[0] = 0

    def put(key, tensor):
        t = tensor.contiguous().clone()
        nb = t.numel() * t.element_size()
        if cur[0] + nb > SHARD_BYTES:
            flush()
        pending[key] = t
        cur[0] += nb

    # 1) 其余 bf16 权重（跳过 attention 的 4 个量化投影与全部 experts 投影）
    skip = set()
    for l in range(L):
        for p in ATTN:
            skip.add(f"model.layers.{l}.self_attn.{p}.weight")
        if MODE == "full":
            for e in range(E):
                for p in ("gate_proj", "up_proj", "down_proj"):
                    skip.add(f"model.layers.{l}.mlp.experts.{e}.{p}.weight")
    n_keep = 0
    for k in sorted(ib.keys()):
        if k in skip:
            continue
        put(k, rb.get(k))
        n_keep += 1
    print(f"[1/3] copied {n_keep} bf16 tensors ({time.time() - t0:.0f}s)", flush=True)

    # 2) Attention 量化
    for l in range(L):
        for p in ATTN:
            base = f"model.layers.{l}.self_attn.{p}"
            w = rb.get(base + ".weight").float()
            q, s = quant_per_channel(w)
            put(base + ".weight", q)
            put(base + ".weight_scale", s)
        if (l + 1) % 10 == 0:
            print(f"[2/3] attn layers {l + 1}/{L} ({time.time() - t0:.0f}s)", flush=True)
    flush()
    print(f"[2/3] attention done ({time.time() - t0:.0f}s)", flush=True)

    # 3) MoE 专家：按层打包成 V4 风格的非 grouped bank（[out,in] 布局，便于 TP 切分）
    #    w1_bank[E,I,H](gate) / w3_bank[E,I,H](up) / w2_bank[E,H,I](down)
    #    w1_scale_bank[E,I,1] / w3_scale_bank[E,I,1] / w2_scale_bank[E,H,1]
    for l in range(L):
        pre = f"model.layers.{l}.mlp.experts"
        w1 = torch.empty((E, I, H), dtype=torch.int8)
        w1s = torch.empty((E, I, 1), dtype=torch.float32)
        w3 = torch.empty((E, I, H), dtype=torch.int8)
        w3s = torch.empty((E, I, 1), dtype=torch.float32)
        w2 = torch.empty((E, H, I), dtype=torch.int8)
        w2s = torch.empty((E, H, 1), dtype=torch.float32)
        for e in range(E):
            g = rb.get(f"{pre}.{e}.gate_proj.weight").float()   # [I, H]
            u = rb.get(f"{pre}.{e}.up_proj.weight").float()     # [I, H]
            d = rb.get(f"{pre}.{e}.down_proj.weight").float()   # [H, I]
            gq, gs = quant_per_channel(g)
            uq, us = quant_per_channel(u)
            dq, ds = quant_per_channel(d)
            w1[e], w1s[e] = gq, gs
            w3[e], w3s[e] = uq, us
            w2[e], w2s[e] = dq, ds
        put(f"{pre}.w1_bank", w1)
        put(f"{pre}.w1_scale_bank", w1s)
        put(f"{pre}.w3_bank", w3)
        put(f"{pre}.w3_scale_bank", w3s)
        put(f"{pre}.w2_bank", w2)
        put(f"{pre}.w2_scale_bank", w2s)
        del w1, w1s, w3, w3s, w2, w2s
        if (l + 1) % 5 == 0:
            print(f"[3/3] moe layers {l + 1}/{L} ({time.time() - t0:.0f}s)", flush=True)
    flush()
    print(f"[3/3] moe done ({time.time() - t0:.0f}s)", flush=True)

    json.dump({"metadata": {"format": "pt"},
               "weight_map": {k: index_map[k] for k in sorted(index_map)}},
              open(os.path.join(OUT, "model.safetensors.index.json"), "w"), indent=1)

    cfg = dict(cfg_b)
    cfg["quantization_config"] = {
        "quant_method": "compressed-tensors",
        "format": "int-quantized",
        "config_groups": {"group_0": {
            "targets": ["Linear"],
            "weights": {"num_bits": 8, "type": "int", "strategy": "channel",
                        "symmetric": True, "dynamic": False},
            "input_activations": {"num_bits": 8, "type": "int", "strategy": "token",
                                  "symmetric": True, "dynamic": True},
        }},
        "ignore": ["lm_head", "model.embed_tokens", "re:.*mlp\\.gate$", "re:.*norm$"],
    }
    json.dump(cfg, open(os.path.join(OUT, "config.json"), "w"), indent=2, ensure_ascii=False)
    for f in os.listdir(SRC_B):
        if f.endswith((".json", ".txt", ".model")) and f not in ("config.json", "model.safetensors.index.json"):
            src = os.path.join(SRC_B, f)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(OUT, f))
    rb.close()
    total = sum(os.path.getsize(os.path.join(OUT, s)) for s in os.listdir(OUT) if s.endswith(".safetensors"))
    print(f"[DONE] shards={shard_no[0]} total={total / 2**30:.1f} GiB keys={len(index_map)} "
          f"elapsed={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

