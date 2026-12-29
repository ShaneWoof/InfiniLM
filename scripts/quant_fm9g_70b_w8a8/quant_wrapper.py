# -*- coding: utf-8 -*-
"""msmodelslim quant 启动包装（FM-9G-70B）：
1) FM9G 不在 msmodelslim 的 entry_points 注册表里，CLI 会退回 default 适配器（tokenizer 无 pad_token 会报错），
   这里把 PluginModelFactory.create 对 fm9g 别名的请求转给自写的 Fm9gAdapterLoader；
2) 可选：限制每张 NPU 的可用显存上限（Q4_PER_NPU_GIB，0 表示不限制）。
"""
import os, sys
PER_NPU_GIB = int(os.environ.get("Q4_PER_NPU_GIB", "0"))
FM9G_ALIASES = {"fm9g", "FM-9G-70B", "FM9G_70B_SFT_MHA"}

def _install_patch():
    # FM9G 的 modeling 按 transformers 4.41 写的，调用了 4.5x 已删除的 Cache.get_usable_length；在内存里补回等价方法，不改权重目录
    from transformers.cache_utils import Cache
    if not hasattr(Cache, "get_usable_length"):
        def _get_usable_length(self, new_seq_length, layer_idx=0):
            return self.get_seq_length(layer_idx)
        Cache.get_usable_length = _get_usable_length
        print("[fm9g_quant_wrapper] Cache.get_usable_length patched", flush=True)
    if PER_NPU_GIB > 0:
        import transformers.modeling_utils as tmu
        import transformers.integrations.accelerate as tia
        orig = getattr(tia, "get_max_memory", None) or getattr(tmu, "get_max_memory")
        def _capped(max_memory=None):
            m = orig(max_memory)
            for k in list(m.keys()):
                if isinstance(k, int):
                    m[k] = min(m[k], PER_NPU_GIB << 30)
            print(f"[fm9g_quant_wrapper] max_memory(capped) = { {k: (v >> 30) if isinstance(k, int) else v for k, v in m.items()} }", flush=True)
            return m
        for mod in (tmu, tia):
            if hasattr(mod, "get_max_memory"):
                setattr(mod, "get_max_memory", _capped)
    from msmodelslim.model.plugin_factory.plugin_model_factory import PluginModelFactory
    _orig_create = PluginModelFactory.create
    def _create(self, model_type, model_path, trust_remote_code=False):
        if model_type in FM9G_ALIASES:
            from msmodelslim.model.fm9g.model_adapter import Fm9gAdapterLoader
            print(f"[fm9g_quant_wrapper] use Fm9gAdapterLoader for model_type={model_type}", flush=True)
            return Fm9gAdapterLoader().load(model_type=model_type, model_path=model_path, trust_remote_code=trust_remote_code)
        return _orig_create(self, model_type, model_path, trust_remote_code)
    PluginModelFactory.create = _create

_install_patch()
from msmodelslim.cli.__main__ import main  # noqa: E402
sys.argv = ["msmodelslim"] + sys.argv[1:]
sys.exit(main())
