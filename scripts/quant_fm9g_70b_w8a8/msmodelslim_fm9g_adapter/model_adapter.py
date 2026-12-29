# -*- coding: UTF-8 -*-
"""FM-9G-70B（model_type=fm9g7b）msmodelslim 适配器。

与 Qwen2 的相同点：层命名（model.layers.N.self_attn.{q,k,v,o}_proj / mlp.{gate,up,down}_proj）、
q/k/v 带 bias、RMSNorm、RoPE、SwiGLU —— 因此直接继承 Qwen2 适配器（逐层 visit/forward、m4 子图映射全部复用）。
与 Qwen2 的不同点（本文件处理的适配）：
1) tokenizer 是自定义 FM9GTokenizer，词表里没有 Qwen2 的 '<|extra_0|>' / '<|endoftext|>'，
   原适配器把 pad/eos 写死成这两个 token 会直接报错；这里改为使用模型自带的 tokenizer，
   pad_token 为空时回退到 '<unk>'（id=0），eos 用模型自带的 '<|im_end|>'。
2) 其余（MHA 64 头无 GQA、rope_theta=1e6、无滑窗）不影响量化流程。
"""
from typing import List, Any
from msmodelslim.core.const import DeviceType
from msmodelslim.utils.security.model import SafeGenerator
from ..qwen2.model_adapter import Qwen2ModelAdapter
from ..qwen2.loader import Qwen2AdapterLoader


class Fm9gModelAdapter(Qwen2ModelAdapter):

    def get_model_pedigree(self) -> str:
        return 'qwen2'   # 结构与量化流程与 Qwen2 完全一致

    def _load_tokenizer(self, trust_remote_code=False):
        tok = SafeGenerator.get_tokenizer_from_pretrained(
            model_path=str(self.model_path),
            padding_side='left',
            trust_remote_code=trust_remote_code,
        )
        if tok.pad_token is None:
            tok.pad_token = tok.unk_token if tok.unk_token is not None else tok.eos_token
        return tok

    def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> List[Any]:
        return self._get_tokenized_data(dataset, device)

    def handle_dataset_by_batch(self, dataset: Any, batch_size: int, device: DeviceType = DeviceType.NPU) -> List[Any]:
        return self._get_batch_tokenized_data(calib_list=dataset, batch_size=batch_size, device=device)


class Fm9gAdapterLoader(Qwen2AdapterLoader):
    ADAPTER_CLASS_PATH = "msmodelslim.model.fm9g.model_adapter:Fm9gModelAdapter"
