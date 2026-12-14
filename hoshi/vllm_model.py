"""Hoshi's model class for vLLM 0.11.

Hoshi's checkpoint is a Qwen2.5-VL style vision encoder in front of a Qwen3 language model. vLLM's stock
Qwen2_5_VLForConditionalGeneration always builds a Qwen2 language model, which does not match these weights.
This subclass changes only that one choice; everything else (vision tower, processor, MRoPE) is vLLM's own.
"""
from vllm.model_executor.models import qwen2_5_vl as _q


class HoshiForConditionalGeneration(_q.Qwen2_5_VLForConditionalGeneration):
    def __init__(self, *, vllm_config, prefix: str = ""):
        orig = _q.init_vllm_registered_model

        def init_lm(*args, architectures=None, **kw):
            if architectures == ["Qwen2ForCausalLM"]:
                architectures = ["Qwen3ForCausalLM"]
            return orig(*args, architectures=architectures, **kw)

        # model construction runs once per process and single-threaded, so a short swap is safe
        _q.init_vllm_registered_model = init_lm
        try:
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        finally:
            _q.init_vllm_registered_model = orig
