"""Registers Hoshi's model class with vLLM.

vLLM calls register() in every process it starts (entry point group "vllm.general_plugins", see pyproject.toml),
so the engine's worker processes know the class too. Calling it twice is harmless.
"""
ARCH = "HoshiForConditionalGeneration"


def register() -> None:
    from vllm import ModelRegistry
    if ARCH not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(ARCH, "hoshi.vllm_model:HoshiForConditionalGeneration")


def engine_overrides() -> dict:
    """engine arguments that select Hoshi's model class for a Hoshi checkpoint"""
    register()
    return {"hf_overrides": {"architectures": [ARCH]}}
