# Copyright 2026 Blue Wolf Labs. Licensed under the Hoshi License (see LICENSE).
"""vLLM backend: one async engine per weight set, greedy decoding with an n-gram repeat ban."""
from __future__ import annotations

import uuid

from .protocol import MAX_MODEL_LEN, Decoding, as_rgb, chat_messages

try:  # vLLM is only needed for reading, not for importing the package
    from vllm.v1.sample.logits_processor.interface import BatchUpdate, LogitsProcessor, MoveDirectionality
except Exception:  # noqa: BLE001
    LogitsProcessor = object
    BatchUpdate = MoveDirectionality = None


class RepeatBan(LogitsProcessor):
    """Forbids a token that would complete an n-gram the request has already produced (n per request via
    SamplingParams.extra_args['no_repeat_ngram_size']; 0 or missing = off)."""

    def __init__(self, vllm_config=None, device=None, is_pin_memory=False):
        self.state: dict[int, list] = {}         # batch row -> [n, generated ids (live list), {prefix: {next ids}}, seen]

    def is_argmax_invariant(self) -> bool:
        return False

    def update_state(self, batch_update) -> None:
        if not batch_update:
            return
        for row in batch_update.removed:
            self.state.pop(row, None)
        for row, params, _prompt, generated in batch_update.added:
            n = 0
            extra = getattr(params, "extra_args", None)
            if isinstance(extra, dict) and extra.get("no_repeat_ngram_size") is not None:
                try:
                    n = max(0, int(extra["no_repeat_ngram_size"]))
                except (TypeError, ValueError):
                    n = 0
            self.state[row] = [n, generated, {}, 0]
        for a, b, how in batch_update.moved:
            sa, sb = self.state.pop(a, None), self.state.pop(b, None)
            if sa is not None:
                self.state[b] = sa
            if sb is not None and how == MoveDirectionality.SWAP:
                self.state[a] = sb

    def apply(self, logits):
        for row in range(len(logits)):
            st = self.state.get(row)
            if st is None or st[0] <= 0 or len(st[1]) < st[0]:
                continue
            n, ids, seen, done = st
            for end in range(max(done, n), len(ids) + 1):          # remember every n-gram generated so far
                seen.setdefault(tuple(ids[end - n:end - 1]), set()).add(ids[end - 1])
            st[3] = len(ids) + 1
            for tok in seen.get(tuple(ids[-n + 1:]), ()):        # (n = 1 never bans: the key is the whole output)
                logits[row][tok] = -float("inf")
        return logits


class Engine:
    """one set of weights in vLLM; ask() sends one image + instruction and returns the model's text"""

    def __init__(self, model_dir: str, gpu_memory_utilization: float = 0.9, max_model_len: int = MAX_MODEL_LEN, **engine_kw):
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM
        args = AsyncEngineArgs(model=model_dir, gpu_memory_utilization=gpu_memory_utilization,
                               logits_processors=[RepeatBan], max_model_len=max_model_len, **engine_kw)
        self.llm = AsyncLLM.from_engine_args(args)
        tok = self.llm.tokenizer
        self.tokenizer = tok.get_lora_tokenizer() if hasattr(tok, "get_lora_tokenizer") else tok
        self.max_tokens = self.llm.model_config.max_model_len

    async def ask(self, image, prompt: str, decoding: Decoding) -> str:
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind
        chat = self.tokenizer.apply_chat_template(chat_messages(prompt), tokenize=False, add_generation_prompt=True)
        kw = decoding.vllm_kwargs()
        kw["max_tokens"] = self.max_tokens
        sp = SamplingParams(**kw, skip_special_tokens=False, output_kind=RequestOutputKind.FINAL_ONLY)
        last = None
        async for out in self.llm.generate(prompt={"prompt": chat, "multi_modal_data": {"image": as_rgb(image)}},
                                           sampling_params=sp, request_id=uuid.uuid4().hex):
            last = out
        if last is None or not last.finished or not last.outputs:
            raise RuntimeError("no answer from the model")
        reason = last.outputs[0].finish_reason
        if reason not in ("stop", "length"):          # 'length': a cut-off reading is still returned
            raise RuntimeError(f"unexpected finish reason {reason}")
        return last.outputs[0].text

    def shutdown(self):
        try:
            self.llm.shutdown()
        except Exception:  # noqa: BLE001
            pass
