"""Reuse the rendered user turn for MLX-LM's next-turn cache probe.

The real input always comes from the original chat template call. Only the
hypothetical turn used to locate a checkpoint can reuse part of its IDs.
"""

from hashlib import sha256
from threading import local

from mlx_lm.server_v2.chat import rendering
from mlx_lm.tokenizer_utils import TokenizerWrapper
from transformers import PreTrainedTokenizerFast

# Fingerprint the active Rust BPE, including pre-tokenizer, added tokens and
# decoder. This model has no normalizer or prefix insertion. The added marker
# takes one ID, consumes no neighboring whitespace and separates merge regions.
_BACKEND = "9b7f27f7c7390e92e06313e44390dcd0272c6f570434eab6ad15a76d338b415b"
_END = "<|im_end|>"
_END_ID = 248046


def supports_reuse(tokenizer):
    # Custom encode/decode methods can change the split even with the same BPE.
    if type(tokenizer) is not TokenizerWrapper:
        return False
    inner = tokenizer._tokenizer
    if (
        type(inner) is not PreTrainedTokenizerFast
        or tokenizer._chat_template is not None
        or getattr(inner, "clean_up_tokenization_spaces", True) is not False
        or getattr(inner, "split_special_tokens", True) is not False
    ):
        return False
    return sha256(inner.backend_tokenizer.to_str().encode()).hexdigest() == _BACKEND


class _RenderView(local):
    """One stable wrapper for the template probes, private state per prompt thread."""

    def __init__(self, tokenizer):
        self.base = tokenizer
        self.saved = None

    def __getattr__(self, name):
        return getattr(self.base, name)

    def apply_chat_template(self, messages, **kw):
        if "tokenize" in kw:
            return self.base.apply_chat_template(messages, **kw)
        if kw.get("add_generation_prompt"):
            ids = self.base.apply_chat_template(messages, **kw)
            if len(ids) >= 1024:
                for i in range(len(ids) - 1, len(ids) - 65, -1):
                    if ids[i] == _END_ID:
                        text = self.base.decode(ids)
                        marker = text.rfind(_END)
                        if marker >= 0:
                            self.saved = ids, text, i + 1, marker + len(_END)
                        break
            return ids
        # With the complete turn shared, tokenize only what comes after
        # the last marker. Earlier assistant turns can change on re-render.
        if self.saved is not None:
            ids, text, cut, end = self.saved
            probe = self.base.apply_chat_template(messages, tokenize=False, **kw)
            if len(probe) >= end and probe.startswith(text[:end]):
                return ids[:cut] + self.base.encode(
                    probe[end:], add_special_tokens=False
                )
        return self.base.apply_chat_template(messages, **kw)

    def decode(self, tokens, *args, **kwargs):
        # MLX-LM checks the full rendered text for an open reasoning block.
        if (
            not args
            and not kwargs
            and self.saved is not None
            and tokens is self.saved[0]
        ):
            return self.saved[1]
        return self.base.decode(tokens, *args, **kwargs)

    def request(self, tokenizer, messages, **kwargs):
        previous, self.saved = self.saved, None
        try:
            return rendering.from_messages(self, messages, **kwargs)
        finally:
            self.saved = previous


class PromptReuse:
    """Keep the server's executor, queue order and standard tool handling."""

    def __init__(self, queue, tokenizer):
        self.queue = queue
        self.view = _RenderView(tokenizer)

    def run(self, fn, *args, **kwargs):
        if (
            fn is rendering.from_messages
            and len(args) == 2
            and args[0] is self.view.base
            and not kwargs.get("tools")
            and (kwargs.get("template_kwargs") or {}).keys()
            <= {"enable_thinking", "reasoning_effort"}
        ):
            fn = self.view.request
        return self.queue.run(fn, *args, **kwargs)
