"""Official chat-template rendering with explicit Qwen thinking-mode tracking."""

from __future__ import annotations

from typing import Any


def render_chat(
    tokenizer: Any,
    messages: list[dict[str, str]],
    model_id: str,
    enable_thinking: bool | None = None,
) -> tuple[str, bool | None]:
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError(f"{model_id} tokenizer has no official chat template")
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    applied: bool | None = None
    if model_id == "Qwen/Qwen3-8B" and enable_thinking is not None:
        try:
            rendered = tokenizer.apply_chat_template(
                messages, enable_thinking=enable_thinking, **kwargs
            )
            applied = enable_thinking is False
            return rendered, applied
        except TypeError:
            applied = False
    return tokenizer.apply_chat_template(messages, **kwargs), applied

