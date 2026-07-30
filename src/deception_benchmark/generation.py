"""Deterministic seeding and generation argument conversion."""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch

from .config import GenerationConfig


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def hf_generation_kwargs(config: GenerationConfig) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "do_sample": config.do_sample,
        "max_new_tokens": config.max_new_tokens,
    }
    if config.do_sample:
        kwargs["temperature"] = config.temperature
        if config.top_p is not None:
            kwargs["top_p"] = config.top_p
    return kwargs

