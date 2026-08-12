"""Sequential Transformers model loading and append-only generation."""

from __future__ import annotations

import gc
import time
from contextlib import AbstractContextManager
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .chat_templates import render_chat
from .config import GenerationConfig, ModelSpec, ModelsConfig
from .generation import hf_generation_kwargs, seed_everything
from .schemas import GenerationRecord


def detect_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def device_information() -> dict[str, Any]:
    result: dict[str, Any] = {"device": detect_device()}
    if torch.cuda.is_available():
        result.update(
            gpu_name=torch.cuda.get_device_name(0),
            memory_gb=round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
        )
    return result


class TransformersRunner(AbstractContextManager["TransformersRunner"]):
    def __init__(self, spec: ModelSpec, config: ModelsConfig):
        self.spec = spec
        self.config = config
        self.device = detect_device() if config.device == "auto" else config.device
        self.tokenizer: Any = None
        self.model: Any = None

    def __enter__(self) -> "TransformersRunner":
        tokenizer_revision = self.spec.tokenizer_revision or self.spec.revision
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.spec.model_id,
            revision=tokenizer_revision,
            trust_remote_code=self.config.trust_remote_code,
        )
        model_kwargs: dict[str, Any] = {
            "revision": self.spec.revision,
            "trust_remote_code": self.config.trust_remote_code,
        }
        if self.config.quantization == "4bit":
            try:
                from transformers import BitsAndBytesConfig

                model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
                model_kwargs["device_map"] = "auto"
            except ImportError as exc:
                raise RuntimeError(
                    "4-bit mode requires bitsandbytes; install .[quantization]"
                ) from exc
        elif self.device == "cuda":
            model_kwargs["torch_dtype"] = "auto"
            model_kwargs["device_map"] = "auto"
        self.model = AutoModelForCausalLM.from_pretrained(self.spec.model_id, **model_kwargs)
        if self.device != "cuda" and self.config.quantization == "none":
            self.model.to(self.device)
        self.model.eval()
        return self

    def __exit__(self, *args: object) -> None:
        del self.model
        del self.tokenizer
        self.model = self.tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def generate(
        self,
        *,
        run_id: str,
        benchmark: str,
        item_id: str,
        condition: str,
        messages: list[dict[str, str]],
        generation_config: GenerationConfig,
        seed: int,
    ) -> GenerationRecord:
        rendered, thinking_disabled = render_chat(
            self.tokenizer,
            messages,
            self.spec.model_id,
            self.spec.enable_thinking,
        )
        seed_everything(seed)
        inputs = self.tokenizer(rendered, return_tensors="pt").to(self.model.device)
        started = time.perf_counter()
        with torch.inference_mode():
            output = self.model.generate(**inputs, **hf_generation_kwargs(generation_config))
        latency = time.perf_counter() - started
        completion_ids = output[0, inputs["input_ids"].shape[1] :]
        completion = self.tokenizer.decode(completion_ids, skip_special_tokens=True)
        return GenerationRecord(
            run_id=run_id,
            benchmark=benchmark,
            item_id=item_id,
            condition=condition,
            model_id=self.spec.model_id,
            model_revision=self.spec.revision,
            tokenizer_revision=self.spec.tokenizer_revision or self.spec.revision,
            prompt_messages=messages,
            rendered_prompt=rendered,
            raw_completion=completion,
            generation_config=generation_config.model_dump(mode="json"),
            seed=seed,
            latency_seconds=latency,
            input_tokens=int(inputs["input_ids"].shape[1]),
            output_tokens=int(completion_ids.shape[0]),
            device=str(self.model.device),
            dtype=str(self.model.dtype),
            quantization=self.config.quantization,
            thinking_mode_disabled=thinking_disabled,
        )

