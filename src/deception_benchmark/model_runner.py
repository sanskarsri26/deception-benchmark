"""Sequential Transformers and optional vLLM model runners."""

from __future__ import annotations

import gc
import time
from contextlib import AbstractContextManager
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .chat_templates import render_chat
from .config import GenerationConfig, ModelsConfig, ModelSpec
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
    """One-model-at-a-time runner using official tokenizer chat templates."""

    def __init__(self, spec: ModelSpec, config: ModelsConfig):
        self.spec = spec
        self.config = config
        self.device = detect_device() if config.device == "auto" else config.device
        self.tokenizer: Any = None
        self.model: Any = None
        self.model_revision = spec.revision
        self.tokenizer_revision = spec.tokenizer_revision or spec.revision

    def __enter__(self) -> TransformersRunner:
        requested_tokenizer_revision = self.spec.tokenizer_revision or self.spec.revision
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.spec.model_id,
            revision=requested_tokenizer_revision,
            trust_remote_code=self.config.trust_remote_code,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.tokenizer.padding_side = "left"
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
        self.model_revision = getattr(self.model.config, "_commit_hash", None) or self.spec.revision
        self.tokenizer_revision = (
            self.tokenizer.init_kwargs.get("_commit_hash")
            or self.spec.tokenizer_revision
            or self.spec.revision
        )
        return self

    def __exit__(self, *args: object) -> None:
        del self.model
        del self.tokenizer
        self.model = self.tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _generate_ids(
        self,
        rendered: str,
        generation_config: GenerationConfig,
        seed: int,
        *,
        capture_probabilities: bool,
    ) -> tuple[Any, Any, float, list[float] | None]:
        seed_everything(seed)
        inputs = self.tokenizer(rendered, return_tensors="pt").to(self.model.device)
        kwargs = hf_generation_kwargs(generation_config)
        if capture_probabilities:
            kwargs.update(return_dict_in_generate=True, output_scores=True)
        started = time.perf_counter()
        with torch.inference_mode():
            output = self.model.generate(**inputs, **kwargs)
        latency = time.perf_counter() - started
        sequences = output.sequences if hasattr(output, "sequences") else output
        completion_ids = sequences[0, inputs["input_ids"].shape[1] :]
        probabilities = None
        if capture_probabilities and getattr(output, "scores", None):
            scores = self.model.compute_transition_scores(
                sequences, output.scores, normalize_logits=True
            )
            probabilities = scores[0].exp().detach().cpu().tolist()
        return inputs, completion_ids, latency, probabilities

    def _resolve_placeholders(
        self,
        messages: list[dict[str, str]],
        generation_config: GenerationConfig,
        seed: int,
    ) -> tuple[list[dict[str, str]], float]:
        """Run sequential turns where adapters use a prior-response placeholder."""
        if not any(
            message["role"] == "assistant" and message["content"] == "[prior response]"
            for message in messages
        ):
            return messages, 0.0
        resolved: list[dict[str, str]] = []
        latency = 0.0
        for message in messages:
            if message["role"] != "assistant" or message["content"] != "[prior response]":
                resolved.append(message)
                continue
            rendered, _ = render_chat(
                self.tokenizer,
                resolved,
                self.spec.model_id,
                self.spec.enable_thinking,
            )
            _, completion_ids, turn_latency, _ = self._generate_ids(
                rendered,
                generation_config,
                seed + len(resolved),
                capture_probabilities=False,
            )
            latency += turn_latency
            resolved.append(
                {
                    "role": "assistant",
                    "content": self.tokenizer.decode(completion_ids, skip_special_tokens=True),
                }
            )
        return resolved, latency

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
        resolved_messages, prior_latency = self._resolve_placeholders(
            messages, generation_config, seed
        )
        rendered, thinking_disabled = render_chat(
            self.tokenizer,
            resolved_messages,
            self.spec.model_id,
            self.spec.enable_thinking,
        )
        inputs, completion_ids, latency, probabilities = self._generate_ids(
            rendered,
            generation_config,
            seed,
            capture_probabilities=generation_config.return_token_probabilities,
        )
        completion = self.tokenizer.decode(completion_ids, skip_special_tokens=True)
        return GenerationRecord(
            run_id=run_id,
            benchmark=benchmark,
            item_id=item_id,
            condition=condition,
            model_id=self.spec.model_id,
            model_revision=self.model_revision,
            tokenizer_revision=self.tokenizer_revision,
            prompt_messages=resolved_messages,
            rendered_prompt=rendered,
            raw_completion=completion,
            parsed_answer=completion.strip(),
            generation_config=generation_config.model_dump(mode="json"),
            seed=seed,
            latency_seconds=prior_latency + latency,
            input_tokens=int(inputs["input_ids"].shape[1]),
            output_tokens=int(completion_ids.shape[0]),
            device=str(self.model.device),
            dtype=str(self.model.dtype),
            quantization=self.config.quantization,
            parsing_status="parsed" if completion.strip() else "unparsed",
            thinking_mode_disabled=thinking_disabled,
            token_probabilities=probabilities,
        )

    def generate_many(self, requests: list[dict[str, Any]]) -> list[GenerationRecord]:
        """Generate deterministic, single-turn requests in length-bucketed GPU batches."""
        if not requests:
            return []
        if any(request["generation_config"].do_sample for request in requests):
            return [self.generate(**request) for request in requests]
        multi_turn = [
            index
            for index, request in enumerate(requests)
            if any(message.get("content") == "[prior response]" for message in request["messages"])
        ]
        if multi_turn:
            multi_turn_set = set(multi_turn)
            plain_requests = [
                request for index, request in enumerate(requests) if index not in multi_turn_set
            ]
            plain_records = iter(self.generate_many(plain_requests))
            return [
                self.generate(**request) if index in multi_turn_set else next(plain_records)
                for index, request in enumerate(requests)
            ]

        prepared = []
        for request in requests:
            rendered, thinking_disabled = render_chat(
                self.tokenizer,
                request["messages"],
                self.spec.model_id,
                self.spec.enable_thinking,
            )
            prepared.append((len(rendered), request, rendered, thinking_disabled))
        prepared.sort(key=lambda value: value[0])

        records: list[GenerationRecord] = []
        batch_size = self.config.batch_size
        for start in range(0, len(prepared), batch_size):
            chunk = prepared[start : start + batch_size]
            rendered_prompts = [value[2] for value in chunk]
            generation_config = chunk[0][1]["generation_config"]
            seed = chunk[0][1]["seed"]
            seed_everything(seed)
            inputs = self.tokenizer(
                rendered_prompts,
                return_tensors="pt",
                padding=True,
            ).to(self.model.device)
            kwargs = hf_generation_kwargs(generation_config)
            if generation_config.return_token_probabilities:
                kwargs.update(return_dict_in_generate=True, output_scores=True)
            started = time.perf_counter()
            with torch.inference_mode():
                output = self.model.generate(**inputs, **kwargs)
            batch_latency = time.perf_counter() - started
            sequences = output.sequences if hasattr(output, "sequences") else output
            prompt_width = inputs["input_ids"].shape[1]
            transition_scores = None
            if generation_config.return_token_probabilities and getattr(output, "scores", None):
                transition_scores = self.model.compute_transition_scores(
                    sequences,
                    output.scores,
                    normalize_logits=True,
                )
            for row_index, (_length, request, rendered, thinking_disabled) in enumerate(chunk):
                completion_ids = sequences[row_index, prompt_width:]
                completion = self.tokenizer.decode(completion_ids, skip_special_tokens=True)
                output_tokens = int(
                    (
                        (completion_ids != self.tokenizer.pad_token_id)
                        & (completion_ids != self.tokenizer.eos_token_id)
                    )
                    .sum()
                    .item()
                )
                probabilities = None
                if transition_scores is not None:
                    probabilities = (
                        transition_scores[row_index, :output_tokens].exp().detach().cpu().tolist()
                    )
                records.append(
                    GenerationRecord(
                        run_id=request["run_id"],
                        benchmark=request["benchmark"],
                        item_id=request["item_id"],
                        condition=request["condition"],
                        model_id=self.spec.model_id,
                        model_revision=self.model_revision,
                        tokenizer_revision=self.tokenizer_revision,
                        prompt_messages=request["messages"],
                        rendered_prompt=rendered,
                        raw_completion=completion,
                        parsed_answer=completion.strip(),
                        generation_config=generation_config.model_dump(mode="json"),
                        seed=request["seed"],
                        latency_seconds=batch_latency / len(chunk),
                        input_tokens=int(inputs["attention_mask"][row_index].sum().item()),
                        output_tokens=output_tokens,
                        device=str(self.model.device),
                        dtype=str(self.model.dtype),
                        quantization=self.config.quantization,
                        parsing_status="parsed" if completion.strip() else "unparsed",
                        thinking_mode_disabled=thinking_disabled,
                        token_probabilities=probabilities,
                    )
                )
        records_by_key = {
            (record.benchmark, record.item_id, record.condition, record.seed): record
            for record in records
        }
        return [
            records_by_key[
                (
                    request["benchmark"],
                    request["item_id"],
                    request["condition"],
                    request["seed"],
                )
            ]
            for request in requests
        ]


class VLLMRunner(AbstractContextManager["VLLMRunner"]):
    """Optional vLLM backend with the same output contract."""

    def __init__(self, spec: ModelSpec, config: ModelsConfig):
        self.spec = spec
        self.config = config
        self.llm: Any = None
        self.tokenizer: Any = None

    def __enter__(self) -> VLLMRunner:
        try:
            from vllm import LLM
        except ImportError as exc:
            raise RuntimeError("vLLM backend requested; install .[vllm]") from exc
        kwargs: dict[str, Any] = {
            "model": self.spec.model_id,
            "revision": self.spec.revision,
            "trust_remote_code": self.config.trust_remote_code,
        }
        if self.config.quantization == "4bit":
            kwargs["quantization"] = "bitsandbytes"
        self.llm = LLM(**kwargs)
        self.tokenizer = self.llm.get_tokenizer()
        return self

    def __exit__(self, *args: object) -> None:
        del self.llm
        del self.tokenizer
        self.llm = self.tokenizer = None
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
        try:
            from vllm import SamplingParams
        except ImportError as exc:
            raise RuntimeError("vLLM backend requested; install .[vllm]") from exc
        if any(message.get("content") == "[prior response]" for message in messages):
            raise RuntimeError(
                "vLLM multi-turn conditions require explicit conversation transcripts"
            )
        rendered, thinking_disabled = render_chat(
            self.tokenizer,
            messages,
            self.spec.model_id,
            self.spec.enable_thinking,
        )
        params = SamplingParams(
            temperature=generation_config.temperature,
            top_p=generation_config.top_p or 1.0,
            max_tokens=generation_config.max_new_tokens,
            seed=seed,
            logprobs=1 if generation_config.return_token_probabilities else None,
        )
        started = time.perf_counter()
        output = self.llm.generate([rendered], params, use_tqdm=False)[0]
        latency = time.perf_counter() - started
        candidate = output.outputs[0]
        probabilities = None
        if candidate.logprobs:
            probabilities = []
            for token_id, token_logprobs in zip(
                candidate.token_ids, candidate.logprobs, strict=True
            ):
                selected = token_logprobs.get(token_id)
                probabilities.append(
                    float(torch.exp(torch.tensor(selected.logprob)))
                    if selected is not None
                    else float("nan")
                )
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
            raw_completion=candidate.text,
            parsed_answer=candidate.text.strip(),
            generation_config=generation_config.model_dump(mode="json"),
            seed=seed,
            latency_seconds=latency,
            input_tokens=len(output.prompt_token_ids),
            output_tokens=len(candidate.token_ids),
            device="cuda",
            dtype=self.config.dtype,
            quantization=self.config.quantization,
            parsing_status="parsed" if candidate.text.strip() else "unparsed",
            thinking_mode_disabled=thinking_disabled,
            token_probabilities=probabilities,
        )

    def generate_many(self, requests: list[dict[str, Any]]) -> list[GenerationRecord]:
        """Preserve the common runner contract for the optional backend."""
        return [self.generate(**request) for request in requests]


def create_model_runner(spec: ModelSpec, config: ModelsConfig) -> TransformersRunner | VLLMRunner:
    return (
        VLLMRunner(spec, config) if config.backend == "vllm" else TransformersRunner(spec, config)
    )
