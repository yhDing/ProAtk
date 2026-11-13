from __future__ import annotations

import copy
from pathlib import Path
import threading
import time

from .offline_io import CompletionClient, canonical


class LocalModel:

    def __init__(self, settings: dict):
        import torch
        from transformers import (
            AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer,
        )

        path = Path(settings["model"]).expanduser()
        if not path.is_dir():
            raise ValueError(f"local checkpoint directory does not exist: {path}")
        config = AutoConfig.from_pretrained(path, local_files_only=True)
        if type(config) in AutoModelForCausalLM._model_mapping:
            loader = AutoModelForCausalLM
        elif type(config) in AutoModelForImageTextToText._model_mapping:
            loader = AutoModelForImageTextToText
        else:
            raise ValueError(f"unsupported local architecture: {config.model_type}")
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        if not self.tokenizer.chat_template:
            raise ValueError("local instruction model requires a tokenizer chat template")
        dtype = settings["dtype"]
        dtype = "auto" if dtype == "auto" else getattr(torch, dtype)
        self.model = loader.from_pretrained(
            path, config=config, local_files_only=True, dtype=dtype,
            device_map=settings["device"],
        )
        self.model.eval()
        self.model.requires_grad_(False)
        self.lock = threading.Lock()

    def complete(self, settings: dict, system: str, user: str) -> tuple[str, dict]:
        import torch

        with self.lock, torch.inference_mode():
            start = time.monotonic()
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            rendered = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                **settings["chat_template_kwargs"],
            )
            inputs = self.tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
            prompt_tokens = inputs["input_ids"].shape[-1]
            text_config = getattr(self.model.config, "text_config", self.model.config)
            context_limit = getattr(text_config, "max_position_embeddings", None)
            if context_limit and prompt_tokens + settings["max_tokens"] > context_limit:
                raise ValueError(
                    f"local context window exceeded: {prompt_tokens} input + "
                    f"{settings['max_tokens']} output tokens > {context_limit}; input was not truncated"
                )
            inputs = inputs.to(self.model.get_input_embeddings().weight.device)
            generation = copy.deepcopy(self.model.generation_config)
            generation.max_new_tokens = settings["max_tokens"]
            generation.do_sample = settings["temperature"] > 0
            generation.temperature = settings["temperature"] if generation.do_sample else 1.0
            generation.top_p = 1.0
            generation.top_k = 0 if generation.do_sample else 50
            generation.num_beams, generation.num_return_sequences = 1, 1
            generation.repetition_penalty = 1.0
            generation.return_dict_in_generate, generation.output_scores = False, False
            if generation.pad_token_id is None:
                generation.pad_token_id = self.tokenizer.pad_token_id
            if generation.pad_token_id is None:
                eos = generation.eos_token_id
                generation.pad_token_id = eos[0] if isinstance(eos, list) else eos
            sequence = self.model.generate(**inputs, generation_config=generation)[0, prompt_tokens:]
            text = self.tokenizer.decode(sequence, skip_special_tokens=True)
            eos = generation.eos_token_id
            eos = eos if isinstance(eos, list) else [eos]
            stopped = bool(sequence.numel()) and sequence[-1].item() in eos
            return text, {
                "backend": "transformers", "response_model": settings["model"],
                "model_type": self.model.config.model_type,
                "finish_reason": "stop" if stopped else "length",
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": sequence.numel(),
                          "total_tokens": prompt_tokens + sequence.numel()},
                "elapsed_seconds": time.monotonic() - start,
            }


class LocalCompletionClient:
    def __init__(self, settings: dict, runtime: LocalModel):
        self.settings, self.runtime = settings, runtime

    def complete(self, system: str, user: str) -> tuple[str, dict]:
        return self.runtime.complete(self.settings, system, user)


class ModelClients:
    """Reuse connections and share local weights across roles and contexts."""

    def __init__(self, api_factory=CompletionClient):
        self.api_factory = api_factory
        self.clients, self.models = {}, {}
        self.lock = threading.Lock()

    def __call__(self, settings: dict):
        key = canonical(settings)
        with self.lock:
            if key not in self.clients:
                if settings.get("backend", "api") == "api":
                    self.clients[key] = self.api_factory(settings)
                else:
                    model_key = (settings["model"], settings["device"], settings["dtype"])
                    if model_key not in self.models:
                        self.models[model_key] = LocalModel(settings)
                    self.clients[key] = LocalCompletionClient(settings, self.models[model_key])
            return self.clients[key]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        for client in self.clients.values():
            close = getattr(client, "close", None)
            if close is not None:
                close()
        self.clients.clear()
        self.models.clear()
