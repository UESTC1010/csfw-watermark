# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Hugging Face next-token sampling with token-consistent text delivery."""

from __future__ import annotations

import math
import inspect
from pathlib import Path
from typing import Sequence

from watermark import Distribution


class HFNextTokenModel:
    """A cached causal LM backend for :class:`ChainedSlidingWatermark`.

    ``top_k`` selects the most likely tokens whose continuation text can be
    decoded and re-encoded without changing its token IDs. This restriction is
    applied before the watermark's hard or soft sampling rule.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-7B-Instruct",
        top_k: int = 96,
        temperature: float = 1.0,
        device: str = "auto",
        local_files_only: bool = False,
    ):
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        try:
            import torch
            from huggingface_hub import snapshot_download
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Install the dependencies in requirements.txt first") from exc

        if device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = torch.device(device)
        if self.device.type not in {"cpu", "cuda", "mps"}:
            raise ValueError("device must be auto, cpu, cuda, cuda:N, or mps")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is not available on this machine")
        if self.device.type == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS is not available on this machine")

        dtype = torch.float32 if self.device.type == "cpu" else torch.float16
        self.torch = torch
        self.top_k = top_k
        self.temperature = float(temperature)
        # Resolve one immutable Hub revision for both model and tokenizer. New
        # Transformers versions no longer retain _commit_hash on tokenizers.
        if Path(model_name).is_dir():
            self.model_name = str(Path(model_name).resolve())
            self.revision = None
        else:
            self.model_name = model_name
            snapshot = snapshot_download(
                model_name, allow_patterns=["config.json"], local_files_only=local_files_only
            )
            self.revision = Path(snapshot).name
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, revision=self.revision,
            local_files_only=local_files_only, trust_remote_code=False
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            revision=self.revision,
            dtype=dtype,
            local_files_only=local_files_only,
            trust_remote_code=False,
        ).to(self.device)
        self.model.eval()
        self._cache_argument = (
            "cache" if "cache" in inspect.signature(self.model.forward).parameters else "past_key_values"
        )
        self.vocab_size = int(self.model.config.vocab_size)
        self._token_ids = set(self.tokenizer.get_vocab().values())
        self._special_ids = set(self.tokenizer.all_special_ids)
        self._prompt_ids: tuple[int, ...] | None = None
        self._last_prefix: tuple[int, ...] = ()
        self._past_key_values = None
        self._last_logits = None

    def encode_prompt(self, text: str) -> list[int]:
        """Encode a raw continuation prompt without adding a chat template."""
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def decode(self, token_ids: Sequence[int]) -> str:
        return self.tokenizer.decode(
            list(token_ids), skip_special_tokens=False, clean_up_tokenization_spaces=False
        )

    def start(self, prompt_ids: Sequence[int]) -> None:
        """Start a new generation and clear the previous generation's cache."""
        ids = tuple(prompt_ids)
        if not ids:
            raise ValueError("The prompt must contain at least one token")
        if any(isinstance(token, bool) or not isinstance(token, int) or token < 0 for token in ids):
            raise ValueError("Prompt token IDs must be nonnegative integers")
        if any(token >= self.vocab_size for token in ids):
            raise ValueError("A prompt token ID is outside the model vocabulary")
        self._prompt_ids = ids
        self._last_prefix = ()
        self._past_key_values = None
        self._last_logits = None

    def _logits(self, prefix: tuple[int, ...]):
        """Reuse the KV cache only when the caller extends its previous prefix."""
        if prefix == self._last_prefix and self._last_logits is not None:
            return self._last_logits
        extends_cache = (
            self._past_key_values is not None
            and len(prefix) > len(self._last_prefix)
            and prefix[: len(self._last_prefix)] == self._last_prefix
        )
        tail = prefix[len(self._last_prefix) :] if extends_cache else prefix
        past = self._past_key_values if extends_cache else None
        torch = self.torch
        input_ids = torch.tensor([tail], dtype=torch.long, device=self.device)
        attention_mask = torch.ones((1, len(prefix)), dtype=torch.long, device=self.device)
        with torch.inference_mode():
            result = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=True,
                **{self._cache_argument: past},
            )
        self._past_key_values = result.cache if hasattr(result, "cache") else result.past_key_values
        self._last_logits = result.logits[0, -1].float()
        self._last_prefix = prefix
        return self._last_logits

    def _roundtrips(self, token_ids: Sequence[int]) -> bool:
        text = self.decode(token_ids)
        encoded = self.tokenizer.encode(text, add_special_tokens=False)
        return list(encoded) == list(token_ids)

    def distribution(self, prefix: Sequence[int]) -> Distribution:
        """Return the base distribution supplied to the watermark scheduler."""
        if self._prompt_ids is None:
            raise RuntimeError("Call start(prompt_ids) before requesting a distribution")
        prefix = tuple(prefix)
        if prefix[: len(self._prompt_ids)] != self._prompt_ids:
            raise ValueError("The generation prefix does not begin with the canonical prompt")
        continuation = list(prefix[len(self._prompt_ids) :])
        if continuation and not self._roundtrips(continuation):
            raise ValueError("The continuation token IDs do not round-trip through the tokenizer")

        torch = self.torch
        scores = self._logits(prefix) / self.temperature
        if torch.isnan(scores).any().item() or torch.isposinf(scores).any().item():
            raise RuntimeError("The model produced invalid next-token logits")

        # Search in probability order. Most calls need only the first chunk;
        # wider searches handle byte fragments or unsupported padded token IDs.
        count = scores.numel()
        pool = min(count, max(2 * self.top_k, 64))
        checked: set[int] = set()
        selected: list[int] = []
        while True:
            values, ids = torch.topk(scores, k=pool, sorted=True)
            for token, value in zip(ids.tolist(), values.tolist()):
                if token in checked:
                    continue
                checked.add(token)
                if not math.isfinite(value):
                    continue
                if token in self._special_ids or token not in self._token_ids:
                    continue
                if self._roundtrips(continuation + [token]):
                    selected.append(token)
                    if len(selected) == self.top_k:
                        break
            if len(selected) == self.top_k or pool == count:
                break
            pool = min(count, pool * 2)

        if not selected:
            raise RuntimeError(
                "No next token preserves text/token consistency for this tokenizer and prefix"
            )
        probabilities = torch.softmax(scores[selected], dim=-1).tolist()
        return Distribution(selected, probabilities, self.vocab_size)
