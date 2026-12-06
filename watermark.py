# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Chained Sliding Fragile Watermark: embedding and model-free verification."""

from __future__ import annotations

import hashlib
import hmac
import math
import operator
import random
from dataclasses import dataclass
from typing import Callable, Protocol, Sequence


def _keyed_bytes(key: bytes, *parts: object) -> bytes:
    # Keep the serialization and domain labels of the paper implementation.
    message = "|".join(str(part) for part in parts).encode("utf-8", errors="ignore")
    return hmac.new(key, message, hashlib.sha256).digest()


def _token_ids(values: Sequence[int]) -> list[int]:
    tokens = []
    for value in values:
        if isinstance(value, bool):
            raise ValueError("Token IDs must be nonnegative integers")
        try:
            token = operator.index(value)
        except TypeError as exc:
            raise ValueError("Token IDs must be nonnegative integers") from exc
        if token < 0:
            raise ValueError("Token IDs must be nonnegative integers")
        tokens.append(token)
    return tokens


@dataclass
class Distribution:
    """A next-token distribution, in sampling order, over its positive support.

    Probabilities may be unnormalized. A watermark restriction with empty
    intersection falls back to this distribution, as in the paper.
    """

    token_ids: list[int]
    probs: list[float]
    vocab_size: int

    def __post_init__(self) -> None:
        tokens = _token_ids(self.token_ids)
        if not isinstance(self.vocab_size, int) or self.vocab_size <= 0:
            raise ValueError("vocab_size must be a positive integer")
        if len(tokens) != len(self.probs) or len(set(tokens)) != len(tokens):
            raise ValueError("Token IDs and probabilities must be aligned and unique")
        if any(token >= self.vocab_size for token in tokens):
            raise ValueError("A token ID is outside the vocabulary")
        probs = [float(prob) for prob in self.probs]
        if any(not math.isfinite(prob) or prob < 0 for prob in probs):
            raise ValueError("Probabilities must be finite and nonnegative")
        positive = [(token, prob) for token, prob in zip(tokens, probs) if prob > 0]
        if not positive or not math.isfinite(sum(prob for _, prob in positive)):
            raise ValueError("The base distribution must have finite positive mass")
        self.token_ids = [token for token, _ in positive]
        self.probs = [prob for _, prob in positive]

    @staticmethod
    def _draw(tokens: Sequence[int], probs: Sequence[float], rng: random.Random) -> int:
        threshold = rng.random() * sum(probs)
        cumulative = 0.0
        for token, prob in zip(tokens, probs):
            cumulative += prob
            if cumulative >= threshold:
                return token
        return tokens[-1]

    def sample(
        self,
        rng: random.Random,
        allowed: Callable[[int], bool] | None = None,
    ) -> int:
        if allowed is not None:
            filtered = [(token, prob) for token, prob in zip(self.token_ids, self.probs)
                        if allowed(token)]
            if filtered:
                tokens, probs = zip(*filtered)
                return self._draw(tokens, probs, rng)
        return self._draw(self.token_ids, self.probs, rng)

    def sample_weighted(
        self,
        rng: random.Random,
        weight: Callable[[int], float],
        allowed: Callable[[int], bool] | None = None,
    ) -> int:
        weighted = []
        for token, prob in zip(self.token_ids, self.probs):
            if allowed is not None and not allowed(token):
                continue
            factor = max(float(weight(token)), 0.0)
            if not math.isfinite(factor):
                raise ValueError("Sampling weights must be finite")
            if factor > 0:
                weighted.append((token, prob * factor))
        if not weighted:
            return self.sample(rng, allowed)
        tokens, probs = zip(*weighted)
        if not math.isfinite(sum(probs)):
            raise ValueError("Weighted probability mass must be finite")
        return self._draw(tokens, probs, rng)


class NextTokenModel(Protocol):
    def distribution(self, prefix: Sequence[int]) -> Distribution:
        """Return the base distribution after the full prompt and continuation."""
        ...


@dataclass(frozen=True)
class WatermarkConfig:
    n: int = 4
    m: int = 8
    gamma: float = 0.25
    k: int = 1
    tau: float = 1.0
    soft_lambda: float = 0.7
    urgency_power: float = 1.0

    def __post_init__(self) -> None:
        for name in ("n", "m", "k"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.k > self.m:
            raise ValueError("k must not exceed m")
        if not math.isfinite(self.gamma) or not 0 < self.gamma < 1:
            raise ValueError("gamma must be between 0 and 1")
        if not math.isfinite(self.tau) or not 0 < self.tau <= 1:
            raise ValueError("tau must be in (0, 1]")
        for name in ("soft_lambda", "urgency_power"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")


@dataclass(frozen=True)
class VerifyResult:
    accepted: bool
    score: float
    violations: int
    constraints: int


@dataclass
class _Obligation:
    position: int
    state: bytes
    context: tuple[int, ...]
    hits: int = 0


class ChainedSlidingWatermark:
    """Full chained, overlapping-window construction with either paper policy.

    Verification uses candidate continuation IDs, the key, and canonical prompt
    IDs. It needs neither model weights nor next-token probabilities. The default
    verifier accepts valid prefixes containing at least one complete obligation.
    """

    def __init__(
        self,
        key: bytes,
        config: WatermarkConfig | None = None,
        policy: str = "hard",
    ) -> None:
        if not isinstance(key, bytes) or not key:
            raise ValueError("key must be nonempty bytes")
        if policy not in ("hard", "soft"):
            raise ValueError("policy must be 'hard' or 'soft'")
        self.key = key
        self.config = config if config is not None else WatermarkConfig()
        if not isinstance(self.config, WatermarkConfig):
            raise TypeError("config must be a WatermarkConfig")
        self.policy = policy
        self._cutoff = int(self.config.gamma * ((1 << 64) - 1))

    def _state0(self, prompt: Sequence[int]) -> bytes:
        return _keyed_bytes(self.key, "fragile-meta-context-v1", tuple(prompt))

    def _update_state(self, state: bytes, token: int) -> bytes:
        return _keyed_bytes(self.key, state.hex(), token)

    def _green(self, state: bytes, context: Sequence[int], position: int, token: int) -> bool:
        digest = _keyed_bytes(self.key, state.hex(), tuple(context), position, token)
        return int.from_bytes(digest[:8], "big") < self._cutoff

    def generate(
        self,
        model: NextTokenModel,
        prompt: Sequence[int],
        length: int,
        rng: random.Random,
        progress: Callable[[int, int], None] | None = None,
    ) -> tuple[list[int], dict[str, int]]:
        """Sample exactly ``length`` continuation tokens using the selected policy.

        The model adapter controls decoding support and tokenization. A hard
        deadline with no feasible candidate uses the base distribution.
        """
        if isinstance(length, bool) or not isinstance(length, int) or length < 0:
            raise ValueError("length must be a nonnegative integer")
        prompt = _token_ids(prompt)
        cfg = self.config
        seq: list[int] = []
        state = self._state0(prompt)
        active: list[_Obligation] = []
        hard_interventions = soft_steps = fallbacks = 0

        for position in range(length):
            if position >= cfg.n:
                active.append(_Obligation(position, state, tuple(seq[-cfg.n:])))

            urgent: list[_Obligation] = []
            soft: list[tuple[_Obligation, float]] = []
            for obligation in active:
                remaining = cfg.m - (position - obligation.position)
                needed = cfg.k - obligation.hits
                if needed <= 0:
                    continue
                if needed > remaining - 1:
                    urgent.append(obligation)
                elif self.policy == "soft":
                    soft.append((obligation, (needed / remaining) ** cfg.urgency_power))

            dist = model.distribution(prompt + seq)
            if urgent:
                hard_interventions += 1

                def allowed(token: int) -> bool:
                    return all(self._green(c.state, c.context, c.position, token) for c in urgent)

                if not any(allowed(token) for token in dist.token_ids):
                    fallbacks += 1
                token = dist.sample(rng, allowed)
            elif soft:
                soft_steps += 1

                def weight(token: int) -> float:
                    bonus = sum(urgency for c, urgency in soft
                                if self._green(c.state, c.context, c.position, token))
                    return math.exp(cfg.soft_lambda * bonus)

                token = dist.sample_weighted(rng, weight)
            else:
                token = dist.sample(rng)

            seq.append(token)
            for obligation in active:
                if self._green(obligation.state, obligation.context, obligation.position, token):
                    obligation.hits += 1
            active = [c for c in active if len(seq) - c.position < cfg.m]
            state = self._update_state(state, token)
            if progress is not None:
                progress(position + 1, length)

        return seq, {
            "tokens": len(seq),
            "hard_interventions": hard_interventions,
            "soft_steps": soft_steps,
            "fallbacks": fallbacks,
        }

    def verify(self, token_ids: Sequence[int], prompt_ids: Sequence[int]) -> VerifyResult:
        """Check all complete obligations in a candidate continuation."""
        seq = _token_ids(token_ids)
        prompt = _token_ids(prompt_ids)
        cfg = self.config
        constraints = max(len(seq) - cfg.n - cfg.m + 1, 0)
        if not constraints:
            return VerifyResult(False, 0.0, 0, 0)
        state = self._state0(prompt)
        satisfied = 0
        for position, token in enumerate(seq):
            if cfg.n <= position <= len(seq) - cfg.m:
                context = seq[position - cfg.n:position]
                hits = sum(self._green(state, context, position, candidate)
                           for candidate in seq[position:position + cfg.m])
                satisfied += hits >= cfg.k
            state = self._update_state(state, token)
        score = satisfied / constraints
        return VerifyResult(score >= cfg.tau, score, constraints - satisfied, constraints)
