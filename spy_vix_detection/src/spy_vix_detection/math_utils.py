"""Numerical helpers for dependency-free HMM filtering."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence


LOG_ZERO = -1.0e300


def logsumexp(values: Sequence[float]) -> float:
    if not values:
        return LOG_ZERO
    maximum = max(values)
    if maximum <= LOG_ZERO / 2:
        return LOG_ZERO
    return maximum + math.log(sum(math.exp(value - maximum) for value in values))


def normalize_log_probs(log_probs: Sequence[float]) -> tuple[list[float], float]:
    normalizer = logsumexp(log_probs)
    if normalizer <= LOG_ZERO / 2:
        return [1.0 / len(log_probs) for _ in log_probs], LOG_ZERO
    return [math.exp(value - normalizer) for value in log_probs], normalizer


def normalize_probs(values: Sequence[float]) -> list[float]:
    total = sum(max(0.0, value) for value in values)
    if total <= 0.0:
        return [1.0 / len(values) for _ in values]
    return [max(0.0, value) / total for value in values]


def sample_categorical(probs: Sequence[float], rng: random.Random) -> int:
    threshold = rng.random()
    cumulative = 0.0
    for index, probability in enumerate(probs):
        cumulative += probability
        if threshold <= cumulative:
            return index
    return len(probs) - 1
