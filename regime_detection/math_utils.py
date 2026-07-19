"""Small numerical helpers used by the online detectors."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence


LOG_ZERO = -1.0e300


def logsumexp(values: Sequence[float]) -> float:
    """Stable log(sum(exp(values)))."""

    if not values:
        return LOG_ZERO
    maximum = max(values)
    if maximum <= LOG_ZERO / 2:
        return LOG_ZERO
    return maximum + math.log(sum(math.exp(value - maximum) for value in values))


def normalize_log_probs(log_probs: Sequence[float]) -> tuple[list[float], float]:
    """Return normalized probabilities and the log normalizer."""

    normalizer = logsumexp(log_probs)
    if normalizer <= LOG_ZERO / 2:
        uniform = 1.0 / len(log_probs)
        return [uniform for _ in log_probs], LOG_ZERO
    return [math.exp(value - normalizer) for value in log_probs], normalizer


def normalize_probs(values: Sequence[float]) -> list[float]:
    """Normalize non-negative values, falling back to uniform if needed."""

    total = sum(max(0.0, value) for value in values)
    if total <= 0.0:
        return [1.0 / len(values) for _ in values]
    return [max(0.0, value) / total for value in values]


def sample_categorical(probs: Sequence[float], rng: random.Random) -> int:
    """Sample an index from a categorical distribution."""

    threshold = rng.random()
    cumulative = 0.0
    for index, probability in enumerate(probs):
        cumulative += probability
        if threshold <= cumulative:
            return index
    return len(probs) - 1


def weighted_choice(states: Sequence[int], weights: Sequence[float], rng: random.Random) -> int:
    """Sample one state index from weighted particles."""

    threshold = rng.random()
    cumulative = 0.0
    for state, weight in zip(states, weights, strict=True):
        cumulative += weight
        if threshold <= cumulative:
            return state
    return states[-1]


def systematic_resample(states: Sequence[int], weights: Sequence[float], rng: random.Random) -> list[int]:
    """Low-variance resampling for particle filters."""

    count = len(states)
    if count == 0:
        return []

    start = rng.random() / count
    positions = [start + i / count for i in range(count)]
    resampled: list[int] = []
    cumulative = 0.0
    source_index = 0

    for position in positions:
        while source_index < count - 1 and position > cumulative + weights[source_index]:
            cumulative += weights[source_index]
            source_index += 1
        resampled.append(states[source_index])

    return resampled
