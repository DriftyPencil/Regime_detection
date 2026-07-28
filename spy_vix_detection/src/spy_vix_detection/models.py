"""Two-state Gaussian HMM for SPY/VIX market-regime detection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

from .math_utils import logsumexp, normalize_log_probs, normalize_probs


Observation = list[float]


@dataclass(frozen=True)
class MarketRegimeSpec:
    """Gaussian emission profile for one market regime."""

    name: str
    means: tuple[float, ...]
    variances: tuple[float, ...]
    risk_score: float
    description: str = ""

    def emission_log_prob(self, observation: Observation) -> float:
        if len(observation) != len(self.means):
            raise ValueError(
                f"Observation has {len(observation)} features, expected {len(self.means)} for {self.name}"
            )

        total = 0.0
        for value, mean, variance in zip(observation, self.means, self.variances, strict=True):
            safe_variance = max(variance, 1.0e-9)
            diff = value - mean
            total += -0.5 * (math.log(2.0 * math.pi * safe_variance) + (diff * diff) / safe_variance)
        return total


@dataclass(frozen=True)
class MarketRegimeEstimate:
    """One online HMM estimate for a market observation."""

    step: int
    regime: str
    probabilities: dict[str, float]
    log_likelihood_increment: float
    cumulative_log_likelihood: float
    risk_score: float
    anomaly_score: float


class GaussianMarketHMM:
    """Online forward-filtering HMM with diagonal Gaussian emissions."""

    def __init__(
        self,
        regimes: Iterable[MarketRegimeSpec],
        transition_matrix: list[list[float]],
        initial_probabilities: list[float] | None = None,
    ) -> None:
        self.regimes = list(regimes)
        if not self.regimes:
            raise ValueError("At least one regime is required")
        self.transition_matrix = [normalize_probs(row) for row in transition_matrix]
        self._validate_transition_matrix()

        if initial_probabilities is None:
            initial_probabilities = [1.0 / len(self.regimes) for _ in self.regimes]
        self.initial_probabilities = normalize_probs(initial_probabilities)
        if len(self.initial_probabilities) != len(self.regimes):
            raise ValueError("Initial probabilities must match number of regimes")

        self.reset()

    @property
    def regime_names(self) -> list[str]:
        return [regime.name for regime in self.regimes]

    def reset(self) -> None:
        self._posterior = list(self.initial_probabilities)
        self._cumulative_log_likelihood = 0.0
        self._step = 0

    def step(self, observation: Observation) -> MarketRegimeEstimate:
        predictive_log_probs: list[float] = []
        for target_index, regime in enumerate(self.regimes):
            transition_terms = []
            for source_index, source_probability in enumerate(self._posterior):
                transition_probability = max(self.transition_matrix[source_index][target_index], 1.0e-300)
                transition_terms.append(math.log(max(source_probability, 1.0e-300)) + math.log(transition_probability))
            predictive_log_prob = logsumexp(transition_terms)
            predictive_log_probs.append(predictive_log_prob + regime.emission_log_prob(observation))

        posterior, log_likelihood_increment = normalize_log_probs(predictive_log_probs)
        self._posterior = posterior
        self._cumulative_log_likelihood += log_likelihood_increment
        best_index = max(range(len(posterior)), key=posterior.__getitem__)

        estimate = MarketRegimeEstimate(
            step=self._step,
            regime=self.regimes[best_index].name,
            probabilities=self._probability_map(posterior),
            log_likelihood_increment=log_likelihood_increment,
            cumulative_log_likelihood=self._cumulative_log_likelihood,
            risk_score=self._expected_risk_score(posterior),
            anomaly_score=max(0.0, -log_likelihood_increment),
        )
        self._step += 1
        return estimate

    def filter(self, observations: Iterable[Observation]) -> list[MarketRegimeEstimate]:
        self.reset()
        return [self.step(list(observation)) for observation in observations]

    def _probability_map(self, posterior: list[float]) -> dict[str, float]:
        return {regime.name: posterior[index] for index, regime in enumerate(self.regimes)}

    def _expected_risk_score(self, posterior: list[float]) -> float:
        return sum(probability * regime.risk_score for probability, regime in zip(posterior, self.regimes, strict=True))

    def _validate_transition_matrix(self) -> None:
        count = len(self.regimes)
        if len(self.transition_matrix) != count:
            raise ValueError("Transition matrix must have one row per regime")
        for row in self.transition_matrix:
            if len(row) != count:
                raise ValueError("Transition matrix must be square")
