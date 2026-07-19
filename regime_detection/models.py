"""Hidden Markov Models and particle filtering for online regime detection."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Iterable

from .math_utils import LOG_ZERO, logsumexp, normalize_log_probs, normalize_probs, sample_categorical, systematic_resample


Observation = list[float]


@dataclass(frozen=True)
class RegimeSpec:
    """Emission profile for one traffic or threat regime.

    The implementation uses independent Gaussian emissions per feature. That is
    intentionally simple for online operation: it is fast, explainable, and easy
    to calibrate from service-level telemetry.
    """

    name: str
    means: tuple[float, ...]
    variances: tuple[float, ...]
    threat_score: float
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
class OnlineRegimeEstimate:
    """One online HMM filtering result."""

    step: int
    regime: str
    probabilities: dict[str, float]
    log_likelihood_increment: float
    cumulative_log_likelihood: float
    threat_score: float
    anomaly_score: float


@dataclass(frozen=True)
class ParticleFilterEstimate:
    """One online particle-filtering result."""

    step: int
    regime: str
    probabilities: dict[str, float]
    log_likelihood_increment: float
    cumulative_log_likelihood: float
    effective_sample_size: float
    degeneracy: float
    resampled: bool
    threat_score: float
    anomaly_score: float


class GaussianHMM:
    """Online HMM with known diagonal-Gaussian emissions.

    The model supports streaming operation through :meth:`step` and batch
    scoring through :meth:`filter`. In production, teams typically calibrate
    the means and variances from clean historical periods plus labeled incident
    windows, then let the forward algorithm produce low-latency posteriors.
    """

    def __init__(
        self,
        regimes: Iterable[RegimeSpec],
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

    @classmethod
    def sticky(
        cls,
        regimes: Iterable[RegimeSpec],
        stay_probability: float = 0.94,
        initial_probabilities: list[float] | None = None,
    ) -> "GaussianHMM":
        """Build a transition matrix where regimes are persistent by default."""

        regime_list = list(regimes)
        count = len(regime_list)
        if count < 2:
            raise ValueError("At least two regimes are required for a sticky HMM")
        if not 0.0 < stay_probability < 1.0:
            raise ValueError("stay_probability must be between 0 and 1")

        switch_probability = (1.0 - stay_probability) / (count - 1)
        transitions = []
        for source in range(count):
            row = [switch_probability for _ in range(count)]
            row[source] = stay_probability
            transitions.append(row)
        return cls(regime_list, transitions, initial_probabilities)

    @property
    def regime_names(self) -> list[str]:
        return [regime.name for regime in self.regimes]

    def reset(self) -> None:
        self._posterior = list(self.initial_probabilities)
        self._cumulative_log_likelihood = 0.0
        self._step = 0

    def step(self, observation: Observation) -> OnlineRegimeEstimate:
        """Consume one observation and return the filtered regime posterior."""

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
        probabilities = self._probability_map(posterior)
        estimate = OnlineRegimeEstimate(
            step=self._step,
            regime=self.regimes[best_index].name,
            probabilities=probabilities,
            log_likelihood_increment=log_likelihood_increment,
            cumulative_log_likelihood=self._cumulative_log_likelihood,
            threat_score=self._expected_threat_score(posterior),
            anomaly_score=max(0.0, -log_likelihood_increment),
        )
        self._step += 1
        return estimate

    def filter(self, observations: Iterable[Observation]) -> list[OnlineRegimeEstimate]:
        """Run online filtering over a sequence from a fresh initial state."""

        self.reset()
        return [self.step(list(observation)) for observation in observations]

    def score_log_likelihood(self, observations: Iterable[Observation]) -> float:
        """Return the HMM log-likelihood for a sequence."""

        estimates = self.filter(observations)
        if not estimates:
            return 0.0
        return estimates[-1].cumulative_log_likelihood

    def _probability_map(self, posterior: list[float]) -> dict[str, float]:
        return {regime.name: posterior[index] for index, regime in enumerate(self.regimes)}

    def _expected_threat_score(self, posterior: list[float]) -> float:
        return sum(probability * regime.threat_score for probability, regime in zip(posterior, self.regimes, strict=True))

    def _validate_transition_matrix(self) -> None:
        count = len(self.regimes)
        if len(self.transition_matrix) != count:
            raise ValueError("Transition matrix must have one row per regime")
        for row in self.transition_matrix:
            if len(row) != count:
                raise ValueError("Transition matrix must be square")


class ParticleFilter:
    """Sequential Monte Carlo detector over hidden traffic regimes."""

    def __init__(
        self,
        regimes: Iterable[RegimeSpec],
        transition_matrix: list[list[float]],
        initial_probabilities: list[float] | None = None,
        particle_count: int = 500,
        resample_threshold: float = 0.5,
        seed: int | None = None,
    ) -> None:
        self.regimes = list(regimes)
        if not self.regimes:
            raise ValueError("At least one regime is required")
        if particle_count <= 0:
            raise ValueError("particle_count must be positive")
        if not 0.0 < resample_threshold <= 1.0:
            raise ValueError("resample_threshold must be in (0, 1]")

        self.transition_matrix = [normalize_probs(row) for row in transition_matrix]
        if len(self.transition_matrix) != len(self.regimes):
            raise ValueError("Transition matrix must have one row per regime")
        for row in self.transition_matrix:
            if len(row) != len(self.regimes):
                raise ValueError("Transition matrix must be square")

        if initial_probabilities is None:
            initial_probabilities = [1.0 / len(self.regimes) for _ in self.regimes]
        self.initial_probabilities = normalize_probs(initial_probabilities)
        if len(self.initial_probabilities) != len(self.regimes):
            raise ValueError("Initial probabilities must match number of regimes")

        self.particle_count = particle_count
        self.resample_threshold = resample_threshold
        self.rng = random.Random(seed)
        self.reset()

    @classmethod
    def sticky(
        cls,
        regimes: Iterable[RegimeSpec],
        stay_probability: float = 0.94,
        initial_probabilities: list[float] | None = None,
        particle_count: int = 500,
        resample_threshold: float = 0.5,
        seed: int | None = None,
    ) -> "ParticleFilter":
        regime_list = list(regimes)
        count = len(regime_list)
        if count < 2:
            raise ValueError("At least two regimes are required for a sticky particle filter")
        switch_probability = (1.0 - stay_probability) / (count - 1)
        transitions = []
        for source in range(count):
            row = [switch_probability for _ in range(count)]
            row[source] = stay_probability
            transitions.append(row)
        return cls(
            regime_list,
            transitions,
            initial_probabilities=initial_probabilities,
            particle_count=particle_count,
            resample_threshold=resample_threshold,
            seed=seed,
        )

    @property
    def regime_names(self) -> list[str]:
        return [regime.name for regime in self.regimes]

    @property
    def resample_count(self) -> int:
        return self._resample_count

    def reset(self) -> None:
        self._particles = [
            sample_categorical(self.initial_probabilities, self.rng) for _ in range(self.particle_count)
        ]
        self._weights = [1.0 / self.particle_count for _ in range(self.particle_count)]
        self._cumulative_log_likelihood = 0.0
        self._step = 0
        self._resample_count = 0

    def step(self, observation: Observation) -> ParticleFilterEstimate:
        """Propagate, reweight, and optionally resample particles for one point."""

        propagated_particles: list[int] = []
        unnormalized_log_weights: list[float] = []

        for particle_state, particle_weight in zip(self._particles, self._weights, strict=True):
            next_state = sample_categorical(self.transition_matrix[particle_state], self.rng)
            propagated_particles.append(next_state)
            emission_log_prob = self.regimes[next_state].emission_log_prob(observation)
            unnormalized_log_weights.append(math.log(max(particle_weight, 1.0e-300)) + emission_log_prob)

        log_likelihood_increment = logsumexp(unnormalized_log_weights)
        if log_likelihood_increment <= LOG_ZERO / 2:
            normalized_weights = [1.0 / self.particle_count for _ in range(self.particle_count)]
        else:
            normalized_weights = [
                math.exp(weight - log_likelihood_increment) for weight in unnormalized_log_weights
            ]

        effective_sample_size = self._effective_sample_size(normalized_weights)
        degeneracy = 1.0 - (effective_sample_size / self.particle_count)
        posterior = self._posterior_from_particles(propagated_particles, normalized_weights)

        should_resample = effective_sample_size <= self.resample_threshold * self.particle_count
        if should_resample:
            self._particles = systematic_resample(propagated_particles, normalized_weights, self.rng)
            self._weights = [1.0 / self.particle_count for _ in range(self.particle_count)]
            self._resample_count += 1
        else:
            self._particles = propagated_particles
            self._weights = normalized_weights

        self._cumulative_log_likelihood += log_likelihood_increment
        best_index = max(range(len(posterior)), key=posterior.__getitem__)
        estimate = ParticleFilterEstimate(
            step=self._step,
            regime=self.regimes[best_index].name,
            probabilities=self._probability_map(posterior),
            log_likelihood_increment=log_likelihood_increment,
            cumulative_log_likelihood=self._cumulative_log_likelihood,
            effective_sample_size=effective_sample_size,
            degeneracy=degeneracy,
            resampled=should_resample,
            threat_score=self._expected_threat_score(posterior),
            anomaly_score=max(0.0, -log_likelihood_increment),
        )
        self._step += 1
        return estimate

    def filter(self, observations: Iterable[Observation]) -> list[ParticleFilterEstimate]:
        self.reset()
        return [self.step(list(observation)) for observation in observations]

    def score_log_likelihood(self, observations: Iterable[Observation]) -> float:
        estimates = self.filter(observations)
        if not estimates:
            return 0.0
        return estimates[-1].cumulative_log_likelihood

    def _posterior_from_particles(self, particles: list[int], weights: list[float]) -> list[float]:
        posterior = [0.0 for _ in self.regimes]
        for state, weight in zip(particles, weights, strict=True):
            posterior[state] += weight
        return normalize_probs(posterior)

    def _probability_map(self, posterior: list[float]) -> dict[str, float]:
        return {regime.name: posterior[index] for index, regime in enumerate(self.regimes)}

    def _expected_threat_score(self, posterior: list[float]) -> float:
        return sum(probability * regime.threat_score for probability, regime in zip(posterior, self.regimes, strict=True))

    @staticmethod
    def _effective_sample_size(weights: list[float]) -> float:
        denominator = sum(weight * weight for weight in weights)
        if denominator <= 0.0:
            return 0.0
        return 1.0 / denominator
