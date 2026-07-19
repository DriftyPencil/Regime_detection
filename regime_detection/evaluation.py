"""Evaluation metrics for online regime detectors."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from .models import GaussianHMM, Observation, ParticleFilter


@dataclass(frozen=True)
class EvaluationReport:
    """Summary metrics for one detector on one time-series."""

    detector: str
    steps: int
    log_likelihood: float
    mean_log_likelihood: float
    accuracy: float | None = None
    mean_particle_degeneracy: float | None = None
    max_particle_degeneracy: float | None = None
    resample_count: int | None = None
    confusion: dict[str, dict[str, int]] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        return {
            "detector": self.detector,
            "steps": self.steps,
            "log_likelihood": self.log_likelihood,
            "mean_log_likelihood": self.mean_log_likelihood,
            "accuracy": self.accuracy,
            "mean_particle_degeneracy": self.mean_particle_degeneracy,
            "max_particle_degeneracy": self.max_particle_degeneracy,
            "resample_count": self.resample_count,
            "confusion": self.confusion,
        }


def evaluate_hmm(
    model: GaussianHMM,
    observations: Iterable[Observation],
    labels: list[str] | None = None,
) -> EvaluationReport:
    """Evaluate HMM filtering with sequence log-likelihood and optional accuracy."""

    observations_list = [list(observation) for observation in observations]
    estimates = model.filter(observations_list)
    predictions = [estimate.regime for estimate in estimates]
    log_likelihood = estimates[-1].cumulative_log_likelihood if estimates else 0.0
    return EvaluationReport(
        detector="GaussianHMM",
        steps=len(observations_list),
        log_likelihood=log_likelihood,
        mean_log_likelihood=log_likelihood / len(observations_list) if observations_list else 0.0,
        accuracy=_accuracy(predictions, labels),
        confusion=_confusion(predictions, labels),
    )


def evaluate_particle_filter(
    model: ParticleFilter,
    observations: Iterable[Observation],
    labels: list[str] | None = None,
) -> EvaluationReport:
    """Evaluate particle filtering with log-likelihood and particle degeneracy."""

    observations_list = [list(observation) for observation in observations]
    estimates = model.filter(observations_list)
    predictions = [estimate.regime for estimate in estimates]
    log_likelihood = estimates[-1].cumulative_log_likelihood if estimates else 0.0
    degeneracies = [estimate.degeneracy for estimate in estimates]
    return EvaluationReport(
        detector="ParticleFilter",
        steps=len(observations_list),
        log_likelihood=log_likelihood,
        mean_log_likelihood=log_likelihood / len(observations_list) if observations_list else 0.0,
        accuracy=_accuracy(predictions, labels),
        mean_particle_degeneracy=sum(degeneracies) / len(degeneracies) if degeneracies else 0.0,
        max_particle_degeneracy=max(degeneracies) if degeneracies else 0.0,
        resample_count=model.resample_count,
        confusion=_confusion(predictions, labels),
    )


def _accuracy(predictions: list[str], labels: list[str] | None) -> float | None:
    if labels is None:
        return None
    if len(predictions) != len(labels):
        raise ValueError("Prediction and label lengths differ")
    if not predictions:
        return 0.0
    correct = sum(1 for predicted, actual in zip(predictions, labels, strict=True) if predicted == actual)
    return correct / len(predictions)


def _confusion(predictions: list[str], labels: list[str] | None) -> dict[str, dict[str, int]]:
    if labels is None:
        return {}
    if len(predictions) != len(labels):
        raise ValueError("Prediction and label lengths differ")
    matrix: dict[str, dict[str, int]] = {}
    for actual, predicted in zip(labels, predictions, strict=True):
        matrix.setdefault(actual, {})
        matrix[actual][predicted] = matrix[actual].get(predicted, 0) + 1
    return matrix
