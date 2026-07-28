"""Evaluation and reporting for SPY/VIX normal-panic regimes."""

from __future__ import annotations

from dataclasses import dataclass, field

from .models import GaussianMarketHMM, Observation


@dataclass(frozen=True)
class MarketEvaluationReport:
    detector: str
    steps: int
    log_likelihood: float
    mean_log_likelihood: float
    accuracy: float | None
    regime_counts: dict[str, int]
    confusion: dict[str, dict[str, int]] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        return {
            "detector": self.detector,
            "steps": self.steps,
            "log_likelihood": self.log_likelihood,
            "mean_log_likelihood": self.mean_log_likelihood,
            "accuracy": self.accuracy,
            "regime_counts": self.regime_counts,
            "confusion": self.confusion,
        }


def evaluate_market_hmm(
    model: GaussianMarketHMM,
    observations: list[Observation],
    labels: list[str] | None = None,
) -> MarketEvaluationReport:
    estimates = model.filter(observations)
    predictions = [estimate.regime for estimate in estimates]
    log_likelihood = estimates[-1].cumulative_log_likelihood if estimates else 0.0
    return MarketEvaluationReport(
        detector="GaussianMarketHMM",
        steps=len(observations),
        log_likelihood=log_likelihood,
        mean_log_likelihood=log_likelihood / len(observations) if observations else 0.0,
        accuracy=_accuracy(predictions, labels),
        regime_counts=_counts(predictions),
        confusion=_confusion(predictions, labels),
    )


def _counts(values: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts


def _accuracy(predictions: list[str], labels: list[str] | None) -> float | None:
    if labels is None:
        return None
    if len(predictions) != len(labels):
        raise ValueError("Prediction and label lengths differ")
    if not predictions:
        return 0.0
    correct = sum(1 for prediction, label in zip(predictions, labels, strict=True) if prediction == label)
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
