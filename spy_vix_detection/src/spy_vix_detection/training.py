"""Unsupervised normal/panic calibration for SPY/VIX features."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .features import DEFAULT_FEATURES, MarketFeaturePoint
from .math_utils import normalize_probs
from .models import GaussianMarketHMM, MarketRegimeSpec


@dataclass(frozen=True)
class NormalPanicTrainingResult:
    """Artifacts from two-regime market HMM calibration."""

    model: GaussianMarketHMM
    features: tuple[str, ...]
    method: str
    panic_threshold: float | None
    training_labels: list[str]
    panic_share: float
    transition_matrix: list[list[float]]
    initial_probabilities: list[float]


def train_normal_panic_hmm(
    feature_points: list[MarketFeaturePoint],
    features: tuple[str, ...] = DEFAULT_FEATURES,
    panic_quantile: float = 0.85,
) -> NormalPanicTrainingResult:
    """Train a two-state HMM by calibrating Gaussian regimes from stress scores.

    The data is usually unlabeled, so this uses pseudo-labels: the highest
    panic-pressure observations become `panic`; the rest become `normal`.
    """

    if not 0.5 < panic_quantile < 1.0:
        raise ValueError("panic_quantile must be between 0.5 and 1.0")
    if len(feature_points) < 10:
        raise ValueError("At least 10 feature points are required to train a normal/panic model")

    observations = [point.observation(features) for point in feature_points]
    scores = panic_pressure_scores(observations, features)
    threshold = _quantile(scores, panic_quantile)
    training_labels = ["panic" if score >= threshold else "normal" for score in scores]

    return _build_training_result(
        observations=observations,
        features=features,
        training_labels=training_labels,
        method="unsupervised panic-pressure quantile calibration",
        panic_threshold=threshold,
    )


def train_event_window_normal_panic_hmm(
    feature_points: list[MarketFeaturePoint],
    event_windows: tuple[object, ...],
    features: tuple[str, ...] = DEFAULT_FEATURES,
    transition_smoothing: float = 1.0,
) -> NormalPanicTrainingResult:
    """Train the HMM from known stress windows as weak labels.

    Days inside any event window are treated as `panic`; all other days are
    treated as `normal`. This is still weak supervision, but it aligns the
    emission profiles with historically known stress periods instead of relying
    only on an unsupervised tail cutoff.
    """

    if len(feature_points) < 10:
        raise ValueError("At least 10 feature points are required to train a normal/panic model")
    if transition_smoothing <= 0.0:
        raise ValueError("transition_smoothing must be positive")
    if not event_windows:
        raise ValueError("At least one event window is required for event-supervised training")

    observations = [point.observation(features) for point in feature_points]
    training_labels = [
        "panic" if any(window.contains(point.date) for window in event_windows) else "normal"
        for point in feature_points
    ]
    if "panic" not in training_labels:
        raise ValueError("Event-supervised training found no panic days in the provided data")
    if "normal" not in training_labels:
        raise ValueError("Event-supervised training found no normal days in the provided data")

    return _build_training_result(
        observations=observations,
        features=features,
        training_labels=training_labels,
        method="event-window supervised calibration",
        panic_threshold=None,
        transition_smoothing=transition_smoothing,
    )


def panic_pressure_scores(observations: list[list[float]], features: tuple[str, ...] = DEFAULT_FEATURES) -> list[float]:
    """Composite stress score used for normal/panic pseudo-labeling."""

    if not observations:
        return []
    feature_index = {feature: index for index, feature in enumerate(features)}
    columns = list(zip(*observations, strict=True))
    means = [sum(column) / len(column) for column in columns]
    stds = []
    for column, mean in zip(columns, means, strict=True):
        variance = sum((value - mean) ** 2 for value in column) / max(1, len(column) - 1)
        stds.append(math.sqrt(max(variance, 1.0e-9)))

    weights = {
        "spy_return_pct": -0.65,
        "spy_return_3d_pct": -0.55,
        "spy_return_5d_pct": -0.45,
        "spy_gap_pct": -0.3,
        "spy_intraday_range_pct": 0.45,
        "spy_close_location": -0.25,
        "spy_volume_zscore_20d": 0.4,
        "realized_vol_5d": 0.85,
        "realized_vol_20d": 0.45,
        "vol_ratio_5d_20d": 0.35,
        "vix_level": 1.0,
        "vix_change": 0.75,
        "vix_change_5d": 0.65,
        "vix_zscore_20d": 0.75,
        "drawdown_20d": 0.7,
        "drawdown_60d": 0.45,
        "vix9d_level": 0.4,
        "vix3m_level": 0.35,
        "vix6m_level": 0.25,
        "vix9d_vix_ratio": 0.35,
        "vix_vix3m_ratio": 0.65,
        "vix3m_vix6m_ratio": 0.35,
        "vix_term_slope_9d_3m": 0.65,
        "vix_term_slope_1m_3m": 0.75,
        "vvix_vix_ratio": 0.35,
        "vvix_change_5d": 0.45,
        "vvix_zscore_20d": 0.5,
        "put_call_total": 0.45,
        "put_call_index": 0.35,
        "put_call_equity": 0.25,
        "put_call_total_change_5d": 0.35,
        "put_call_total_zscore_20d": 0.45,
        "treasury_10y2y": -0.1,
        "treasury_10y3m": -0.1,
        "treasury_10y2y_change_20d": -0.2,
        "treasury_10y3m_change_20d": -0.2,
        "nfci": 0.65,
        "nfci_change_4w": 0.45,
        "wti_return_5d_pct": -0.25,
        "dollar_index_return_5d_pct": 0.25,
        "hy_oas": 0.65,
        "hy_oas_change_5d": 0.55,
    }

    scores = []
    for row in observations:
        score = 0.0
        for feature, weight in weights.items():
            if feature not in feature_index:
                continue
            index = feature_index[feature]
            z_value = (row[index] - means[index]) / stds[index]
            score += weight * z_value
        scores.append(score)
    return scores


def _build_training_result(
    observations: list[list[float]],
    features: tuple[str, ...],
    training_labels: list[str],
    method: str,
    panic_threshold: float | None,
    transition_smoothing: float = 1.0,
) -> NormalPanicTrainingResult:
    regimes = []
    for name, risk_score in (("normal", 0.08), ("panic", 0.92)):
        rows = [row for row, label in zip(observations, training_labels, strict=True) if label == name]
        if not rows:
            raise ValueError(f"Training produced no rows for regime {name!r}")
        means = _column_means(rows)
        variances = _column_variances(rows, means)
        regimes.append(
            MarketRegimeSpec(
                name=name,
                means=tuple(means),
                variances=tuple(max(variance, 1.0e-6) for variance in variances),
                risk_score=risk_score,
                description=f"{name} regime calibrated from {len(rows)} SPY/VIX observations.",
            )
        )

    transition_matrix = _estimate_transition_matrix(training_labels, smoothing=transition_smoothing)
    initial_probabilities = _estimate_initial_probabilities(training_labels)
    model = GaussianMarketHMM(regimes, transition_matrix, initial_probabilities)
    panic_share = training_labels.count("panic") / len(training_labels)

    return NormalPanicTrainingResult(
        model=model,
        features=features,
        method=method,
        panic_threshold=panic_threshold,
        training_labels=training_labels,
        panic_share=panic_share,
        transition_matrix=transition_matrix,
        initial_probabilities=initial_probabilities,
    )


def _estimate_transition_matrix(labels: list[str], smoothing: float = 1.0) -> list[list[float]]:
    states = ["normal", "panic"]
    state_index = {state: index for index, state in enumerate(states)}
    counts = [[2.0 * smoothing, smoothing], [smoothing, 2.0 * smoothing]]
    for previous, current in zip(labels, labels[1:], strict=False):
        counts[state_index[previous]][state_index[current]] += 1.0
    return [normalize_probs(row) for row in counts]


def _estimate_initial_probabilities(labels: list[str]) -> list[float]:
    counts = [2.0, 1.0]
    counts[0 if labels[0] == "normal" else 1] += 1.0
    return normalize_probs(counts)


def _quantile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(quantile * (len(ordered) - 1)))))
    return ordered[index]


def _column_means(rows: list[list[float]]) -> list[float]:
    return [sum(column) / len(column) for column in zip(*rows, strict=True)]


def _column_variances(rows: list[list[float]], means: list[float]) -> list[float]:
    if len(rows) < 2:
        return [1.0 for _ in means]
    variances = []
    for column, mean in zip(zip(*rows, strict=True), means, strict=True):
        variances.append(sum((value - mean) ** 2 for value in column) / (len(rows) - 1))
    return variances
