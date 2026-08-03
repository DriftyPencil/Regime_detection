"""Threshold tuning for SPY/VIX panic detection and early warnings."""

from __future__ import annotations

from dataclasses import dataclass

from .features import MarketFeaturePoint
from .framework import DEFAULT_STRESS_WINDOWS, StressWindow, evaluate_regime_framework
from .models import MarketRegimeEstimate


@dataclass(frozen=True)
class ThresholdTuningResult:
    """Selected panic and warning thresholds plus validation metrics."""

    panic_probability_threshold: float
    warning_probability_threshold: float
    stress_warning_quantile: float
    max_panic_false_positive_rate: float
    max_warning_rate: float
    known_event_panic_recall: float | None
    outside_event_false_positive_rate: float | None
    early_warning_before_first_panic_hit_rate: float | None
    mean_trading_days_lead_to_first_panic: float | None
    outside_event_warning_rate: float | None
    objective: str

    def as_dict(self) -> dict[str, object]:
        return self.__dict__


def tune_panic_and_warning_thresholds(
    feature_points: list[MarketFeaturePoint],
    estimates: list[MarketRegimeEstimate],
    transition_matrix: list[list[float]],
    regime_names: list[str],
    max_panic_false_positive_rate: float = 0.13,
    max_warning_rate: float = 0.30,
    early_warning_horizon_days: int = 5,
    early_warning_lookback_days: int = 10,
    event_windows: tuple[StressWindow, ...] = DEFAULT_STRESS_WINDOWS,
) -> ThresholdTuningResult:
    """Tune thresholds against known stress windows.

    The tuner first maximizes known-event panic recall subject to an outside-
    event panic false-positive cap. It then maximizes warning hit rate before
    first hard-panic day subject to an outside-event warning-rate cap.
    """

    if not 0.0 < max_panic_false_positive_rate < 1.0:
        raise ValueError("max_panic_false_positive_rate must be between 0 and 1")
    if not 0.0 < max_warning_rate < 1.0:
        raise ValueError("max_warning_rate must be between 0 and 1")

    panic_threshold = _select_panic_threshold(
        feature_points,
        estimates,
        max_panic_false_positive_rate=max_panic_false_positive_rate,
        event_windows=event_windows,
    )
    warning_probability_threshold, stress_warning_quantile = _select_warning_thresholds(
        feature_points,
        estimates,
        transition_matrix=transition_matrix,
        regime_names=regime_names,
        panic_probability_threshold=panic_threshold,
        max_warning_rate=max_warning_rate,
        early_warning_horizon_days=early_warning_horizon_days,
        early_warning_lookback_days=early_warning_lookback_days,
        event_windows=event_windows,
    )

    final_report = evaluate_regime_framework(
        feature_points,
        estimates,
        panic_probability_threshold=panic_threshold,
        warning_probability_threshold=warning_probability_threshold,
        stress_warning_quantile=stress_warning_quantile,
        early_warning_horizon_days=early_warning_horizon_days,
        early_warning_lookback_days=early_warning_lookback_days,
        transition_matrix=transition_matrix,
        regime_names=regime_names,
        event_windows=event_windows,
    )

    return ThresholdTuningResult(
        panic_probability_threshold=panic_threshold,
        warning_probability_threshold=warning_probability_threshold,
        stress_warning_quantile=stress_warning_quantile,
        max_panic_false_positive_rate=max_panic_false_positive_rate,
        max_warning_rate=max_warning_rate,
        known_event_panic_recall=final_report.known_event_panic_recall,
        outside_event_false_positive_rate=final_report.outside_event_false_positive_rate,
        early_warning_before_first_panic_hit_rate=final_report.early_warning_before_first_panic_hit_rate,
        mean_trading_days_lead_to_first_panic=final_report.mean_trading_days_lead_to_first_panic,
        outside_event_warning_rate=final_report.outside_event_warning_rate,
        objective=(
            "maximize known-event panic recall under false-positive cap; "
            "maximize pre-panic warning hits under warning-rate cap"
        ),
    )


def _select_panic_threshold(
    feature_points: list[MarketFeaturePoint],
    estimates: list[MarketRegimeEstimate],
    max_panic_false_positive_rate: float,
    event_windows: tuple[StressWindow, ...],
) -> float:
    best: tuple[float, float, float, float, float] | None = None
    for threshold in _panic_threshold_grid():
        report = evaluate_regime_framework(
            feature_points,
            estimates,
            panic_probability_threshold=threshold,
            event_windows=event_windows,
        )
        recall = report.known_event_panic_recall or 0.0
        false_positive_rate = report.outside_event_false_positive_rate or 0.0
        penalty = max(0.0, false_positive_rate - max_panic_false_positive_rate)
        score = recall - 3.0 * penalty
        if false_positive_rate <= max_panic_false_positive_rate:
            score += 0.25
        candidate = (score, recall, -false_positive_rate, -threshold, threshold)
        if best is None or candidate > best:
            best = candidate
    return best[-1] if best is not None else 0.5


def _select_warning_thresholds(
    feature_points: list[MarketFeaturePoint],
    estimates: list[MarketRegimeEstimate],
    transition_matrix: list[list[float]],
    regime_names: list[str],
    panic_probability_threshold: float,
    max_warning_rate: float,
    early_warning_horizon_days: int,
    early_warning_lookback_days: int,
    event_windows: tuple[StressWindow, ...],
) -> tuple[float, float]:
    best: tuple[float, float, float, float, float, float] | None = None
    for warning_probability_threshold in _grid(0.15, 0.45, 0.05):
        for stress_warning_quantile in _grid(0.60, 0.90, 0.05):
            report = evaluate_regime_framework(
                feature_points,
                estimates,
                panic_probability_threshold=panic_probability_threshold,
                warning_probability_threshold=warning_probability_threshold,
                stress_warning_quantile=stress_warning_quantile,
                early_warning_horizon_days=early_warning_horizon_days,
                early_warning_lookback_days=early_warning_lookback_days,
                transition_matrix=transition_matrix,
                regime_names=regime_names,
                event_windows=event_windows,
            )
            hit_rate = report.early_warning_before_first_panic_hit_rate or 0.0
            warning_rate = report.outside_event_warning_rate or 0.0
            lead = report.mean_trading_days_lead_to_first_panic or 0.0
            penalty = max(0.0, warning_rate - max_warning_rate)
            score = hit_rate + 0.02 * lead - 2.5 * penalty
            if warning_rate <= max_warning_rate:
                score += 0.15
            candidate = (
                score,
                hit_rate,
                lead,
                -warning_rate,
                -warning_probability_threshold,
                -stress_warning_quantile,
            )
            if best is None or candidate > best:
                best = candidate

    if best is None:
        return 0.25, 0.80
    return -best[4], -best[5]


def _grid(start: float, stop: float, step: float) -> list[float]:
    values = []
    current = start
    while current <= stop + 1.0e-9:
        values.append(round(current, 10))
        current += step
    return values


def _panic_threshold_grid() -> list[float]:
    """Candidate hard-panic cutoffs with extra resolution in the tails."""

    low_tail = [0.001, 0.002, 0.005]
    high_tail = [0.97, 0.98, 0.99, 0.995, 0.999, 0.9999, 0.99999, 0.999999]
    return low_tail + _grid(0.01, 0.95, 0.01) + high_tail
