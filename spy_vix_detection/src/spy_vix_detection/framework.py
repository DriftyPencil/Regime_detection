"""Evaluation framework for SPY/VIX normal-vs-panic regime detection."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .features import MarketFeaturePoint
from .models import MarketRegimeEstimate
from .training import panic_pressure_scores


@dataclass(frozen=True)
class StressWindow:
    """Known market-stress window used as weak validation context."""

    name: str
    start_date: str
    end_date: str
    description: str

    def contains(self, date: str) -> bool:
        return self.start_date <= date <= self.end_date

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "description": self.description,
        }


DEFAULT_STRESS_WINDOWS = (
    StressWindow(
        name="dotcom_crash_2000",
        start_date="2000-03-24",
        end_date="2000-04-14",
        description="Sharp early dot-com selloff and volatility expansion.",
    ),
    StressWindow(
        name="dotcom_bear_late_2000",
        start_date="2000-10-10",
        end_date="2001-01-11",
        description="Late-2000 dot-com bear-market stress and volatility expansion.",
    ),
    StressWindow(
        name="dotcom_bear_q1_2001",
        start_date="2001-02-21",
        end_date="2001-04-25",
        description="Early-2001 dot-com bear-market selloff.",
    ),
    StressWindow(
        name="dotcom_bear_late_2001",
        start_date="2001-08-30",
        end_date="2001-10-22",
        description="Late-2001 dot-com bear-market and post-9/11 volatility.",
    ),
    StressWindow(
        name="september_11_market_shock",
        start_date="2001-09-10",
        end_date="2001-09-21",
        description="Market closure and selloff around the September 11 attacks.",
    ),
    StressWindow(
        name="dotcom_accounting_stress_2002",
        start_date="2002-07-05",
        end_date="2002-10-09",
        description="Late dot-com bear-market and accounting-scandal stress period.",
    ),
    StressWindow(
        name="pre_lehman_credit_stress",
        start_date="2008-01-17",
        end_date="2008-07-18",
        description="Pre-Lehman credit-crisis stress during the 2008 drawdown.",
    ),
    StressWindow(
        name="global_financial_crisis",
        start_date="2008-09-15",
        end_date="2009-03-09",
        description="Lehman failure through the March 2009 equity-market low.",
    ),
    StressWindow(
        name="flash_crash_euro_stress",
        start_date="2010-05-06",
        end_date="2010-07-13",
        description="Flash crash and European sovereign-debt stress.",
    ),
    StressWindow(
        name="euro_debt_us_downgrade",
        start_date="2011-07-22",
        end_date="2011-10-03",
        description="Euro-area debt crisis and US credit-rating downgrade volatility shock.",
    ),
    StressWindow(
        name="euro_debt_aftershock",
        start_date="2011-10-27",
        end_date="2011-12-05",
        description="Late-2011 euro-debt aftershock and elevated volatility.",
    ),
    StressWindow(
        name="china_growth_vol_shock",
        start_date="2015-08-18",
        end_date="2015-09-29",
        description="China growth/devaluation shock and global equity volatility spike.",
    ),
    StressWindow(
        name="growth_scare_2016",
        start_date="2016-01-04",
        end_date="2016-02-11",
        description="Early-2016 growth scare, oil stress, and equity drawdown.",
    ),
    StressWindow(
        name="volmageddon",
        start_date="2018-02-02",
        end_date="2018-02-09",
        description="Sharp VIX spike and equity selloff in early February 2018.",
    ),
    StressWindow(
        name="volmageddon_aftershock",
        start_date="2018-02-05",
        end_date="2018-04-03",
        description="Volmageddon aftershock and trade-war volatility.",
    ),
    StressWindow(
        name="q4_2018_selloff",
        start_date="2018-10-03",
        end_date="2018-12-24",
        description="Fourth-quarter 2018 equity drawdown and volatility expansion.",
    ),
    StressWindow(
        name="q4_2018_rebound_volatility",
        start_date="2018-12-17",
        end_date="2019-01-09",
        description="Post-selloff rebound volatility after the Q4 2018 drawdown.",
    ),
    StressWindow(
        name="covid_crash",
        start_date="2020-02-19",
        end_date="2020-03-23",
        description="COVID-19 crash from S&P 500 peak to March 2020 low.",
    ),
    StressWindow(
        name="covid_rebound_volatility",
        start_date="2020-03-24",
        end_date="2020-06-19",
        description="Post-crash COVID rebound volatility and liquidity stress.",
    ),
    StressWindow(
        name="election_2020_volatility",
        start_date="2020-10-28",
        end_date="2020-11-10",
        description="US election volatility shock.",
    ),
    StressWindow(
        name="inflation_bear_2022",
        start_date="2022-01-03",
        end_date="2022-10-12",
        description="2022 inflation, rates, and bear-market stress period.",
    ),
    StressWindow(
        name="regional_bank_stress",
        start_date="2023-03-08",
        end_date="2023-03-24",
        description="US regional-bank stress around Silicon Valley Bank and related failures.",
    ),
)


@dataclass(frozen=True)
class EventWindowMetric:
    """How the model behaved inside one known stress window."""

    name: str
    start_date: str
    end_date: str
    trading_days: int
    panic_days: int
    panic_coverage: float
    first_panic_date: str | None
    trading_days_to_first_panic: int | None
    max_panic_probability: float
    mean_panic_probability: float
    cumulative_return_pct: float
    max_drawdown_pct: float
    mean_vix: float
    description: str

    def as_dict(self) -> dict[str, object]:
        return self.__dict__


@dataclass(frozen=True)
class EarlyWarningMetric:
    """Lead-time behavior before one known market-stress window."""

    name: str
    event_start_date: str
    event_end_date: str
    pre_event_trading_days: int
    warning_detected: bool
    first_warning_date: str | None
    trading_days_lead: int | None
    warning_days_before_event: int
    max_pre_event_warning_score: float
    max_pre_event_panic_probability: float
    max_pre_event_forecast_probability: float
    max_pre_event_stress_percentile: float
    event_start_panic_probability: float | None
    event_start_forecast_probability: float | None
    event_start_stress_percentile: float | None
    first_panic_date_in_event: str | None
    trading_days_from_event_start_to_first_panic: int | None
    warning_detected_before_first_panic: bool
    first_warning_before_first_panic_date: str | None
    trading_days_lead_to_first_panic: int | None
    description: str

    def as_dict(self) -> dict[str, object]:
        return self.__dict__


@dataclass(frozen=True)
class RegimeBehaviorMetric:
    """Market behavior conditional on predicted regime."""

    regime: str
    days: int
    share: float
    mean_spy_return_pct: float
    cumulative_return_pct: float
    mean_realized_vol_5d: float
    mean_realized_vol_20d: float
    mean_vix: float
    mean_drawdown_20d: float
    mean_anomaly_score: float
    mean_risk_score: float

    def as_dict(self) -> dict[str, object]:
        return self.__dict__


@dataclass(frozen=True)
class PanicEpisode:
    """Contiguous stretch where panic probability is above threshold."""

    start_date: str
    end_date: str
    trading_days: int
    max_panic_probability: float
    cumulative_return_pct: float
    max_drawdown_pct: float

    def as_dict(self) -> dict[str, object]:
        return self.__dict__


@dataclass(frozen=True)
class RegimeEvaluationFrameworkReport:
    """Full diagnostic report for the normal/panic detector."""

    panic_probability_threshold: float
    total_days: int
    known_event_days: int
    known_event_panic_recall: float | None
    outside_event_false_positive_rate: float | None
    all_day_panic_rate: float
    mean_panic_probability_event_days: float | None
    mean_panic_probability_outside_events: float | None
    early_warning_horizon_days: int
    warning_probability_threshold: float
    stress_warning_quantile: float
    all_day_warning_rate: float
    outside_event_warning_rate: float | None
    early_warning_hit_rate: float | None
    mean_trading_days_lead: float | None
    early_warning_before_first_panic_hit_rate: float | None
    mean_trading_days_lead_to_first_panic: float | None
    early_warning_windows: list[EarlyWarningMetric]
    event_windows: list[EventWindowMetric]
    regime_behavior: list[RegimeBehaviorMetric]
    panic_episodes: list[PanicEpisode]
    top_anomaly_days: list[dict[str, object]]

    def as_dict(self) -> dict[str, object]:
        return {
            "panic_probability_threshold": self.panic_probability_threshold,
            "total_days": self.total_days,
            "known_event_days": self.known_event_days,
            "known_event_panic_recall": self.known_event_panic_recall,
            "outside_event_false_positive_rate": self.outside_event_false_positive_rate,
            "all_day_panic_rate": self.all_day_panic_rate,
            "mean_panic_probability_event_days": self.mean_panic_probability_event_days,
            "mean_panic_probability_outside_events": self.mean_panic_probability_outside_events,
            "early_warning_horizon_days": self.early_warning_horizon_days,
            "warning_probability_threshold": self.warning_probability_threshold,
            "stress_warning_quantile": self.stress_warning_quantile,
            "all_day_warning_rate": self.all_day_warning_rate,
            "outside_event_warning_rate": self.outside_event_warning_rate,
            "early_warning_hit_rate": self.early_warning_hit_rate,
            "mean_trading_days_lead": self.mean_trading_days_lead,
            "early_warning_before_first_panic_hit_rate": self.early_warning_before_first_panic_hit_rate,
            "mean_trading_days_lead_to_first_panic": self.mean_trading_days_lead_to_first_panic,
            "early_warning_windows": [metric.as_dict() for metric in self.early_warning_windows],
            "event_windows": [metric.as_dict() for metric in self.event_windows],
            "regime_behavior": [metric.as_dict() for metric in self.regime_behavior],
            "panic_episodes": [episode.as_dict() for episode in self.panic_episodes],
            "top_anomaly_days": self.top_anomaly_days,
        }


def evaluate_regime_framework(
    feature_points: list[MarketFeaturePoint],
    estimates: list[MarketRegimeEstimate],
    event_windows: tuple[StressWindow, ...] = DEFAULT_STRESS_WINDOWS,
    panic_probability_threshold: float = 0.5,
    warning_probability_threshold: float = 0.25,
    stress_warning_quantile: float = 0.8,
    early_warning_lookback_days: int = 10,
    early_warning_horizon_days: int = 5,
    transition_matrix: list[list[float]] | None = None,
    regime_names: list[str] | None = None,
    top_n_anomalies: int = 10,
) -> RegimeEvaluationFrameworkReport:
    """Evaluate HMM regimes against event windows and market behavior."""

    if len(feature_points) != len(estimates):
        raise ValueError("feature_points and estimates must have the same length")
    if not 0.0 < panic_probability_threshold < 1.0:
        raise ValueError("panic_probability_threshold must be between 0 and 1")
    if not 0.0 < warning_probability_threshold < 1.0:
        raise ValueError("warning_probability_threshold must be between 0 and 1")
    if not 0.0 < stress_warning_quantile < 1.0:
        raise ValueError("stress_warning_quantile must be between 0 and 1")
    if early_warning_lookback_days < 1:
        raise ValueError("early_warning_lookback_days must be positive")
    if early_warning_horizon_days < 1:
        raise ValueError("early_warning_horizon_days must be positive")

    panic_probabilities = [_panic_probability(estimate) for estimate in estimates]
    forecast_probabilities = _forecast_panic_probabilities(
        estimates,
        transition_matrix=transition_matrix,
        regime_names=regime_names,
        horizon_days=early_warning_horizon_days,
    )
    stress_percentiles = _stress_percentile_scores(feature_points)
    warning_flags = [
        panic_probability >= warning_probability_threshold
        or forecast_probability >= warning_probability_threshold
        or stress_percentile >= stress_warning_quantile
        for panic_probability, forecast_probability, stress_percentile in zip(
            panic_probabilities,
            forecast_probabilities,
            stress_percentiles,
            strict=True,
        )
    ]
    warning_scores = [
        max(panic_probability, forecast_probability, stress_percentile)
        for panic_probability, forecast_probability, stress_percentile in zip(
            panic_probabilities,
            forecast_probabilities,
            stress_percentiles,
            strict=True,
        )
    ]
    panic_flags = [probability >= panic_probability_threshold for probability in panic_probabilities]
    event_index_set = _event_index_set(feature_points, event_windows)
    outside_index_set = set(range(len(feature_points))) - event_index_set

    event_metrics = [
        _evaluate_event_window(feature_points, estimates, window, panic_probability_threshold)
        for window in event_windows
    ]
    early_warning_metrics = [
        _evaluate_early_warning_window(
            feature_points=feature_points,
            estimates=estimates,
            window=window,
            warning_scores=warning_scores,
            warning_flags=warning_flags,
            forecast_probabilities=forecast_probabilities,
            stress_percentiles=stress_percentiles,
            warning_probability_threshold=warning_probability_threshold,
            early_warning_lookback_days=early_warning_lookback_days,
            panic_probability_threshold=panic_probability_threshold,
        )
        for window in event_windows
    ]
    regime_behavior = _evaluate_regime_behavior(feature_points, estimates)
    panic_episodes = _panic_episodes(feature_points, estimates, panic_probability_threshold)
    top_anomaly_days = _top_anomaly_days(feature_points, estimates, top_n_anomalies)

    total_days = len(feature_points)
    known_event_days = len(event_index_set)
    all_day_panic_rate = sum(1 for flag in panic_flags if flag) / total_days if total_days else 0.0

    return RegimeEvaluationFrameworkReport(
        panic_probability_threshold=panic_probability_threshold,
        total_days=total_days,
        known_event_days=known_event_days,
        known_event_panic_recall=_rate(
            sum(1 for index in event_index_set if panic_flags[index]),
            len(event_index_set),
        ),
        outside_event_false_positive_rate=_rate(
            sum(1 for index in outside_index_set if panic_flags[index]),
            len(outside_index_set),
        ),
        all_day_panic_rate=all_day_panic_rate,
        mean_panic_probability_event_days=_mean([panic_probabilities[index] for index in sorted(event_index_set)]),
        mean_panic_probability_outside_events=_mean(
            [panic_probabilities[index] for index in sorted(outside_index_set)]
        ),
        early_warning_horizon_days=early_warning_horizon_days,
        warning_probability_threshold=warning_probability_threshold,
        stress_warning_quantile=stress_warning_quantile,
        all_day_warning_rate=sum(1 for flag in warning_flags if flag) / total_days if total_days else 0.0,
        outside_event_warning_rate=_rate(
            sum(1 for index in outside_index_set if warning_flags[index]),
            len(outside_index_set),
        ),
        early_warning_hit_rate=_rate(
            sum(1 for metric in early_warning_metrics if metric.warning_detected),
            sum(1 for metric in early_warning_metrics if metric.pre_event_trading_days > 0),
        ),
        mean_trading_days_lead=_mean(
            [
                float(metric.trading_days_lead)
                for metric in early_warning_metrics
                if metric.trading_days_lead is not None
            ]
        ),
        early_warning_before_first_panic_hit_rate=_rate(
            sum(1 for metric in early_warning_metrics if metric.warning_detected_before_first_panic),
            sum(1 for metric in early_warning_metrics if metric.first_panic_date_in_event is not None),
        ),
        mean_trading_days_lead_to_first_panic=_mean(
            [
                float(metric.trading_days_lead_to_first_panic)
                for metric in early_warning_metrics
                if metric.trading_days_lead_to_first_panic is not None
            ]
        ),
        early_warning_windows=early_warning_metrics,
        event_windows=event_metrics,
        regime_behavior=regime_behavior,
        panic_episodes=panic_episodes,
        top_anomaly_days=top_anomaly_days,
    )


def _evaluate_early_warning_window(
    feature_points: list[MarketFeaturePoint],
    estimates: list[MarketRegimeEstimate],
    window: StressWindow,
    warning_scores: list[float],
    warning_flags: list[bool],
    forecast_probabilities: list[float],
    stress_percentiles: list[float],
    warning_probability_threshold: float,
    early_warning_lookback_days: int,
    panic_probability_threshold: float,
) -> EarlyWarningMetric:
    event_indices = [index for index, point in enumerate(feature_points) if window.contains(point.date)]
    if not event_indices:
        return EarlyWarningMetric(
            name=window.name,
            event_start_date=window.start_date,
            event_end_date=window.end_date,
            pre_event_trading_days=0,
            warning_detected=False,
            first_warning_date=None,
            trading_days_lead=None,
            warning_days_before_event=0,
            max_pre_event_warning_score=0.0,
            max_pre_event_panic_probability=0.0,
            max_pre_event_forecast_probability=0.0,
            max_pre_event_stress_percentile=0.0,
            event_start_panic_probability=None,
            event_start_forecast_probability=None,
            event_start_stress_percentile=None,
            first_panic_date_in_event=None,
            trading_days_from_event_start_to_first_panic=None,
            warning_detected_before_first_panic=False,
            first_warning_before_first_panic_date=None,
            trading_days_lead_to_first_panic=None,
            description=window.description,
        )

    event_start_index = event_indices[0]
    lead_start_index = max(0, event_start_index - early_warning_lookback_days)
    lead_indices = list(range(lead_start_index, event_start_index))
    warning_indices = [index for index in lead_indices if warning_flags[index]]
    first_warning_index = warning_indices[0] if warning_indices else None
    first_panic_index = next(
        (
            index
            for index in event_indices
            if _panic_probability(estimates[index]) >= panic_probability_threshold
        ),
        None,
    )
    pre_panic_indices = (
        list(range(max(0, first_panic_index - early_warning_lookback_days), first_panic_index))
        if first_panic_index is not None
        else []
    )
    pre_panic_warning_indices = [index for index in pre_panic_indices if warning_flags[index]]
    first_pre_panic_warning_index = pre_panic_warning_indices[0] if pre_panic_warning_indices else None

    return EarlyWarningMetric(
        name=window.name,
        event_start_date=feature_points[event_start_index].date,
        event_end_date=feature_points[event_indices[-1]].date,
        pre_event_trading_days=len(lead_indices),
        warning_detected=first_warning_index is not None,
        first_warning_date=feature_points[first_warning_index].date if first_warning_index is not None else None,
        trading_days_lead=event_start_index - first_warning_index if first_warning_index is not None else None,
        warning_days_before_event=len(warning_indices),
        max_pre_event_warning_score=max((warning_scores[index] for index in lead_indices), default=0.0),
        max_pre_event_panic_probability=max(
            (_panic_probability(estimates[index]) for index in lead_indices),
            default=0.0,
        ),
        max_pre_event_forecast_probability=max(
            (forecast_probabilities[index] for index in lead_indices),
            default=0.0,
        ),
        max_pre_event_stress_percentile=max(
            (stress_percentiles[index] for index in lead_indices),
            default=0.0,
        ),
        event_start_panic_probability=_panic_probability(estimates[event_start_index]),
        event_start_forecast_probability=forecast_probabilities[event_start_index],
        event_start_stress_percentile=stress_percentiles[event_start_index],
        first_panic_date_in_event=(
            feature_points[first_panic_index].date if first_panic_index is not None else None
        ),
        trading_days_from_event_start_to_first_panic=(
            event_indices.index(first_panic_index) if first_panic_index is not None else None
        ),
        warning_detected_before_first_panic=first_pre_panic_warning_index is not None,
        first_warning_before_first_panic_date=(
            feature_points[first_pre_panic_warning_index].date
            if first_pre_panic_warning_index is not None
            else None
        ),
        trading_days_lead_to_first_panic=(
            first_panic_index - first_pre_panic_warning_index
            if first_pre_panic_warning_index is not None and first_panic_index is not None
            else None
        ),
        description=window.description,
    )


def _evaluate_event_window(
    feature_points: list[MarketFeaturePoint],
    estimates: list[MarketRegimeEstimate],
    window: StressWindow,
    panic_probability_threshold: float,
) -> EventWindowMetric:
    indices = [index for index, point in enumerate(feature_points) if window.contains(point.date)]
    panic_probs = [_panic_probability(estimates[index]) for index in indices]
    panic_indices = [
        index
        for index in indices
        if _panic_probability(estimates[index]) >= panic_probability_threshold
    ]
    first_panic_date = feature_points[panic_indices[0]].date if panic_indices else None
    days_to_first = indices.index(panic_indices[0]) if panic_indices else None

    return EventWindowMetric(
        name=window.name,
        start_date=window.start_date,
        end_date=window.end_date,
        trading_days=len(indices),
        panic_days=len(panic_indices),
        panic_coverage=_rate(len(panic_indices), len(indices)) or 0.0,
        first_panic_date=first_panic_date,
        trading_days_to_first_panic=days_to_first,
        max_panic_probability=max(panic_probs) if panic_probs else 0.0,
        mean_panic_probability=_mean(panic_probs) or 0.0,
        cumulative_return_pct=_cumulative_return_pct(feature_points, indices),
        max_drawdown_pct=max((_value(feature_points[index], "drawdown_20d") for index in indices), default=0.0),
        mean_vix=_mean([_value(feature_points[index], "vix_level") for index in indices]) or 0.0,
        description=window.description,
    )


def _evaluate_regime_behavior(
    feature_points: list[MarketFeaturePoint],
    estimates: list[MarketRegimeEstimate],
) -> list[RegimeBehaviorMetric]:
    regime_names = sorted({estimate.regime for estimate in estimates})
    metrics = []
    for regime in regime_names:
        indices = [index for index, estimate in enumerate(estimates) if estimate.regime == regime]
        metrics.append(
            RegimeBehaviorMetric(
                regime=regime,
                days=len(indices),
                share=_rate(len(indices), len(feature_points)) or 0.0,
                mean_spy_return_pct=_mean([_value(feature_points[index], "spy_return_pct") for index in indices])
                or 0.0,
                cumulative_return_pct=_cumulative_return_pct(feature_points, indices),
                mean_realized_vol_5d=_mean([_value(feature_points[index], "realized_vol_5d") for index in indices])
                or 0.0,
                mean_realized_vol_20d=_mean(
                    [_value(feature_points[index], "realized_vol_20d") for index in indices]
                )
                or 0.0,
                mean_vix=_mean([_value(feature_points[index], "vix_level") for index in indices]) or 0.0,
                mean_drawdown_20d=_mean([_value(feature_points[index], "drawdown_20d") for index in indices])
                or 0.0,
                mean_anomaly_score=_mean([estimates[index].anomaly_score for index in indices]) or 0.0,
                mean_risk_score=_mean([estimates[index].risk_score for index in indices]) or 0.0,
            )
        )
    return metrics


def _panic_episodes(
    feature_points: list[MarketFeaturePoint],
    estimates: list[MarketRegimeEstimate],
    panic_probability_threshold: float,
) -> list[PanicEpisode]:
    episodes: list[PanicEpisode] = []
    current: list[int] = []

    for index, estimate in enumerate(estimates):
        if _panic_probability(estimate) >= panic_probability_threshold:
            current.append(index)
        elif current:
            episodes.append(_build_episode(feature_points, estimates, current))
            current = []

    if current:
        episodes.append(_build_episode(feature_points, estimates, current))

    return sorted(episodes, key=lambda episode: episode.trading_days, reverse=True)


def _build_episode(
    feature_points: list[MarketFeaturePoint],
    estimates: list[MarketRegimeEstimate],
    indices: list[int],
) -> PanicEpisode:
    return PanicEpisode(
        start_date=feature_points[indices[0]].date,
        end_date=feature_points[indices[-1]].date,
        trading_days=len(indices),
        max_panic_probability=max(_panic_probability(estimates[index]) for index in indices),
        cumulative_return_pct=_cumulative_return_pct(feature_points, indices),
        max_drawdown_pct=max(_value(feature_points[index], "drawdown_20d") for index in indices),
    )


def _top_anomaly_days(
    feature_points: list[MarketFeaturePoint],
    estimates: list[MarketRegimeEstimate],
    top_n: int,
) -> list[dict[str, object]]:
    ordered = sorted(range(len(estimates)), key=lambda index: estimates[index].anomaly_score, reverse=True)
    rows = []
    for index in ordered[: max(0, top_n)]:
        estimate = estimates[index]
        rows.append(
            {
                "date": feature_points[index].date,
                "regime": estimate.regime,
                "panic_probability": _panic_probability(estimate),
                "anomaly_score": estimate.anomaly_score,
                "spy_return_pct": _value(feature_points[index], "spy_return_pct"),
                "vix_level": _value(feature_points[index], "vix_level"),
                "vix_change": _value(feature_points[index], "vix_change"),
                "drawdown_20d": _value(feature_points[index], "drawdown_20d"),
            }
        )
    return rows


def _forecast_panic_probabilities(
    estimates: list[MarketRegimeEstimate],
    transition_matrix: list[list[float]] | None,
    regime_names: list[str] | None,
    horizon_days: int,
) -> list[float]:
    if transition_matrix is None or regime_names is None or "panic" not in regime_names:
        return [_panic_probability(estimate) for estimate in estimates]

    panic_index = regime_names.index("panic")
    forecasts = []
    for estimate in estimates:
        vector = [estimate.probabilities.get(name, 0.0) for name in regime_names]
        for _ in range(horizon_days):
            vector = _advance_markov_vector(vector, transition_matrix)
        forecasts.append(vector[panic_index])
    return forecasts


def _stress_percentile_scores(feature_points: list[MarketFeaturePoint]) -> list[float]:
    if not feature_points:
        return []

    features = tuple(feature_points[0].values.keys())
    observations = [point.observation(features) for point in feature_points]
    scores = panic_pressure_scores(observations, features)
    ordered = sorted(scores)
    if len(ordered) == 1:
        return [1.0]

    percentiles = []
    for score in scores:
        lower_or_equal = _upper_bound(ordered, score)
        percentiles.append((lower_or_equal - 1) / (len(ordered) - 1))
    return percentiles


def _upper_bound(values: list[float], target: float) -> int:
    low = 0
    high = len(values)
    while low < high:
        middle = (low + high) // 2
        if values[middle] <= target:
            low = middle + 1
        else:
            high = middle
    return low


def _advance_markov_vector(vector: list[float], transition_matrix: list[list[float]]) -> list[float]:
    next_vector = [0.0 for _ in vector]
    for source_index, probability in enumerate(vector):
        for target_index, transition_probability in enumerate(transition_matrix[source_index]):
            next_vector[target_index] += probability * transition_probability
    return next_vector


def _event_index_set(
    feature_points: list[MarketFeaturePoint],
    event_windows: tuple[StressWindow, ...],
) -> set[int]:
    indices = set()
    for index, point in enumerate(feature_points):
        if any(window.contains(point.date) for window in event_windows):
            indices.add(index)
    return indices


def _panic_probability(estimate: MarketRegimeEstimate) -> float:
    return estimate.probabilities.get("panic", 0.0)


def _value(point: MarketFeaturePoint, feature: str) -> float:
    return point.values.get(feature, 0.0)


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return numerator / denominator


def _cumulative_return_pct(feature_points: list[MarketFeaturePoint], indices: list[int]) -> float:
    log_return_sum = sum(_value(feature_points[index], "spy_return_pct") for index in indices)
    return 100.0 * (math.exp(log_return_sum / 100.0) - 1.0)
