"""Feature engineering for SPY/VIX normal-vs-panic detection."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .data import MarketPoint


DEFAULT_FEATURES = (
    "spy_return_pct",
    "spy_return_3d_pct",
    "spy_return_5d_pct",
    "realized_vol_5d",
    "realized_vol_20d",
    "vol_ratio_5d_20d",
    "vix_level",
    "vix_change",
    "vix_change_5d",
    "vix_zscore_20d",
    "drawdown_20d",
    "drawdown_60d",
)


@dataclass(frozen=True)
class MarketFeaturePoint:
    """One model-ready feature vector."""

    date: str
    values: dict[str, float]
    label: str | None = None

    def observation(self, features: tuple[str, ...] = DEFAULT_FEATURES) -> list[float]:
        return [self.values[feature] for feature in features]


def build_feature_points(
    points: list[MarketPoint],
    features: tuple[str, ...] = DEFAULT_FEATURES,
) -> list[MarketFeaturePoint]:
    """Convert raw SPY/VIX closes into daily market-regime features."""

    if len(points) < 2:
        raise ValueError("At least two market points are required to build return features")

    returns: list[float] = []
    vix_values: list[float] = []
    feature_points: list[MarketFeaturePoint] = []

    for index, point in enumerate(points):
        if index == 0:
            spy_return_pct = 0.0
            vix_change = 0.0
        else:
            previous = points[index - 1]
            spy_return_pct = 100.0 * math.log(point.spy_close / previous.spy_close)
            vix_change = point.vix_close - previous.vix_close
        returns.append(spy_return_pct)
        vix_values.append(point.vix_close)

        realized_vol_5d = _annualized_realized_vol(returns[-5:])
        realized_vol_20d = _annualized_realized_vol(returns[-20:])

        values = {
            "spy_return_pct": spy_return_pct,
            "spy_return_3d_pct": _cumulative_return_pct(returns[-3:]),
            "spy_return_5d_pct": _cumulative_return_pct(returns[-5:]),
            "realized_vol_5d": realized_vol_5d,
            "realized_vol_20d": realized_vol_20d,
            "vol_ratio_5d_20d": realized_vol_5d / max(realized_vol_20d, 1.0e-6),
            "vix_level": point.vix_close,
            "vix_change": vix_change,
            "vix_change_5d": _window_change(vix_values, 5),
            "vix_zscore_20d": _zscore_latest(vix_values[-20:]),
            "drawdown_20d": _drawdown_pct(points, index, window=20),
            "drawdown_60d": _drawdown_pct(points, index, window=60),
        }
        feature_points.append(
            MarketFeaturePoint(
                date=point.date,
                values={feature: values[feature] for feature in features},
                label=point.label,
            )
        )

    return feature_points


def observations_from_features(
    feature_points: list[MarketFeaturePoint],
    features: tuple[str, ...] = DEFAULT_FEATURES,
) -> list[list[float]]:
    return [point.observation(features) for point in feature_points]


def labels_from_features(feature_points: list[MarketFeaturePoint]) -> list[str] | None:
    labels = [point.label for point in feature_points]
    if any(label is None for label in labels):
        return None
    return [str(label) for label in labels]


def _annualized_realized_vol(returns_pct: list[float]) -> float:
    if len(returns_pct) < 2:
        return 0.0
    mean = sum(returns_pct) / len(returns_pct)
    variance = sum((value - mean) ** 2 for value in returns_pct) / (len(returns_pct) - 1)
    return math.sqrt(max(variance, 0.0)) * math.sqrt(252.0)


def _cumulative_return_pct(returns_pct: list[float]) -> float:
    return 100.0 * (math.exp(sum(returns_pct) / 100.0) - 1.0)


def _window_change(values: list[float], window: int) -> float:
    if len(values) <= window:
        return values[-1] - values[0]
    return values[-1] - values[-window - 1]


def _zscore_latest(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    std = math.sqrt(max(variance, 1.0e-9))
    return (values[-1] - mean) / std


def _drawdown_pct(points: list[MarketPoint], index: int, window: int) -> float:
    start = max(0, index - window + 1)
    trailing_high = max(point.spy_close for point in points[start : index + 1])
    if trailing_high <= 0.0:
        return 0.0
    return max(0.0, 100.0 * (trailing_high - points[index].spy_close) / trailing_high)
