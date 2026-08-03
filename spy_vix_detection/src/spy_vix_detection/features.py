"""Feature engineering for SPY/VIX normal-vs-panic detection."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .data import MarketPoint


DEFAULT_FEATURES = (
    "spy_return_pct",
    "spy_return_3d_pct",
    "spy_return_5d_pct",
    "spy_gap_pct",
    "spy_intraday_range_pct",
    "spy_close_location",
    "spy_volume_zscore_20d",
    "realized_vol_5d",
    "realized_vol_20d",
    "vol_ratio_5d_20d",
    "vix_level",
    "vix_change",
    "vix_change_5d",
    "vix_zscore_20d",
    "drawdown_20d",
    "drawdown_60d",
    "vix9d_level",
    "vix3m_level",
    "vix6m_level",
    "vix9d_vix_ratio",
    "vix_vix3m_ratio",
    "vix3m_vix6m_ratio",
    "vix_term_slope_9d_3m",
    "vix_term_slope_1m_3m",
    "vvix_vix_ratio",
    "vvix_change_5d",
    "vvix_zscore_20d",
    "put_call_total",
    "put_call_index",
    "put_call_equity",
    "put_call_total_change_5d",
    "put_call_total_zscore_20d",
    "treasury_10y2y",
    "treasury_10y3m",
    "treasury_10y2y_change_20d",
    "treasury_10y3m_change_20d",
    "nfci",
    "nfci_change_4w",
    "wti_return_5d_pct",
    "dollar_index_return_5d_pct",
    "hy_oas",
    "hy_oas_change_5d",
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
    spy_volume_values: list[float] = []
    vvix_values: list[float] = []
    put_call_total_values: list[float] = []
    treasury_10y2y_values: list[float] = []
    treasury_10y3m_values: list[float] = []
    nfci_values: list[float] = []
    wti_values: list[float] = []
    dollar_index_values: list[float] = []
    hy_oas_values: list[float] = []
    feature_points: list[MarketFeaturePoint] = []

    for index, point in enumerate(points):
        if index == 0:
            spy_return_pct = 0.0
            vix_change = 0.0
            spy_gap_pct = 0.0
        else:
            previous = points[index - 1]
            spy_return_pct = 100.0 * math.log(point.spy_close / previous.spy_close)
            vix_change = point.vix_close - previous.vix_close
            spy_gap_pct = (
                100.0 * math.log(point.spy_open / previous.spy_close)
                if point.spy_open is not None
                else 0.0
            )
        returns.append(spy_return_pct)
        vix_values.append(point.vix_close)
        vix9d_level = point.vix9d_close or point.vix_close
        vix3m_level = point.vix3m_close or point.vix_close
        vix6m_level = point.vix6m_close or vix3m_level
        vvix_level = point.vvix_close or 0.0
        put_call_total = point.put_call_total or 1.0
        put_call_index = point.put_call_index or put_call_total
        put_call_equity = point.put_call_equity or put_call_total
        spy_volume = point.spy_volume or 0.0
        treasury_10y2y = point.treasury_10y2y if point.treasury_10y2y is not None else 0.0
        treasury_10y3m = point.treasury_10y3m if point.treasury_10y3m is not None else 0.0
        nfci = point.nfci if point.nfci is not None else 0.0
        wti_close = point.wti_close or 0.0
        dollar_index = point.dollar_index or 0.0
        hy_oas = point.hy_oas or 0.0
        spy_volume_values.append(spy_volume)
        vvix_values.append(vvix_level)
        put_call_total_values.append(put_call_total)
        treasury_10y2y_values.append(treasury_10y2y)
        treasury_10y3m_values.append(treasury_10y3m)
        nfci_values.append(nfci)
        wti_values.append(wti_close)
        dollar_index_values.append(dollar_index)
        hy_oas_values.append(hy_oas)

        realized_vol_5d = _annualized_realized_vol(returns[-5:])
        realized_vol_20d = _annualized_realized_vol(returns[-20:])
        spy_intraday_range_pct, spy_close_location = _range_features(point)

        values = {
            "spy_return_pct": spy_return_pct,
            "spy_return_3d_pct": _cumulative_return_pct(returns[-3:]),
            "spy_return_5d_pct": _cumulative_return_pct(returns[-5:]),
            "spy_gap_pct": spy_gap_pct,
            "spy_intraday_range_pct": spy_intraday_range_pct,
            "spy_close_location": spy_close_location,
            "spy_volume_zscore_20d": _zscore_latest_nonzero(spy_volume_values[-20:]),
            "realized_vol_5d": realized_vol_5d,
            "realized_vol_20d": realized_vol_20d,
            "vol_ratio_5d_20d": realized_vol_5d / max(realized_vol_20d, 1.0e-6),
            "vix_level": point.vix_close,
            "vix_change": vix_change,
            "vix_change_5d": _window_change(vix_values, 5),
            "vix_zscore_20d": _zscore_latest(vix_values[-20:]),
            "drawdown_20d": _drawdown_pct(points, index, window=20),
            "drawdown_60d": _drawdown_pct(points, index, window=60),
            "vix9d_level": vix9d_level,
            "vix3m_level": vix3m_level,
            "vix6m_level": vix6m_level,
            "vix9d_vix_ratio": _ratio(vix9d_level, point.vix_close),
            "vix_vix3m_ratio": _ratio(point.vix_close, vix3m_level),
            "vix3m_vix6m_ratio": _ratio(vix3m_level, vix6m_level),
            "vix_term_slope_9d_3m": vix9d_level - vix3m_level,
            "vix_term_slope_1m_3m": point.vix_close - vix3m_level,
            "vvix_vix_ratio": _ratio(vvix_level, point.vix_close) if vvix_level > 0.0 else 0.0,
            "vvix_change_5d": _window_change(vvix_values, 5) if vvix_level > 0.0 else 0.0,
            "vvix_zscore_20d": _zscore_latest_nonzero(vvix_values[-20:]),
            "put_call_total": put_call_total,
            "put_call_index": put_call_index,
            "put_call_equity": put_call_equity,
            "put_call_total_change_5d": _window_change(put_call_total_values, 5),
            "put_call_total_zscore_20d": _zscore_latest(put_call_total_values[-20:]),
            "treasury_10y2y": treasury_10y2y,
            "treasury_10y3m": treasury_10y3m,
            "treasury_10y2y_change_20d": _window_change(treasury_10y2y_values, 20),
            "treasury_10y3m_change_20d": _window_change(treasury_10y3m_values, 20),
            "nfci": nfci,
            "nfci_change_4w": _window_change(nfci_values, 20),
            "wti_return_5d_pct": _price_return_pct(wti_values, 5),
            "dollar_index_return_5d_pct": _price_return_pct(dollar_index_values, 5),
            "hy_oas": hy_oas,
            "hy_oas_change_5d": _window_change(hy_oas_values, 5),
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


def _zscore_latest_nonzero(values: list[float]) -> float:
    nonzero_values = [value for value in values if value > 0.0]
    if len(nonzero_values) < 2 or values[-1] <= 0.0:
        return 0.0
    return _zscore_latest(nonzero_values)


def _drawdown_pct(points: list[MarketPoint], index: int, window: int) -> float:
    start = max(0, index - window + 1)
    trailing_high = max(point.spy_close for point in points[start : index + 1])
    if trailing_high <= 0.0:
        return 0.0
    return max(0.0, 100.0 * (trailing_high - points[index].spy_close) / trailing_high)


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / max(denominator, 1.0e-9)


def _range_features(point: MarketPoint) -> tuple[float, float]:
    if point.spy_high is None or point.spy_low is None or point.spy_high <= point.spy_low:
        return 0.0, 0.0
    intraday_range_pct = 100.0 * (point.spy_high - point.spy_low) / point.spy_close
    close_location = 2.0 * ((point.spy_close - point.spy_low) / (point.spy_high - point.spy_low)) - 1.0
    return intraday_range_pct, close_location


def _price_return_pct(values: list[float], window: int) -> float:
    latest = values[-1]
    if latest <= 0.0 or len(values) <= window or values[-window - 1] <= 0.0:
        return 0.0
    return 100.0 * math.log(latest / values[-window - 1])
