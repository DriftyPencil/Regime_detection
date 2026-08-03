"""Market data loading and demo generation for SPY/VIX regimes."""

from __future__ import annotations

import csv
import math
import random
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from .math_utils import sample_categorical


@dataclass(frozen=True)
class MarketPoint:
    """One raw daily market observation."""

    date: str
    spy_close: float
    vix_close: float
    label: str | None = None
    spy_open: float | None = None
    spy_high: float | None = None
    spy_low: float | None = None
    spy_volume: float | None = None
    vix9d_close: float | None = None
    vix3m_close: float | None = None
    vix6m_close: float | None = None
    vvix_close: float | None = None
    put_call_total: float | None = None
    put_call_index: float | None = None
    put_call_equity: float | None = None
    treasury_10y2y: float | None = None
    treasury_10y3m: float | None = None
    nfci: float | None = None
    wti_close: float | None = None
    dollar_index: float | None = None
    hy_oas: float | None = None


def load_market_csv(
    path: str | Path,
    date_column: str = "date",
    price_column: str = "spy_close",
    vix_column: str = "vix_close",
    label_column: str = "regime",
) -> list[MarketPoint]:
    """Load SPY/VIX-style daily closes from CSV."""

    points: list[MarketPoint] = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        missing = [column for column in (date_column, price_column, vix_column) if column not in fieldnames]
        if missing:
            raise ValueError(f"CSV is missing required columns: {', '.join(missing)}")

        for row_number, row in enumerate(reader, start=2):
            try:
                spy_close = float(row[price_column])
                vix_close = float(row[vix_column])
            except ValueError as exc:
                raise ValueError(f"Non-numeric market value on CSV row {row_number}") from exc
            if spy_close <= 0.0 or vix_close <= 0.0:
                raise ValueError(f"Market values must be positive on CSV row {row_number}")

            label = row.get(label_column) or None
            points.append(
                MarketPoint(
                    date=row[date_column],
                    spy_close=spy_close,
                    vix_close=vix_close,
                    spy_open=_optional_float(row.get("spy_open"), row_number, "spy_open"),
                    spy_high=_optional_float(row.get("spy_high"), row_number, "spy_high"),
                    spy_low=_optional_float(row.get("spy_low"), row_number, "spy_low"),
                    spy_volume=_optional_float(row.get("spy_volume"), row_number, "spy_volume"),
                    vix9d_close=_optional_float(row.get("vix9d_close"), row_number, "vix9d_close"),
                    vix3m_close=_optional_float(row.get("vix3m_close"), row_number, "vix3m_close"),
                    vix6m_close=_optional_float(row.get("vix6m_close"), row_number, "vix6m_close"),
                    vvix_close=_optional_float(row.get("vvix_close"), row_number, "vvix_close"),
                    put_call_total=_optional_float(row.get("put_call_total"), row_number, "put_call_total"),
                    put_call_index=_optional_float(row.get("put_call_index"), row_number, "put_call_index"),
                    put_call_equity=_optional_float(row.get("put_call_equity"), row_number, "put_call_equity"),
                    treasury_10y2y=_optional_float(
                        row.get("treasury_10y2y"),
                        row_number,
                        "treasury_10y2y",
                        allow_non_positive=True,
                    ),
                    treasury_10y3m=_optional_float(
                        row.get("treasury_10y3m"),
                        row_number,
                        "treasury_10y3m",
                        allow_non_positive=True,
                    ),
                    nfci=_optional_float(row.get("nfci"), row_number, "nfci", allow_non_positive=True),
                    wti_close=_optional_float(row.get("wti_close"), row_number, "wti_close", allow_non_positive=True),
                    dollar_index=_optional_float(row.get("dollar_index"), row_number, "dollar_index"),
                    hy_oas=_optional_float(row.get("hy_oas"), row_number, "hy_oas"),
                    label=label,
                )
            )
    return points


def save_market_csv(path: str | Path, points: list[MarketPoint]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "date",
                "spy_close",
                "vix_close",
                "spy_open",
                "spy_high",
                "spy_low",
                "spy_volume",
                "vix9d_close",
                "vix3m_close",
                "vix6m_close",
                "vvix_close",
                "put_call_total",
                "put_call_index",
                "put_call_equity",
                "treasury_10y2y",
                "treasury_10y3m",
                "nfci",
                "wti_close",
                "dollar_index",
                "hy_oas",
                "regime",
            ],
        )
        writer.writeheader()
        for point in points:
            writer.writerow(
                {
                    "date": point.date,
                    "spy_close": f"{point.spy_close:.4f}",
                    "vix_close": f"{point.vix_close:.4f}",
                    "spy_open": _format_optional(point.spy_open),
                    "spy_high": _format_optional(point.spy_high),
                    "spy_low": _format_optional(point.spy_low),
                    "spy_volume": _format_optional(point.spy_volume),
                    "vix9d_close": _format_optional(point.vix9d_close),
                    "vix3m_close": _format_optional(point.vix3m_close),
                    "vix6m_close": _format_optional(point.vix6m_close),
                    "vvix_close": _format_optional(point.vvix_close),
                    "put_call_total": _format_optional(point.put_call_total),
                    "put_call_index": _format_optional(point.put_call_index),
                    "put_call_equity": _format_optional(point.put_call_equity),
                    "treasury_10y2y": _format_optional(point.treasury_10y2y),
                    "treasury_10y3m": _format_optional(point.treasury_10y3m),
                    "nfci": _format_optional(point.nfci),
                    "wti_close": _format_optional(point.wti_close),
                    "dollar_index": _format_optional(point.dollar_index),
                    "hy_oas": _format_optional(point.hy_oas),
                    "regime": point.label or "",
                }
            )


def generate_demo_market_series(steps: int = 756, seed: int = 17) -> list[MarketPoint]:
    """Generate a reproducible SPY/VIX-like daily stream with normal/panic states."""

    if steps <= 0:
        return []

    rng = random.Random(seed)
    transitions = [[0.975, 0.025], [0.16, 0.84]]
    labels = ["normal", "panic"]
    state = 0
    price = 400.0
    vix = 17.0
    current_date = date(2019, 1, 2)
    points: list[MarketPoint] = []

    while len(points) < steps:
        if current_date.weekday() < 5:
            state = sample_categorical(transitions[state], rng) if points else state
            if state == 0:
                daily_return = rng.gauss(0.00045, 0.0085)
                target_vix = 16.5 + max(0.0, -daily_return) * 135.0
                vix_noise = rng.gauss(0.0, 1.25)
                vix = 0.82 * vix + 0.18 * target_vix + vix_noise
            else:
                daily_return = rng.gauss(-0.0065, 0.026)
                target_vix = 42.0 + max(0.0, -daily_return) * 220.0
                vix_noise = rng.gauss(0.0, 4.0)
                vix = 0.72 * vix + 0.28 * target_vix + vix_noise

            price *= math.exp(daily_return)
            vix = min(85.0, max(9.0, vix))
            points.append(
                MarketPoint(
                    date=current_date.isoformat(),
                    spy_close=price,
                    vix_close=vix,
                    label=labels[state],
                )
            )
        current_date += timedelta(days=1)

    return points


def _optional_float(
    value: str | None,
    row_number: int,
    column: str,
    allow_non_positive: bool = False,
) -> float | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    try:
        parsed = float(stripped)
    except ValueError as exc:
        raise ValueError(f"Non-numeric {column} value on CSV row {row_number}") from exc
    if parsed <= 0.0 and not allow_non_positive:
        raise ValueError(f"{column} must be positive on CSV row {row_number}")
    return parsed


def _format_optional(value: float | None) -> str:
    return "" if value is None else f"{value:.6f}"
