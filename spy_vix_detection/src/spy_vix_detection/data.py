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
                    label=label,
                )
            )
    return points


def save_market_csv(path: str | Path, points: list[MarketPoint]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["date", "spy_close", "vix_close", "regime"])
        writer.writeheader()
        for point in points:
            writer.writerow(
                {
                    "date": point.date,
                    "spy_close": f"{point.spy_close:.4f}",
                    "vix_close": f"{point.vix_close:.4f}",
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
