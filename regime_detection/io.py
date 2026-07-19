"""CSV loading helpers for cloud telemetry time-series."""

from __future__ import annotations

import csv
from pathlib import Path

from .simulation import DEFAULT_FEATURES


def load_csv_timeseries(
    path: str | Path,
    features: tuple[str, ...] = DEFAULT_FEATURES,
    label_column: str = "true_regime",
) -> tuple[list[list[float]], list[str] | None]:
    """Load telemetry observations and optional labels from a CSV file."""

    observations: list[list[float]] = []
    labels: list[str] = []
    saw_label = False

    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = [feature for feature in features if feature not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"CSV is missing required feature columns: {', '.join(missing)}")

        for row_number, row in enumerate(reader, start=2):
            try:
                observations.append([float(row[feature]) for feature in features])
            except ValueError as exc:
                raise ValueError(f"Non-numeric feature value on CSV row {row_number}") from exc

            if label_column in row and row[label_column]:
                saw_label = True
                labels.append(row[label_column])

    if saw_label and len(labels) != len(observations):
        raise ValueError(f"Column {label_column!r} must be populated for every row when present")

    return observations, labels if saw_label else None
