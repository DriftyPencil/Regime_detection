"""Load Huawei Cloud production FaaS traces into online detector features.

The Huawei public releases are large, so this module avoids dataframe
dependencies and streams the CSV rows with the standard library. The 2023
public trace is a wide per-minute request table:

    day,time,0,1,2,...,5092

where each numbered column is an anonymized function ID and each cell is the
number of invocations for that function in that minute.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

from .models import RegimeSpec


HUAWEI_RELEASE_REPO = "https://github.com/sir-lab/data-release"
HUAWEI_2023_RELEASE_DOC = f"{HUAWEI_RELEASE_REPO}/blob/main/README_data_release_2023.md"
HUAWEI_2025_RELEASE_DOC = f"{HUAWEI_RELEASE_REPO}/blob/main/README_data_release_2025.md"

HUAWEI_TRAFFIC_FEATURES = (
    "requests_per_minute",
    "active_functions",
    "mean_requests_per_active_function",
    "max_function_requests",
    "request_imbalance",
    "request_change",
)


@dataclass(frozen=True)
class HuaweiTelemetrySeries:
    """Detector-ready observation stream derived from Huawei trace files."""

    source: str
    features: tuple[str, ...]
    observations: list[list[float]]
    timestamps: list[float]
    labels: list[str] | None = None


def load_huawei_2023_public_requests(
    path: str | Path,
    function_ids: set[str] | None = None,
    max_rows: int | None = None,
) -> HuaweiTelemetrySeries:
    """Load Huawei 2023 public per-minute request traces.

    `path` may point directly at the `requests_minute` directory or at a common
    downloaded parent directory such as `public_dataset`,
    `public_dataset/csv_files`, or the repository-style `datasets` root.
    """

    requests_dir = _resolve_requests_minute_dir(Path(path))
    files = sorted(requests_dir.glob("*.csv"))
    if not files:
        raise ValueError(f"No Huawei request CSV files found in {requests_dir}")

    observations: list[list[float]] = []
    timestamps: list[float] = []
    previous_total = 0.0

    for file_path in files:
        with file_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                continue
            function_columns = _select_function_columns(reader.fieldnames, function_ids)
            if not function_columns:
                raise ValueError(
                    f"No function columns found in {file_path}. Expected columns such as day,time,0,1,..."
                )

            for row_index, row in enumerate(reader):
                values = [_parse_float(row.get(column)) for column in function_columns]
                nonzero_values = [value for value in values if value > 0.0]
                total_requests = sum(nonzero_values)
                active_functions = float(len(nonzero_values))
                max_requests = max(nonzero_values) if nonzero_values else 0.0
                mean_active = total_requests / active_functions if active_functions > 0.0 else 0.0
                imbalance = max_requests / mean_active if mean_active > 0.0 else 0.0
                change = abs(total_requests - previous_total)
                previous_total = total_requests

                observations.append(
                    [
                        total_requests,
                        active_functions,
                        mean_active,
                        max_requests,
                        imbalance,
                        change,
                    ]
                )
                timestamps.append(_timestamp_from_row(row, file_path, row_index))

                if max_rows is not None and len(observations) >= max_rows:
                    return HuaweiTelemetrySeries(
                        source=f"Huawei 2023 public requests: {requests_dir}",
                        features=HUAWEI_TRAFFIC_FEATURES,
                        observations=observations,
                        timestamps=timestamps,
                    )

    return HuaweiTelemetrySeries(
        source=f"Huawei 2023 public requests: {requests_dir}",
        features=HUAWEI_TRAFFIC_FEATURES,
        observations=observations,
        timestamps=timestamps,
    )


def calibrate_huawei_traffic_regimes(
    observations: list[list[float]],
    features: tuple[str, ...] = HUAWEI_TRAFFIC_FEATURES,
    regime_count: int = 4,
) -> list[RegimeSpec]:
    """Create traffic regimes from quantile buckets of real Huawei telemetry.

    Huawei public traffic traces are unlabeled, so this calibration is
    unsupervised. It ranks each minute by a composite traffic-pressure score and
    estimates one diagonal Gaussian emission profile per quantile bucket.
    """

    if not observations:
        raise ValueError("Cannot calibrate regimes from an empty Huawei trace")
    if regime_count < 2:
        raise ValueError("At least two Huawei traffic regimes are required")
    if regime_count > len(observations):
        raise ValueError("regime_count cannot exceed number of observations")

    scores = _traffic_pressure_scores(observations)
    sorted_indices = sorted(range(len(observations)), key=lambda index: scores[index])
    buckets = _quantile_buckets(sorted_indices, regime_count)
    names = _traffic_regime_names(regime_count)
    threat_scores = _traffic_threat_scores(regime_count)

    regimes: list[RegimeSpec] = []
    for bucket_index, bucket in enumerate(buckets):
        rows = [observations[index] for index in bucket]
        means = _column_means(rows)
        variances = _column_variances(rows, means)
        regimes.append(
            RegimeSpec(
                name=names[bucket_index],
                means=tuple(means),
                variances=tuple(max(variance, 1.0e-6) for variance in variances),
                threat_score=threat_scores[bucket_index],
                description=(
                    "Unsupervised Huawei traffic-pressure regime calibrated from "
                    f"{len(rows)} real trace minutes."
                ),
            )
        )
    return regimes


def _resolve_requests_minute_dir(path: Path) -> Path:
    candidates = [
        path if path.name == "requests_minute" else path / "__not_requests_minute__",
        path / "requests_minute",
        path / "csv_files" / "requests_minute",
        path / "public_dataset" / "requests_minute",
        path / "public_dataset" / "csv_files" / "requests_minute",
        path / "datasets" / "public_dataset" / "requests_minute",
        path / "datasets" / "public_dataset" / "csv_files" / "requests_minute",
    ]
    for candidate in candidates:
        if candidate.is_dir() and any(candidate.glob("*.csv")):
            return candidate
    raise ValueError(
        "Could not find Huawei 2023 public requests_minute CSVs. "
        f"Checked under {path}."
    )


def _select_function_columns(fieldnames: list[str], function_ids: set[str] | None) -> list[str]:
    metadata_columns = {"", "day", "time", "timestamp", "minute"}
    columns = [
        name
        for name in fieldnames
        if name.strip() not in metadata_columns and name.strip().isdigit()
    ]
    if function_ids is None:
        return columns
    return [name for name in columns if name in function_ids]


def _parse_float(value: str | None) -> float:
    if value is None:
        return 0.0
    stripped = value.strip()
    if not stripped or stripped.lower() == "nan":
        return 0.0
    try:
        parsed = float(stripped)
    except ValueError:
        return 0.0
    if math.isnan(parsed) or math.isinf(parsed):
        return 0.0
    return max(0.0, parsed)


def _timestamp_from_row(row: dict[str, str], file_path: Path, row_index: int) -> float:
    for column in ("time", "timestamp", "minute"):
        if column in row and row[column]:
            return _parse_float(row[column])

    day_value = row.get("day")
    if day_value:
        return _parse_float(day_value) * 86_400.0 + row_index * 60.0

    day_from_filename = _day_from_filename(file_path)
    return day_from_filename * 86_400.0 + row_index * 60.0


def _day_from_filename(file_path: Path) -> int:
    digits = "".join(character for character in file_path.stem if character.isdigit())
    return int(digits) if digits else 0


def _traffic_pressure_scores(observations: list[list[float]]) -> list[float]:
    columns = list(zip(*observations, strict=True))
    means = [sum(column) / len(column) for column in columns]
    stds = []
    for column, mean in zip(columns, means, strict=True):
        variance = sum((value - mean) ** 2 for value in column) / max(1, len(column) - 1)
        stds.append(math.sqrt(max(variance, 1.0e-9)))

    weights = [1.0, 0.45, 0.35, 0.75, 0.35, 0.65]
    scores = []
    for row in observations:
        score = 0.0
        for value, mean, std, weight in zip(row, means, stds, weights, strict=True):
            score += weight * ((value - mean) / std)
        scores.append(score)
    return scores


def _quantile_buckets(sorted_indices: list[int], regime_count: int) -> list[list[int]]:
    buckets: list[list[int]] = []
    count = len(sorted_indices)
    for bucket_index in range(regime_count):
        start = bucket_index * count // regime_count
        end = (bucket_index + 1) * count // regime_count
        buckets.append(sorted_indices[start:end])
    return buckets


def _traffic_regime_names(regime_count: int) -> list[str]:
    defaults = ["quiet", "normal", "busy", "traffic_burst", "extreme_burst"]
    if regime_count <= len(defaults):
        return defaults[:regime_count]
    names = defaults[:]
    for index in range(len(defaults), regime_count):
        names.append(f"traffic_regime_{index}")
    return names


def _traffic_threat_scores(regime_count: int) -> list[float]:
    if regime_count == 1:
        return [0.05]
    return [0.03 + 0.57 * index / (regime_count - 1) for index in range(regime_count)]


def _column_means(rows: list[list[float]]) -> list[float]:
    return [sum(column) / len(column) for column in zip(*rows, strict=True)]


def _column_variances(rows: list[list[float]], means: list[float]) -> list[float]:
    if len(rows) < 2:
        return [1.0 for _ in means]
    variances = []
    for column, mean in zip(zip(*rows, strict=True), means, strict=True):
        variances.append(sum((value - mean) ** 2 for value in column) / (len(rows) - 1))
    return variances
