"""Cloud-service telemetry simulation for online regime-detection demos."""

from __future__ import annotations

import csv
import math
import random
from dataclasses import dataclass
from pathlib import Path

from .math_utils import normalize_probs, sample_categorical
from .models import RegimeSpec


DEFAULT_FEATURES = (
    "requests_per_second",
    "error_rate",
    "p95_latency_ms",
    "egress_mb",
    "auth_fail_rate",
    "unique_source_ips",
    "cpu_pct",
    "payload_entropy",
)


@dataclass(frozen=True)
class TelemetryPoint:
    """One service-level telemetry sample."""

    timestamp: int
    true_regime: str
    values: dict[str, float]

    def observation(self, features: tuple[str, ...] = DEFAULT_FEATURES) -> list[float]:
        return [self.values[feature] for feature in features]


def default_cloud_regimes(features: tuple[str, ...] = DEFAULT_FEATURES) -> list[RegimeSpec]:
    """Return calibrated regime profiles for common cloud telemetry signals."""

    profiles = {
        "normal": {
            "means": {
                "requests_per_second": 950.0,
                "error_rate": 0.012,
                "p95_latency_ms": 115.0,
                "egress_mb": 78.0,
                "auth_fail_rate": 0.006,
                "unique_source_ips": 135.0,
                "cpu_pct": 42.0,
                "payload_entropy": 2.7,
            },
            "variances": {
                "requests_per_second": 120.0**2,
                "error_rate": 0.006**2,
                "p95_latency_ms": 18.0**2,
                "egress_mb": 15.0**2,
                "auth_fail_rate": 0.003**2,
                "unique_source_ips": 25.0**2,
                "cpu_pct": 8.0**2,
                "payload_entropy": 0.18**2,
            },
            "threat_score": 0.03,
            "description": "Baseline traffic with low error and auth-failure rates.",
        },
        "traffic_burst": {
            "means": {
                "requests_per_second": 2450.0,
                "error_rate": 0.018,
                "p95_latency_ms": 185.0,
                "egress_mb": 135.0,
                "auth_fail_rate": 0.01,
                "unique_source_ips": 360.0,
                "cpu_pct": 72.0,
                "payload_entropy": 2.9,
            },
            "variances": {
                "requests_per_second": 260.0**2,
                "error_rate": 0.009**2,
                "p95_latency_ms": 35.0**2,
                "egress_mb": 26.0**2,
                "auth_fail_rate": 0.006**2,
                "unique_source_ips": 65.0**2,
                "cpu_pct": 10.0**2,
                "payload_entropy": 0.22**2,
            },
            "threat_score": 0.2,
            "description": "High demand pattern that may be benign or early denial-of-service pressure.",
        },
        "service_degradation": {
            "means": {
                "requests_per_second": 820.0,
                "error_rate": 0.085,
                "p95_latency_ms": 460.0,
                "egress_mb": 70.0,
                "auth_fail_rate": 0.012,
                "unique_source_ips": 150.0,
                "cpu_pct": 88.0,
                "payload_entropy": 2.8,
            },
            "variances": {
                "requests_per_second": 110.0**2,
                "error_rate": 0.025**2,
                "p95_latency_ms": 75.0**2,
                "egress_mb": 14.0**2,
                "auth_fail_rate": 0.006**2,
                "unique_source_ips": 30.0**2,
                "cpu_pct": 7.0**2,
                "payload_entropy": 0.2**2,
            },
            "threat_score": 0.45,
            "description": "Operational instability with elevated errors and latency.",
        },
        "credential_attack": {
            "means": {
                "requests_per_second": 1300.0,
                "error_rate": 0.035,
                "p95_latency_ms": 230.0,
                "egress_mb": 100.0,
                "auth_fail_rate": 0.14,
                "unique_source_ips": 950.0,
                "cpu_pct": 74.0,
                "payload_entropy": 4.25,
            },
            "variances": {
                "requests_per_second": 170.0**2,
                "error_rate": 0.015**2,
                "p95_latency_ms": 50.0**2,
                "egress_mb": 23.0**2,
                "auth_fail_rate": 0.035**2,
                "unique_source_ips": 180.0**2,
                "cpu_pct": 11.0**2,
                "payload_entropy": 0.35**2,
            },
            "threat_score": 0.86,
            "description": "Authentication failures across many sources, consistent with credential stuffing.",
        },
        "data_exfiltration": {
            "means": {
                "requests_per_second": 1080.0,
                "error_rate": 0.022,
                "p95_latency_ms": 205.0,
                "egress_mb": 620.0,
                "auth_fail_rate": 0.018,
                "unique_source_ips": 210.0,
                "cpu_pct": 63.0,
                "payload_entropy": 4.75,
            },
            "variances": {
                "requests_per_second": 135.0**2,
                "error_rate": 0.01**2,
                "p95_latency_ms": 42.0**2,
                "egress_mb": 105.0**2,
                "auth_fail_rate": 0.009**2,
                "unique_source_ips": 42.0**2,
                "cpu_pct": 9.0**2,
                "payload_entropy": 0.28**2,
            },
            "threat_score": 0.92,
            "description": "Unusually large outbound volume and high payload entropy.",
        },
    }

    regimes = []
    for name, profile in profiles.items():
        regimes.append(
            RegimeSpec(
                name=name,
                means=tuple(profile["means"][feature] for feature in features),
                variances=tuple(profile["variances"][feature] for feature in features),
                threat_score=float(profile["threat_score"]),
                description=str(profile["description"]),
            )
        )
    return regimes


def default_transition_matrix(regime_count: int, stay_probability: float = 0.94) -> list[list[float]]:
    """Build a sticky transition matrix for simulated traffic."""

    switch_probability = (1.0 - stay_probability) / (regime_count - 1)
    matrix = []
    for index in range(regime_count):
        row = [switch_probability for _ in range(regime_count)]
        row[index] = stay_probability
        matrix.append(row)
    return matrix


class CloudTrafficSimulator:
    """Generate cloud-service time-series with latent regimes and attacks."""

    def __init__(
        self,
        regimes: list[RegimeSpec] | None = None,
        features: tuple[str, ...] = DEFAULT_FEATURES,
        transition_matrix: list[list[float]] | None = None,
        seed: int | None = None,
        start_timestamp: int = 0,
        seconds_per_step: int = 60,
    ) -> None:
        self.features = features
        self.regimes = regimes if regimes is not None else default_cloud_regimes(features)
        self.transition_matrix = (
            [normalize_probs(row) for row in transition_matrix]
            if transition_matrix is not None
            else default_transition_matrix(len(self.regimes))
        )
        self.rng = random.Random(seed)
        self.start_timestamp = start_timestamp
        self.seconds_per_step = seconds_per_step

    def generate(self, steps: int = 240, initial_regime: str = "normal") -> list[TelemetryPoint]:
        """Generate a stream of telemetry points."""

        if steps <= 0:
            return []
        state = self._regime_index(initial_regime)
        points = []

        for step in range(steps):
            if step > 0:
                state = sample_categorical(self.transition_matrix[state], self.rng)
            regime = self.regimes[state]
            values = {}
            for feature, mean, variance in zip(self.features, regime.means, regime.variances, strict=True):
                sampled = self.rng.gauss(mean, math.sqrt(max(variance, 1.0e-9)))
                values[feature] = self._clamp_feature(feature, sampled)
            points.append(
                TelemetryPoint(
                    timestamp=self.start_timestamp + step * self.seconds_per_step,
                    true_regime=regime.name,
                    values=values,
                )
            )
        return points

    def save_csv(self, path: str | Path, points: list[TelemetryPoint]) -> None:
        """Persist generated telemetry for repeatable demos."""

        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", newline="", encoding="utf-8") as handle:
            fieldnames = ["timestamp", "true_regime", *self.features]
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for point in points:
                row = {"timestamp": point.timestamp, "true_regime": point.true_regime}
                row.update(point.values)
                writer.writerow(row)

    def _regime_index(self, name: str) -> int:
        for index, regime in enumerate(self.regimes):
            if regime.name == name:
                return index
        raise ValueError(f"Unknown regime: {name}")

    @staticmethod
    def _clamp_feature(feature: str, value: float) -> float:
        if feature in {"error_rate", "auth_fail_rate"}:
            return min(1.0, max(0.0, value))
        if feature == "cpu_pct":
            return min(100.0, max(0.0, value))
        if feature == "payload_entropy":
            return min(8.0, max(0.0, value))
        return max(0.0, value)


def observations_from_points(points: list[TelemetryPoint], features: tuple[str, ...] = DEFAULT_FEATURES) -> list[list[float]]:
    return [point.observation(features) for point in points]


def labels_from_points(points: list[TelemetryPoint]) -> list[str]:
    return [point.true_regime for point in points]
