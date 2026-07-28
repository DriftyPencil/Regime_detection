"""Online regime detection for cloud-service telemetry."""

from .agents import ThreatManagementSimulator
from .evaluation import EvaluationReport, evaluate_hmm, evaluate_particle_filter
from .huawei import (
    HUAWEI_2023_RELEASE_DOC,
    HUAWEI_2025_RELEASE_DOC,
    HuaweiTelemetrySeries,
    calibrate_huawei_traffic_regimes,
    load_huawei_2023_public_requests,
)
from .models import (
    GaussianHMM,
    OnlineRegimeEstimate,
    ParticleFilter,
    ParticleFilterEstimate,
    RegimeSpec,
)
from .simulation import CloudTrafficSimulator, TelemetryPoint, default_cloud_regimes

__all__ = [
    "CloudTrafficSimulator",
    "EvaluationReport",
    "GaussianHMM",
    "HUAWEI_2023_RELEASE_DOC",
    "HUAWEI_2025_RELEASE_DOC",
    "HuaweiTelemetrySeries",
    "OnlineRegimeEstimate",
    "ParticleFilter",
    "ParticleFilterEstimate",
    "RegimeSpec",
    "TelemetryPoint",
    "ThreatManagementSimulator",
    "calibrate_huawei_traffic_regimes",
    "default_cloud_regimes",
    "evaluate_hmm",
    "evaluate_particle_filter",
    "load_huawei_2023_public_requests",
]
