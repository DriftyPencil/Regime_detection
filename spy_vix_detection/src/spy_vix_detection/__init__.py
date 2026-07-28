"""SPY/VIX market-regime detection package."""

from .data import MarketPoint, generate_demo_market_series, load_market_csv, save_market_csv
from .features import DEFAULT_FEATURES, MarketFeaturePoint, build_feature_points
from .framework import (
    DEFAULT_STRESS_WINDOWS,
    EarlyWarningMetric,
    EventWindowMetric,
    PanicEpisode,
    RegimeBehaviorMetric,
    RegimeEvaluationFrameworkReport,
    StressWindow,
    evaluate_regime_framework,
)
from .models import GaussianMarketHMM, MarketRegimeEstimate, MarketRegimeSpec
from .sources import RealDataDownloadResult, download_real_spy_vix_csv
from .training import NormalPanicTrainingResult, train_event_window_normal_panic_hmm, train_normal_panic_hmm
from .tuning import ThresholdTuningResult, tune_panic_and_warning_thresholds

__all__ = [
    "DEFAULT_FEATURES",
    "DEFAULT_STRESS_WINDOWS",
    "EarlyWarningMetric",
    "EventWindowMetric",
    "GaussianMarketHMM",
    "MarketFeaturePoint",
    "MarketPoint",
    "MarketRegimeEstimate",
    "MarketRegimeSpec",
    "NormalPanicTrainingResult",
    "PanicEpisode",
    "RealDataDownloadResult",
    "RegimeBehaviorMetric",
    "RegimeEvaluationFrameworkReport",
    "StressWindow",
    "ThresholdTuningResult",
    "__version__",
    "build_feature_points",
    "download_real_spy_vix_csv",
    "evaluate_regime_framework",
    "generate_demo_market_series",
    "load_market_csv",
    "save_market_csv",
    "train_event_window_normal_panic_hmm",
    "train_normal_panic_hmm",
    "tune_panic_and_warning_thresholds",
]

__version__ = "0.1.0"
