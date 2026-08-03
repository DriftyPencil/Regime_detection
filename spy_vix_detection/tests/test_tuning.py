from __future__ import annotations

import unittest

from spy_vix_detection.data import MarketPoint
from spy_vix_detection.features import build_feature_points
from spy_vix_detection.framework import StressWindow
from spy_vix_detection.models import MarketRegimeEstimate
from spy_vix_detection.tuning import _panic_threshold_grid, tune_panic_and_warning_thresholds


class ThresholdTuningTests(unittest.TestCase):
    def test_tunes_thresholds_with_custom_event_windows(self) -> None:
        feature_points = build_feature_points(
            [
                MarketPoint("2020-01-01", 100.0, 12.0),
                MarketPoint("2020-01-02", 101.0, 13.0),
                MarketPoint("2020-01-03", 100.0, 17.0),
                MarketPoint("2020-01-06", 96.0, 28.0),
                MarketPoint("2020-01-07", 95.0, 32.0),
                MarketPoint("2020-01-08", 96.0, 20.0),
            ]
        )
        estimates = [
            _estimate(0, 0.05),
            _estimate(1, 0.10),
            _estimate(2, 0.25),
            _estimate(3, 0.75),
            _estimate(4, 0.85),
            _estimate(5, 0.10),
        ]

        result = tune_panic_and_warning_thresholds(
            feature_points,
            estimates,
            transition_matrix=[[0.9, 0.1], [0.25, 0.75]],
            regime_names=["normal", "panic"],
            max_panic_false_positive_rate=0.35,
            max_warning_rate=0.6,
            event_windows=(
                StressWindow(
                    name="toy_panic",
                    start_date="2020-01-06",
                    end_date="2020-01-07",
                    description="toy panic",
                ),
            ),
        )

        self.assertGreater(result.known_event_panic_recall or 0.0, 0.0)
        self.assertLessEqual(result.outside_event_false_positive_rate or 0.0, 0.35)
        self.assertGreaterEqual(result.panic_probability_threshold, 0.05)

    def test_tunes_low_tail_thresholds_for_high_recall(self) -> None:
        feature_points = build_feature_points(
            [
                MarketPoint("2020-01-01", 100.0, 12.0),
                MarketPoint("2020-01-02", 100.5, 13.0),
                MarketPoint("2020-01-03", 99.0, 16.0),
                MarketPoint("2020-01-06", 97.0, 18.0),
                MarketPoint("2020-01-07", 98.0, 15.0),
            ]
        )
        estimates = [
            _estimate(0, 0.001),
            _estimate(1, 0.002),
            _estimate(2, 0.020),
            _estimate(3, 0.030),
            _estimate(4, 0.001),
        ]

        result = tune_panic_and_warning_thresholds(
            feature_points,
            estimates,
            transition_matrix=[[0.9, 0.1], [0.25, 0.75]],
            regime_names=["normal", "panic"],
            max_panic_false_positive_rate=0.1,
            max_warning_rate=0.8,
            event_windows=(
                StressWindow(
                    name="low_probability_panic",
                    start_date="2020-01-03",
                    end_date="2020-01-06",
                    description="toy low-posterior panic window",
                ),
            ),
        )

        self.assertLess(result.panic_probability_threshold, 0.05)
        self.assertAlmostEqual(result.known_event_panic_recall or 0.0, 1.0)

    def test_threshold_grid_includes_high_confidence_tail(self) -> None:
        grid = _panic_threshold_grid()

        self.assertIn(0.9999, grid)
        self.assertIn(0.99999, grid)
        self.assertIn(0.999999, grid)


def _estimate(step: int, panic_probability: float) -> MarketRegimeEstimate:
    return MarketRegimeEstimate(
        step=step,
        regime="panic" if panic_probability >= 0.5 else "normal",
        probabilities={"normal": 1.0 - panic_probability, "panic": panic_probability},
        log_likelihood_increment=-10.0,
        cumulative_log_likelihood=-10.0 * (step + 1),
        risk_score=0.08 * (1.0 - panic_probability) + 0.92 * panic_probability,
        anomaly_score=10.0,
    )


if __name__ == "__main__":
    unittest.main()
