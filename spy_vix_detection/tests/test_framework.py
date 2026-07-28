from __future__ import annotations

import unittest

from spy_vix_detection.features import build_feature_points
from spy_vix_detection.framework import StressWindow, evaluate_regime_framework
from spy_vix_detection.models import MarketRegimeEstimate
from spy_vix_detection.data import MarketPoint


class EvaluationFrameworkTests(unittest.TestCase):
    def test_event_recall_and_false_positive_rate(self) -> None:
        feature_points = build_feature_points(
            [
                MarketPoint("2020-01-01", 100.0, 12.0),
                MarketPoint("2020-01-02", 101.0, 13.0),
                MarketPoint("2020-01-03", 99.0, 20.0),
                MarketPoint("2020-01-06", 95.0, 35.0),
                MarketPoint("2020-01-07", 96.0, 28.0),
                MarketPoint("2020-01-08", 97.0, 19.0),
            ]
        )
        estimates = [
            _estimate(index, "normal", 0.05) for index in range(2)
        ] + [
            _estimate(2, "panic", 0.8),
            _estimate(3, "panic", 0.9),
            _estimate(4, "normal", 0.2),
            _estimate(5, "panic", 0.7),
        ]

        report = evaluate_regime_framework(
            feature_points,
            estimates,
            event_windows=(
                StressWindow(
                    name="test_stress",
                    start_date="2020-01-03",
                    end_date="2020-01-07",
                    description="test window",
                ),
            ),
            panic_probability_threshold=0.5,
        )

        self.assertEqual(report.known_event_days, 3)
        self.assertAlmostEqual(report.known_event_panic_recall or 0.0, 2 / 3)
        self.assertAlmostEqual(report.outside_event_false_positive_rate or 0.0, 1 / 3)
        self.assertEqual(report.event_windows[0].first_panic_date, "2020-01-03")
        self.assertEqual(report.event_windows[0].trading_days_to_first_panic, 0)

    def test_panic_episodes_are_grouped_contiguously(self) -> None:
        feature_points = build_feature_points(
            [
                MarketPoint("2020-01-01", 100.0, 12.0),
                MarketPoint("2020-01-02", 99.0, 14.0),
                MarketPoint("2020-01-03", 98.0, 20.0),
                MarketPoint("2020-01-06", 101.0, 16.0),
                MarketPoint("2020-01-07", 100.0, 24.0),
            ]
        )
        estimates = [
            _estimate(0, "normal", 0.1),
            _estimate(1, "panic", 0.6),
            _estimate(2, "panic", 0.7),
            _estimate(3, "normal", 0.2),
            _estimate(4, "panic", 0.8),
        ]

        report = evaluate_regime_framework(
            feature_points,
            estimates,
            event_windows=(),
            panic_probability_threshold=0.5,
        )

        self.assertEqual(len(report.panic_episodes), 2)
        self.assertEqual(report.panic_episodes[0].start_date, "2020-01-02")
        self.assertEqual(report.panic_episodes[0].end_date, "2020-01-03")
        self.assertEqual(report.panic_episodes[0].trading_days, 2)

    def test_early_warning_reports_lead_time(self) -> None:
        feature_points = build_feature_points(
            [
                MarketPoint("2020-01-01", 100.0, 12.0),
                MarketPoint("2020-01-02", 100.5, 13.0),
                MarketPoint("2020-01-03", 101.0, 15.0),
                MarketPoint("2020-01-06", 99.0, 20.0),
                MarketPoint("2020-01-07", 95.0, 35.0),
            ]
        )
        estimates = [
            _estimate(0, "normal", 0.05),
            _estimate(1, "normal", 0.12),
            _estimate(2, "normal", 0.24),
            _estimate(3, "normal", 0.2),
            _estimate(4, "panic", 0.8),
        ]

        report = evaluate_regime_framework(
            feature_points,
            estimates,
            event_windows=(
                StressWindow(
                    name="test_breakout",
                    start_date="2020-01-06",
                    end_date="2020-01-07",
                    description="test breakout",
                ),
            ),
            panic_probability_threshold=0.5,
            warning_probability_threshold=0.2,
            early_warning_lookback_days=3,
            early_warning_horizon_days=2,
            transition_matrix=[[0.8, 0.2], [0.3, 0.7]],
            regime_names=["normal", "panic"],
        )

        warning = report.early_warning_windows[0]
        self.assertTrue(warning.warning_detected)
        self.assertEqual(warning.first_warning_date, "2020-01-01")
        self.assertEqual(warning.trading_days_lead, 3)
        self.assertTrue(warning.warning_detected_before_first_panic)
        self.assertEqual(warning.first_warning_before_first_panic_date, "2020-01-02")
        self.assertEqual(warning.trading_days_lead_to_first_panic, 3)
        self.assertGreater(report.early_warning_hit_rate or 0.0, 0.0)
        self.assertGreater(report.early_warning_before_first_panic_hit_rate or 0.0, 0.0)


def _estimate(step: int, regime: str, panic_probability: float) -> MarketRegimeEstimate:
    return MarketRegimeEstimate(
        step=step,
        regime=regime,
        probabilities={"normal": 1.0 - panic_probability, "panic": panic_probability},
        log_likelihood_increment=-10.0,
        cumulative_log_likelihood=-10.0 * (step + 1),
        risk_score=0.08 * (1.0 - panic_probability) + 0.92 * panic_probability,
        anomaly_score=10.0 + step,
    )


if __name__ == "__main__":
    unittest.main()
