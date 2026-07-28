from __future__ import annotations

import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from spy_vix_detection.data import generate_demo_market_series, load_market_csv, save_market_csv
from spy_vix_detection.evaluation import evaluate_market_hmm
from spy_vix_detection.features import build_feature_points, labels_from_features, observations_from_features
from spy_vix_detection.framework import StressWindow
from spy_vix_detection.training import train_event_window_normal_panic_hmm, train_normal_panic_hmm


class NormalPanicDetectionTests(unittest.TestCase):
    def test_trains_and_filters_demo_market_series(self) -> None:
        points = generate_demo_market_series(steps=360, seed=23)
        feature_points = build_feature_points(points)
        observations = observations_from_features(feature_points)
        labels = labels_from_features(feature_points)
        training = train_normal_panic_hmm(feature_points, panic_quantile=0.82)
        estimates = training.model.filter(observations)
        report = evaluate_market_hmm(training.model, observations, labels)

        self.assertEqual(training.model.regime_names, ["normal", "panic"])
        self.assertEqual(len(estimates), len(points))
        self.assertTrue(math.isfinite(estimates[-1].cumulative_log_likelihood))
        self.assertGreater(report.regime_counts.get("panic", 0), 0)
        self.assertGreater(report.regime_counts.get("normal", 0), 0)
        self.assertIsNotNone(report.accuracy)
        self.assertGreater(report.accuracy or 0.0, 0.65)

    def test_csv_round_trip_loads_market_points(self) -> None:
        points = generate_demo_market_series(steps=30, seed=5)
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "demo_market.csv"
            save_market_csv(path, points)
            loaded = load_market_csv(path)

        self.assertEqual(len(loaded), len(points))
        self.assertEqual(loaded[0].date, points[0].date)
        self.assertIn(loaded[0].label, {"normal", "panic"})

    def test_event_window_training_uses_known_stress_days(self) -> None:
        points = generate_demo_market_series(steps=80, seed=8)
        feature_points = build_feature_points(points)
        stress_window = StressWindow(
            name="synthetic_stress",
            start_date=feature_points[20].date,
            end_date=feature_points[35].date,
            description="synthetic stress label window",
        )

        training = train_event_window_normal_panic_hmm(
            feature_points,
            event_windows=(stress_window,),
        )

        self.assertEqual(training.method, "event-window supervised calibration")
        self.assertGreater(training.training_labels.count("panic"), 0)
        self.assertGreater(training.training_labels.count("normal"), 0)
        self.assertEqual(training.model.regime_names, ["normal", "panic"])


if __name__ == "__main__":
    unittest.main()
