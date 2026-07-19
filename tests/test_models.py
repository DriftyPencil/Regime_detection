from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from regime_detection.agents import ThreatManagementSimulator
from regime_detection.evaluation import evaluate_hmm, evaluate_particle_filter
from regime_detection.huawei import calibrate_huawei_traffic_regimes, load_huawei_2023_public_requests
from regime_detection.models import GaussianHMM, ParticleFilter
from regime_detection.simulation import (
    CloudTrafficSimulator,
    default_cloud_regimes,
    default_transition_matrix,
    labels_from_points,
    observations_from_points,
)


class RegimeDetectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.regimes = default_cloud_regimes()
        self.transitions = default_transition_matrix(len(self.regimes), stay_probability=0.97)
        simulator = CloudTrafficSimulator(
            regimes=self.regimes,
            transition_matrix=self.transitions,
            seed=42,
        )
        self.points = simulator.generate(steps=160)
        self.observations = observations_from_points(self.points)
        self.labels = labels_from_points(self.points)

    def test_hmm_scores_and_normalizes_posteriors(self) -> None:
        hmm = GaussianHMM(self.regimes, self.transitions)
        estimates = hmm.filter(self.observations)

        self.assertEqual(len(estimates), len(self.observations))
        self.assertLess(estimates[-1].cumulative_log_likelihood, 0.0)
        for estimate in estimates:
            self.assertAlmostEqual(sum(estimate.probabilities.values()), 1.0, places=6)
            self.assertGreaterEqual(estimate.threat_score, 0.0)

    def test_particle_filter_tracks_degeneracy(self) -> None:
        particle_filter = ParticleFilter(
            self.regimes,
            self.transitions,
            particle_count=300,
            resample_threshold=0.6,
            seed=99,
        )
        estimates = particle_filter.filter(self.observations)

        self.assertEqual(len(estimates), len(self.observations))
        for estimate in estimates:
            self.assertGreaterEqual(estimate.degeneracy, 0.0)
            self.assertLessEqual(estimate.degeneracy, 1.0)
            self.assertGreater(estimate.effective_sample_size, 0.0)

    def test_evaluation_reports_accuracy_when_labels_are_available(self) -> None:
        hmm_report = evaluate_hmm(GaussianHMM(self.regimes, self.transitions), self.observations, self.labels)
        pf_report = evaluate_particle_filter(
            ParticleFilter(self.regimes, self.transitions, particle_count=350, seed=12),
            self.observations,
            self.labels,
        )

        self.assertIsNotNone(hmm_report.accuracy)
        self.assertIsNotNone(pf_report.accuracy)
        self.assertGreater(hmm_report.accuracy or 0.0, 0.8)
        self.assertGreater(pf_report.accuracy or 0.0, 0.65)
        self.assertIsNotNone(pf_report.mean_particle_degeneracy)

    def test_threat_agents_emit_actions_for_attack_regimes(self) -> None:
        attack_index = next(i for i, regime in enumerate(self.regimes) if regime.name == "credential_attack")
        attack_observation = [self.regimes[attack_index].means[i] for i in range(len(self.regimes[attack_index].means))]
        attack_stream = [attack_observation for _ in range(12)]
        particle_filter = ParticleFilter(
            self.regimes,
            self.transitions,
            initial_probabilities=[0.01, 0.01, 0.01, 0.96, 0.01],
            particle_count=300,
            seed=123,
        )

        decisions = ThreatManagementSimulator().run(particle_filter.filter(attack_stream))
        actions = {decision.action for decision in decisions}

        self.assertIn("enable-step-up-auth-and-rate-limit-login", actions)

    def test_huawei_2023_public_loader_and_calibration(self) -> None:
        with TemporaryDirectory() as tmpdir:
            requests_dir = Path(tmpdir) / "public_dataset" / "requests_minute"
            requests_dir.mkdir(parents=True)
            (requests_dir / "day_00.csv").write_text(
                "\n".join(
                    [
                        "day,time,0,1,2",
                        "0,0,10,,5",
                        "0,60,12,1,6",
                        "0,120,140,20,45",
                        "0,180,155,25,55",
                        "0,240,20,2,10",
                        "0,300,18,2,9",
                    ]
                ),
                encoding="utf-8",
            )

            series = load_huawei_2023_public_requests(tmpdir)
            regimes = calibrate_huawei_traffic_regimes(series.observations, series.features, regime_count=3)
            transitions = [[0.94, 0.03, 0.03], [0.03, 0.94, 0.03], [0.03, 0.03, 0.94]]
            estimates = GaussianHMM(regimes, transitions).filter(series.observations)

            self.assertEqual(series.features[0], "requests_per_minute")
            self.assertEqual(len(series.observations), 6)
            self.assertEqual(len(regimes), 3)
            self.assertEqual(len(estimates), 6)
            self.assertLess(estimates[-1].cumulative_log_likelihood, 0.0)


if __name__ == "__main__":
    unittest.main()
