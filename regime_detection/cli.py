"""Command-line runner for online cloud regime detection."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .agents import ThreatManagementSimulator
from .evaluation import evaluate_hmm, evaluate_particle_filter
from .huawei import calibrate_huawei_traffic_regimes, load_huawei_2023_public_requests
from .io import load_csv_timeseries
from .models import GaussianHMM, ParticleFilter
from .simulation import (
    DEFAULT_FEATURES,
    CloudTrafficSimulator,
    default_cloud_regimes,
    default_transition_matrix,
    labels_from_points,
    observations_from_points,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Online HMM and particle-filter regime detection for cloud service telemetry."
    )
    parser.add_argument("--csv", type=Path, help="Optional real telemetry CSV. Must contain the selected feature columns.")
    parser.add_argument(
        "--huawei-2023-public",
        type=Path,
        help="Path to Huawei 2023 public requests_minute directory or downloaded parent directory.",
    )
    parser.add_argument(
        "--huawei-functions",
        help="Optional comma-separated Huawei function IDs to include. Defaults to all functions in the trace.",
    )
    parser.add_argument(
        "--huawei-max-rows",
        type=int,
        help="Optional maximum number of Huawei minute rows to load for quick local experiments.",
    )
    parser.add_argument("--huawei-regimes", type=int, default=4, help="Number of unsupervised Huawei traffic regimes.")
    parser.add_argument("--features", default=",".join(DEFAULT_FEATURES), help="Comma-separated feature columns to use.")
    parser.add_argument("--steps", type=int, default=240, help="Number of simulated points when --csv is not supplied.")
    parser.add_argument("--particles", type=int, default=600, help="Number of particles for the particle filter.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed for simulation and particle filtering.")
    parser.add_argument("--save-simulation", type=Path, help="Write the simulated telemetry CSV to this path.")
    parser.add_argument("--save-report", type=Path, help="Write the evaluation and agent decisions as JSON.")
    parser.add_argument("--label-column", default="true_regime", help="Optional CSV label column for accuracy scoring.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    features = tuple(feature.strip() for feature in args.features.split(",") if feature.strip())

    if args.csv and args.huawei_2023_public:
        raise SystemExit("Use either --csv or --huawei-2023-public, not both.")

    if args.huawei_2023_public:
        function_ids = _parse_optional_set(args.huawei_functions)
        try:
            series = load_huawei_2023_public_requests(
                args.huawei_2023_public,
                function_ids=function_ids,
                max_rows=args.huawei_max_rows,
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        observations = series.observations
        labels = series.labels
        features = series.features
        try:
            regimes = calibrate_huawei_traffic_regimes(observations, features, regime_count=args.huawei_regimes)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        transitions = default_transition_matrix(len(regimes), stay_probability=0.97)
        data_source = series.source
    elif args.csv:
        regimes = default_cloud_regimes(features)
        transitions = default_transition_matrix(len(regimes))
        try:
            observations, labels = load_csv_timeseries(args.csv, features, args.label_column)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        data_source = str(args.csv)
    else:
        regimes = default_cloud_regimes(features)
        transitions = default_transition_matrix(len(regimes))
        simulator = CloudTrafficSimulator(regimes=regimes, features=features, transition_matrix=transitions, seed=args.seed)
        points = simulator.generate(args.steps)
        observations = observations_from_points(points, features)
        labels = labels_from_points(points)
        data_source = "simulated cloud telemetry"
        if args.save_simulation:
            simulator.save_csv(args.save_simulation, points)

    hmm = GaussianHMM(regimes, transitions)
    particle_filter = ParticleFilter(
        regimes,
        transitions,
        particle_count=args.particles,
        resample_threshold=0.55,
        seed=args.seed + 101,
    )

    hmm_report = evaluate_hmm(hmm, observations, labels)
    pf_report = evaluate_particle_filter(particle_filter, observations, labels)

    # Re-run the particle filter once for agent decisions from the online stream.
    pf_estimates = particle_filter.filter(observations)
    decisions = ThreatManagementSimulator().run(pf_estimates)
    latest_decisions = decisions[-12:]

    output = {
        "data_source": data_source,
        "features": features,
        "regimes": [regime.name for regime in regimes],
        "hmm": hmm_report.as_dict(),
        "particle_filter": pf_report.as_dict(),
        "latest_agent_decisions": [asdict(decision) for decision in latest_decisions],
    }

    print(_format_summary(output))
    if args.save_report:
        args.save_report.parent.mkdir(parents=True, exist_ok=True)
        args.save_report.write_text(json.dumps(output, indent=2), encoding="utf-8")
        print(f"\nSaved report: {args.save_report}")
    return 0


def _format_summary(output: dict[str, object]) -> str:
    hmm = output["hmm"]
    pf = output["particle_filter"]
    decisions = output["latest_agent_decisions"]
    lines = [
        "Online regime detection report",
        f"Data source: {output['data_source']}",
        f"Features: {', '.join(output['features'])}",
        f"Regimes: {', '.join(output['regimes'])}",
        "",
        "Gaussian HMM",
        f"  steps: {hmm['steps']}",
        f"  log_likelihood: {hmm['log_likelihood']:.3f}",
        f"  mean_log_likelihood: {hmm['mean_log_likelihood']:.3f}",
        f"  accuracy: {_format_optional_ratio(hmm['accuracy'])}",
        "",
        "Particle filter",
        f"  steps: {pf['steps']}",
        f"  log_likelihood: {pf['log_likelihood']:.3f}",
        f"  mean_log_likelihood: {pf['mean_log_likelihood']:.3f}",
        f"  accuracy: {_format_optional_ratio(pf['accuracy'])}",
        f"  mean_degeneracy: {pf['mean_particle_degeneracy']:.3f}",
        f"  max_degeneracy: {pf['max_particle_degeneracy']:.3f}",
        f"  resamples: {pf['resample_count']}",
        "",
        "Latest agent decisions",
    ]
    if decisions:
        for decision in decisions:
            lines.append(
                "  "
                f"t={decision['step']} {decision['agent']} {decision['severity']} "
                f"{decision['action']} confidence={decision['confidence']}"
            )
    else:
        lines.append("  none")
    return "\n".join(lines)


def _format_optional_ratio(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{100.0 * value:.1f}%"


def _parse_optional_set(value: str | None) -> set[str] | None:
    if value is None:
        return None
    parsed = {item.strip() for item in value.split(",") if item.strip()}
    return parsed or None


if __name__ == "__main__":
    raise SystemExit(main())
