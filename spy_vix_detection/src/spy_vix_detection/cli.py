"""Command-line runner for SPY/VIX normal-vs-panic HMM detection."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .data import generate_demo_market_series, load_market_csv, save_market_csv
from .evaluation import evaluate_market_hmm
from .features import DEFAULT_FEATURES, build_feature_points, labels_from_features, observations_from_features
from .framework import DEFAULT_STRESS_WINDOWS, evaluate_regime_framework
from .sources import download_real_spy_vix_csv
from .training import train_event_window_normal_panic_hmm, train_normal_panic_hmm
from .tuning import tune_panic_and_warning_thresholds


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Two-regime SPY/VIX HMM detector: normal vs panic.")
    parser.add_argument("--csv", type=Path, help="Optional CSV with daily SPY/VIX closes.")
    parser.add_argument(
        "--download-real-data",
        action="store_true",
        help="Download real daily SPY/SPX and VIX closes before running.",
    )
    parser.add_argument(
        "--real-data-output",
        type=Path,
        default=Path("data/real_spy_vix.csv"),
        help="Where --download-real-data writes the merged CSV.",
    )
    parser.add_argument("--start-date", default="2010-01-01", help="Start date for --download-real-data.")
    parser.add_argument("--end-date", help="End date for --download-real-data. Defaults to today.")
    parser.add_argument(
        "--data-provider",
        choices=("auto", "yahoo", "fred"),
        default="auto",
        help="Market data provider for --download-real-data. auto tries Yahoo first, then FRED.",
    )
    parser.add_argument(
        "--include-cboe-options-data",
        action="store_true",
        help="Add Cboe VIX term-structure closes and put/call ratios to downloaded market data.",
    )
    parser.add_argument(
        "--backfill-cboe-daily-put-call",
        action="store_true",
        help="Slow path: backfill post-2019 Cboe put/call ratios from dated daily market-stat pages.",
    )
    parser.add_argument(
        "--include-fred-macro-data",
        action="store_true",
        help="Add FRED Treasury-spread, financial-conditions, oil, dollar, and credit-spread data.",
    )
    parser.add_argument("--date-column", default="date", help="Date column in --csv.")
    parser.add_argument("--price-column", default="spy_close", help="SPY/SPX close column in --csv.")
    parser.add_argument("--vix-column", default="vix_close", help="VIX close column in --csv.")
    parser.add_argument("--label-column", default="regime", help="Optional label column for accuracy scoring.")
    parser.add_argument(
        "--panic-quantile",
        type=float,
        default=0.85,
        help="Training tail cutoff. 0.85 means highest 15%% stress observations are panic.",
    )
    parser.add_argument(
        "--training-mode",
        choices=("auto", "unsupervised", "event-supervised"),
        default="auto",
        help="How to calibrate normal/panic emissions. auto uses event-supervised mode for CSV/downloaded data.",
    )
    parser.add_argument(
        "--auto-tune-thresholds",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Tune panic and warning thresholds against known stress windows.",
    )
    parser.add_argument(
        "--max-panic-false-positive-rate",
        type=float,
        default=0.13,
        help="False-positive cap used by --auto-tune-thresholds for hard panic alerts.",
    )
    parser.add_argument(
        "--max-warning-rate",
        type=float,
        default=0.30,
        help="Outside-event warning-rate cap used by --auto-tune-thresholds.",
    )
    parser.add_argument("--steps", type=int, default=756, help="Demo observations when --csv is not supplied.")
    parser.add_argument("--seed", type=int, default=17, help="Demo-data random seed.")
    parser.add_argument("--save-demo-data", type=Path, help="Write generated demo SPY/VIX data to CSV.")
    parser.add_argument("--save-report", type=Path, help="Write JSON report.")
    parser.add_argument("--print-last", type=int, default=12, help="Number of latest online estimates to print.")
    parser.add_argument(
        "--panic-probability-threshold",
        type=float,
        default=0.5,
        help="Probability cutoff used by the evaluation framework for panic flags.",
    )
    parser.add_argument(
        "--warning-probability-threshold",
        type=float,
        default=0.25,
        help="Lower probability cutoff used for early-warning signals before known stress windows.",
    )
    parser.add_argument(
        "--stress-warning-quantile",
        type=float,
        default=0.8,
        help="Stress-percentile cutoff used for early-warning signals before known stress windows.",
    )
    parser.add_argument(
        "--early-warning-lookback-days",
        type=int,
        default=10,
        help="Number of trading days before each stress event to search for warnings.",
    )
    parser.add_argument(
        "--early-warning-horizon-days",
        type=int,
        default=5,
        help="HMM transition forecast horizon used in the early-warning score.",
    )
    parser.add_argument("--top-anomalies", type=int, default=10, help="Number of top anomaly days in evaluation output.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.csv and args.download_real_data:
        raise SystemExit("Use either --csv or --download-real-data, not both.")

    download_result = None
    if args.download_real_data:
        try:
            download_result = download_real_spy_vix_csv(
                args.real_data_output,
                start_date=args.start_date,
                end_date=args.end_date,
                provider=args.data_provider,
                include_cboe_options_data=args.include_cboe_options_data,
                backfill_daily_put_call=args.backfill_cboe_daily_put_call,
                include_fred_macro_data=args.include_fred_macro_data,
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        csv_path = download_result.output_path
        data_source = f"real SPY/VIX data: {csv_path}"
    elif args.csv:
        csv_path = args.csv
        data_source = str(args.csv)
    else:
        csv_path = None
        data_source = "simulated SPY/VIX market stream"

    if csv_path:
        try:
            market_points = load_market_csv(
                csv_path,
                date_column=args.date_column,
                price_column=args.price_column,
                vix_column=args.vix_column,
                label_column=args.label_column,
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    else:
        market_points = generate_demo_market_series(steps=args.steps, seed=args.seed)
        if args.save_demo_data:
            save_market_csv(args.save_demo_data, market_points)

    try:
        feature_points = build_feature_points(market_points)
        observations = observations_from_features(feature_points)
        labels = labels_from_features(feature_points)
        training_mode = _resolve_training_mode(args.training_mode, csv_path is not None)
        if training_mode == "event-supervised":
            training_result = train_event_window_normal_panic_hmm(
                feature_points,
                event_windows=DEFAULT_STRESS_WINDOWS,
                features=DEFAULT_FEATURES,
            )
        else:
            training_result = train_normal_panic_hmm(
                feature_points,
                features=DEFAULT_FEATURES,
                panic_quantile=args.panic_quantile,
            )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    estimates = training_result.model.filter(observations)
    report = evaluate_market_hmm(training_result.model, observations, labels)
    threshold_tuning = None
    panic_probability_threshold = args.panic_probability_threshold
    warning_probability_threshold = args.warning_probability_threshold
    stress_warning_quantile = args.stress_warning_quantile
    if args.auto_tune_thresholds:
        threshold_tuning = tune_panic_and_warning_thresholds(
            feature_points,
            estimates,
            transition_matrix=training_result.transition_matrix,
            regime_names=training_result.model.regime_names,
            max_panic_false_positive_rate=args.max_panic_false_positive_rate,
            max_warning_rate=args.max_warning_rate,
            early_warning_horizon_days=args.early_warning_horizon_days,
            early_warning_lookback_days=args.early_warning_lookback_days,
            event_windows=DEFAULT_STRESS_WINDOWS,
        )
        panic_probability_threshold = threshold_tuning.panic_probability_threshold
        warning_probability_threshold = threshold_tuning.warning_probability_threshold
        stress_warning_quantile = threshold_tuning.stress_warning_quantile

    framework_report = evaluate_regime_framework(
        feature_points,
        estimates,
        panic_probability_threshold=panic_probability_threshold,
        warning_probability_threshold=warning_probability_threshold,
        stress_warning_quantile=stress_warning_quantile,
        early_warning_lookback_days=args.early_warning_lookback_days,
        early_warning_horizon_days=args.early_warning_horizon_days,
        transition_matrix=training_result.transition_matrix,
        regime_names=training_result.model.regime_names,
        top_n_anomalies=args.top_anomalies,
    )
    latest = estimates[-max(0, args.print_last) :] if args.print_last else []

    output = {
        "data_source": data_source,
        "download": _download_result_as_dict(download_result) if download_result is not None else None,
        "features": DEFAULT_FEATURES,
        "regimes": training_result.model.regime_names,
        "training": {
            "method": training_result.method,
            "panic_quantile": args.panic_quantile,
            "panic_threshold": training_result.panic_threshold,
            "panic_share": training_result.panic_share,
            "transition_matrix": training_result.transition_matrix,
            "initial_probabilities": training_result.initial_probabilities,
        },
        "threshold_tuning": threshold_tuning.as_dict() if threshold_tuning is not None else None,
        "hmm": report.as_dict(),
        "evaluation_framework": framework_report.as_dict(),
        "latest_estimates": [
            {
                "date": feature_points[estimate.step].date,
                "regime": estimate.regime,
                "normal_probability": estimate.probabilities.get("normal", 0.0),
                "panic_probability": estimate.probabilities.get("panic", 0.0),
                "log_likelihood_increment": estimate.log_likelihood_increment,
                "risk_score": estimate.risk_score,
                "anomaly_score": estimate.anomaly_score,
                "raw_label": feature_points[estimate.step].label,
            }
            for estimate in latest
        ],
        "regime_specs": [asdict(regime) for regime in training_result.model.regimes],
    }

    print(_format_summary(output))
    if args.save_report:
        args.save_report.parent.mkdir(parents=True, exist_ok=True)
        args.save_report.write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")
        print(f"\nSaved report: {args.save_report}")
    return 0


def _format_summary(output: dict[str, object]) -> str:
    report = output["hmm"]
    framework = output["evaluation_framework"]
    threshold_tuning = output["threshold_tuning"]
    training = output["training"]
    latest = output["latest_estimates"]
    lines = [
        "SPY/VIX normal-panic regime report",
        f"Data source: {output['data_source']}",
        f"Features: {', '.join(output['features'])}",
        f"Regimes: {', '.join(output['regimes'])}",
    ]
    download = output.get("download")
    if download:
        lines.extend(
            [
                f"Downloaded rows: {download['rows']}",
                f"Date range: {download['first_date']} to {download['last_date']}",
                f"Price source: {download['price_source']}",
                f"VIX source: {download['vix_source']}",
            ]
        )
        extra_sources = download.get("extra_sources") or ()
        lines.extend(f"Extra source: {source}" for source in extra_sources)
    lines.extend(
        [
            "",
            "Training",
            f"  method: {training['method']}",
            f"  panic_quantile: {training['panic_quantile']:.2f}",
            f"  panic_share: {100.0 * training['panic_share']:.1f}%",
            f"  transition_matrix: {_format_matrix(training['transition_matrix'])}",
        ]
    )
    if threshold_tuning:
        lines.extend(
            [
                "",
                "Threshold Tuning",
                f"  objective: {threshold_tuning['objective']}",
                f"  panic_threshold: {_format_threshold(threshold_tuning['panic_probability_threshold'])}",
                f"  warning_threshold: {_format_threshold(threshold_tuning['warning_probability_threshold'])}",
                f"  stress_warning_quantile: {_format_threshold(threshold_tuning['stress_warning_quantile'])}",
                f"  tuned_recall: {_format_optional_ratio(threshold_tuning['known_event_panic_recall'])}",
                "  tuned_false_positive_rate: "
                f"{_format_optional_ratio(threshold_tuning['outside_event_false_positive_rate'])}",
                "  tuned_warning_before_first_panic: "
                f"{_format_optional_ratio(threshold_tuning['early_warning_before_first_panic_hit_rate'])}",
                "  tuned_outside_warning_rate: "
                f"{_format_optional_ratio(threshold_tuning['outside_event_warning_rate'])}",
            ]
        )
    lines.extend(
        [
            "",
            "Gaussian HMM",
            f"  steps: {report['steps']}",
            f"  log_likelihood: {report['log_likelihood']:.3f}",
            f"  mean_log_likelihood: {report['mean_log_likelihood']:.3f}",
            f"  accuracy: {_format_optional_ratio(report['accuracy'])}",
            f"  regime_counts: {_format_counts(report['regime_counts'])}",
            "",
            "Evaluation Framework",
            f"  panic_threshold: {_format_threshold(framework['panic_probability_threshold'])}",
            f"  warning_threshold: {_format_threshold(framework['warning_probability_threshold'])}",
            f"  stress_warning_quantile: {_format_threshold(framework['stress_warning_quantile'])}",
            f"  early_warning_horizon_days: {framework['early_warning_horizon_days']}",
            f"  known_event_days: {framework['known_event_days']}",
            f"  known_event_panic_recall: {_format_optional_ratio(framework['known_event_panic_recall'])}",
            "  outside_event_false_positive_rate: "
            f"{_format_optional_ratio(framework['outside_event_false_positive_rate'])}",
            f"  all_day_panic_rate: {_format_optional_ratio(framework['all_day_panic_rate'])}",
            f"  all_day_warning_rate: {_format_optional_ratio(framework['all_day_warning_rate'])}",
            f"  outside_event_warning_rate: {_format_optional_ratio(framework['outside_event_warning_rate'])}",
            f"  early_warning_hit_rate: {_format_optional_ratio(framework['early_warning_hit_rate'])}",
            f"  mean_trading_days_lead: {_format_optional_float(framework['mean_trading_days_lead'])}",
            "  warning_before_first_panic_hit_rate: "
            f"{_format_optional_ratio(framework['early_warning_before_first_panic_hit_rate'])}",
            "  mean_lead_to_first_panic: "
            f"{_format_optional_float(framework['mean_trading_days_lead_to_first_panic'])}",
            "  mean_panic_prob_event_vs_outside: "
            f"{_format_optional_float(framework['mean_panic_probability_event_days'])} / "
            f"{_format_optional_float(framework['mean_panic_probability_outside_events'])}",
            "  event_windows: "
            f"{_format_event_windows(framework['event_windows'])}",
            "  early_warnings: "
            f"{_format_early_warning_windows(framework['early_warning_windows'])}",
            "  warnings_before_first_panic: "
            f"{_format_first_panic_warning_windows(framework['early_warning_windows'])}",
            "",
            "Latest online estimates",
        ]
    )
    if latest:
        for row in latest:
            lines.append(
                "  "
                f"{row['date']} {row['regime']:<6} "
                f"panic_prob={row['panic_probability']:.3f} "
                f"ll_inc={row['log_likelihood_increment']:.2f} "
                f"risk={row['risk_score']:.2f}"
            )
    else:
        lines.append("  none")
    return "\n".join(lines)


def _format_optional_ratio(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{100.0 * value:.1f}%"


def _format_optional_float(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}"


def _format_threshold(value: float) -> str:
    if value < 0.05 or value > 0.95:
        return f"{value:.6f}".rstrip("0").rstrip(".")
    return f"{value:.2f}"


def _download_result_as_dict(download_result: object | None) -> dict[str, object] | None:
    if download_result is None:
        return None
    result = asdict(download_result)
    result["output_path"] = str(result["output_path"])
    return result


def _resolve_training_mode(training_mode: str, has_csv_data: bool) -> str:
    if training_mode != "auto":
        return training_mode
    return "event-supervised" if has_csv_data else "unsupervised"


def _format_counts(counts: dict[str, int]) -> str:
    return ", ".join(f"{name}={count}" for name, count in sorted(counts.items()))


def _format_event_windows(windows: list[dict[str, object]]) -> str:
    visible = [
        f"{window['name']}={100.0 * float(window['panic_coverage']):.0f}%"
        for window in windows
        if int(window["trading_days"]) > 0
    ]
    return ", ".join(visible) if visible else "n/a"


def _format_early_warning_windows(windows: list[dict[str, object]]) -> str:
    visible = []
    for window in windows:
        if int(window["pre_event_trading_days"]) <= 0:
            continue
        if window["warning_detected"]:
            visible.append(f"{window['name']}={window['trading_days_lead']}d")
        else:
            visible.append(f"{window['name']}=miss")
    return ", ".join(visible) if visible else "n/a"


def _format_first_panic_warning_windows(windows: list[dict[str, object]]) -> str:
    visible = []
    for window in windows:
        if window["first_panic_date_in_event"] is None:
            continue
        if window["warning_detected_before_first_panic"]:
            visible.append(f"{window['name']}={window['trading_days_lead_to_first_panic']}d")
        else:
            visible.append(f"{window['name']}=miss")
    return ", ".join(visible) if visible else "n/a"


def _format_matrix(matrix: list[list[float]]) -> str:
    return "[" + "; ".join(", ".join(f"{value:.3f}" for value in row) for row in matrix) + "]"


if __name__ == "__main__":
    raise SystemExit(main())
