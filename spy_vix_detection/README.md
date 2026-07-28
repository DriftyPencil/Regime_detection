# SPY/VIX Regime Detection

Workspace for market-regime detection using SPY/SPX returns and VIX/options
signals.

The first version intentionally keeps the regime set simple:

- `normal`
- `panic`

## How It Trains

The market data is usually unlabeled, so this package calibrates the HMM with
unsupervised pseudo-labels:

1. Build daily SPY/VIX features.
2. Compute a composite panic-pressure score.
3. Mark the highest-stress tail as `panic`.
4. Treat the rest as `normal`.
5. Estimate one diagonal Gaussian distribution per regime.
6. Estimate a two-state transition matrix from the pseudo-label sequence.

## Features

- `spy_return_pct`
- `spy_return_3d_pct`
- `spy_return_5d_pct`
- `realized_vol_5d`
- `realized_vol_20d`
- `vol_ratio_5d_20d`
- `vix_level`
- `vix_change`
- `vix_change_5d`
- `vix_zscore_20d`
- `drawdown_20d`
- `drawdown_60d`

## Demo

Run a reproducible simulated SPY/VIX stream:

```bash
PYTHONPATH=src python3 -m spy_vix_detection \
  --steps 756 \
  --save-demo-data data/demo_spy_vix.csv \
  --save-report reports/demo_report.json
```

Evaluate a real CSV:

```bash
PYTHONPATH=src python3 -m spy_vix_detection \
  --csv path/to/spy_vix.csv \
  --date-column date \
  --price-column spy_close \
  --vix-column vix_close \
  --save-report reports/real_spy_vix_report.json
```

Expected CSV columns by default:

```text
date,spy_close,vix_close
```

An optional `regime` column can contain labels `normal` or `panic` for accuracy
scoring.

## Download Real Data

The CLI can download and merge real daily market data:

- S&P 500 daily closes from FRED's `SP500` series as the SPY/SPX price proxy
- VIX daily closes from FRED's `VIXCLS` series

```bash
PYTHONPATH=src python3 -m spy_vix_detection \
  --download-real-data \
  --start-date 2010-01-01 \
  --real-data-output data/real_spy_vix.csv \
  --panic-quantile 0.85 \
  --save-report reports/real_spy_vix_report.json
```

This writes a detector-ready CSV:

```text
date,spy_close,vix_close
```

## Evaluation Framework

The report includes an evaluation framework designed for real market data where
there are no official `normal`/`panic` labels.

It evaluates:

- HMM log-likelihood and mean log-likelihood
- early-warning lead time before known stress windows
- early-warning lead time before the model's first hard-panic day inside each
  stress window
- panic coverage inside known stress windows
- false-positive panic rate outside known stress windows
- average panic probability inside vs. outside event windows
- market behavior by predicted regime
- contiguous panic episodes
- top anomaly days by likelihood surprise

Default known stress windows:

- `volmageddon`: 2018-02-02 to 2018-02-09
- `q4_2018_selloff`: 2018-10-03 to 2018-12-24
- `covid_crash`: 2020-02-19 to 2020-03-23
- `inflation_bear_2022`: 2022-01-03 to 2022-10-12
- `regional_bank_stress`: 2023-03-08 to 2023-03-24

Tune the evaluation cutoff with:

```bash
PYTHONPATH=src python3 -m spy_vix_detection \
  --csv data/real_spy_vix.csv \
  --training-mode event-supervised \
  --auto-tune-thresholds \
  --panic-probability-threshold 0.5 \
  --warning-probability-threshold 0.25 \
  --stress-warning-quantile 0.80 \
  --early-warning-lookback-days 10 \
  --early-warning-horizon-days 5 \
  --save-report reports/real_spy_vix_evaluation.json
```

The warning layer is deliberately earlier than the hard panic state:

- `panic_probability_threshold` controls when a day is counted as full panic.
- `warning_probability_threshold` controls when the model raises pre-event
  stress warnings from the HMM panic posterior or transition forecast.
- `stress_warning_quantile` controls when the raw SPY/VIX stress-pressure score
  is high enough to count as a warning, even before the HMM flips to panic.
- `early_warning_horizon_days` uses the learned HMM transition matrix to ask:
  "if today's posterior persists through the model dynamics, what is the panic
  probability several trading days ahead?"

For real CSV/downloaded data, `--training-mode auto` uses event-window supervised
calibration against the built-in historical stress windows. This usually aligns
the panic state better with known market-stress periods than pure unsupervised
tail calibration. Use `--training-mode unsupervised --no-auto-tune-thresholds`
to reproduce the baseline unsupervised behavior.
