# Cloud Regime Detection

Online Hidden Markov Models and particle filtering for cloud-service traffic
regime detection, with agentic threat-management simulation.

The package is dependency-free and runs with the standard Python library. It
models service telemetry as latent regimes such as:

- `normal`
- `traffic_burst`
- `service_degradation`
- `credential_attack`
- `data_exfiltration`

Each regime uses diagonal Gaussian emissions over cloud telemetry features:

- `requests_per_second`
- `error_rate`
- `p95_latency_ms`
- `egress_mb`
- `auth_fail_rate`
- `unique_source_ips`
- `cpu_pct`
- `payload_entropy`

## Quick Start

Run the built-in cloud telemetry simulation:

```bash
python3 -m regime_detection --steps 240 --particles 600
```

Save a repeatable simulated stream and full JSON report:

```bash
python3 -m regime_detection \
  --steps 240 \
  --save-simulation data/cloud_telemetry_demo.csv \
  --save-report reports/demo_report.json
```

Evaluate a real service time-series CSV:

```bash
python3 -m regime_detection \
  --csv path/to/cloud_telemetry.csv \
  --features requests_per_second,error_rate,p95_latency_ms,egress_mb,auth_fail_rate,unique_source_ips,cpu_pct,payload_entropy \
  --label-column true_regime
```

The label column is optional. When it is present, the report includes accuracy
and a confusion matrix. Without labels, it still reports sequence
log-likelihood, online posterior regimes, particle degeneracy, and agent
decisions.

## Huawei Cloud Production Trace

For real cloud traffic regimes, use the Huawei Cloud public FaaS trace release:

- Repository: <https://github.com/sir-lab/data-release>
- 2023 public trace docs:
  <https://github.com/sir-lab/data-release/blob/main/README_data_release_2023.md>

Download the **Huawei Public 2023 requests per minute** archive from the release
docs and point the CLI at the extracted `requests_minute` directory, or at a
parent directory such as `public_dataset`:

```bash
python3 -m regime_detection \
  --huawei-2023-public /path/to/public_dataset \
  --huawei-max-rows 5000 \
  --particles 600 \
  --save-report reports/huawei_traffic_report.json
```

The Huawei public trace is unlabeled production telemetry, so the CLI calibrates
unsupervised traffic regimes from the trace itself:

- `quiet`
- `normal`
- `busy`
- `traffic_burst`

It then evaluates online HMM log-likelihood and particle-filter degeneracy on
the resulting real minute-by-minute cloud traffic stream. Use
`--huawei-functions 3,4,120` to restrict the analysis to specific anonymized
function IDs.

## What Is Implemented

- `GaussianHMM`: online forward filtering with sequence log-likelihood.
- `ParticleFilter`: sequential Monte Carlo filtering with effective sample size,
  degeneracy, resampling, and approximate log-likelihood.
- Evaluation helpers for HMM log-likelihood, particle degeneracy, accuracy, and
  confusion matrices.
- A realistic cloud telemetry simulator for repeatable local evaluation.
- Agentic threat-management simulation:
  - triage incidents from posteriors and anomaly scores,
  - recommend response actions for credential attacks, exfiltration, degradation,
    and burst traffic,
  - request additional evidence when particles are highly degenerate.

## Tests

```bash
python3 -m unittest discover
```

## Notes For Real Deployments

The default emission parameters are reasonable starting points for cloud-service
traffic. For production, calibrate `RegimeSpec` means and variances from your own
telemetry, using clean baseline windows plus known incident windows. The online
API is deliberately simple: call `step(observation)` for each new metric window
and route the returned posterior into your incident automation.
