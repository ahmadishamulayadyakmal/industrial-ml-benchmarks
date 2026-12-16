# Model card — synthetic BOF endpoint hybrid soft sensor

**Version:** 0.1.0 · **Date:** 2026-12-01 · **Repository:** C05 steelmaking-soft-sensors

## Intended use

Predicts BOF endpoint carbon (wt%) and endpoint temperature (°C) at tap from early-blow measurements, as a **demonstration of a time-aware soft-sensor workflow**. Not for furnace control, not for safety decisions, and not for any real-plant performance claim.

Applicable range is only that of the synthetic generator: hot metal 150 ± 2 t, scrap 30 ± 1.5 t, hot-metal C 4.20 ± 0.03 wt%, Si 0.50 ± 0.03 wt%, O₂ 8200 ± 30 Nm³, endpoint C roughly 0.015–0.36 wt%, endpoint temperature about 1480–1530 °C.

## Data

- Source and licence: **SYNTHETIC**, generated in `src/bof_soft_sensor.py`. No external dataset, no plant data, no proprietary data. Repository code is MIT (see `LICENSE`).
- Generator seed: `20261124`; 600 heats in one campaign with monotonic `heat_number`.
- Split: chronological 360 train / 120 calibration / 120 test (60/20/20). Calibration is used only for split-conformal width.
- Leakage checks: `test_chronological_split_is_contiguous_disjoint_and_exhaustive`, `test_fit_uses_only_training_labels`.

## Features and target

- Features (units in parentheses): O₂ per charge (Nm₃/t), Si oxidation demand (Nm₃), scrap fraction (dimensionless), hot-metal temperature deviation (°C), campaign fraction (dimensionless, known at tap time). Temperature model additionally uses hot-metal temperature (°C), Si (wt%), scrap (t), lime (t) and O₂ (Nm₃).
- Targets: endpoint carbon (wt%, mass percent) and endpoint temperature (°C).
- Domain justification: oxygen balance is the primary carbon-removal mechanism; Si oxidation and scrap/lime are heat and oxygen sinks. Selection is by physics, not by search on the test set.

## Reproducibility

- Seed `20261124`; NumPy residual bootstrap with 2,000 resamples; ridge penalty λ = 1.0.
- Commands: `python scripts/run_case.py` and `python -m pytest -q`.
- Artefacts: `docs/results.json`, `docs/results.md`, `docs/vv_report_bof.md`.

## Metrics

| Metric | Value | Baseline | Interval / uncertainty |
|---|---|---|---|
| Endpoint C MAE (wt%) | 0.009176 | 0.06117 (train mean); 0.062815 (physics only) | 95% bootstrap CI [0.007778, 0.01077] wt% |
| Endpoint C RMSE (wt%) | 0.012532 | — | — |
| Endpoint C R² | 0.9689 | — | test slice only |
| Endpoint C 90% conformal half-width (wt%) | 0.019217 | — | empirical test coverage 91.7% |
| Endpoint T MAE (°C) | 2.16028 | 5.27535 (train mean); 7.38516 (physics only) | 95% bootstrap CI [1.88772, 2.4727] °C |
| Endpoint T RMSE (°C) | 2.72145 | — | — |
| Endpoint T R² | 0.2243 | — | weak; test slice only |
| Endpoint T 90% conformal half-width (°C) | 4.83746 | — | empirical test coverage 93.3% |

## Limitations

- Out-of-distribution behaviour: untested. The generator's drift is mild and nearly linear; stronger or nonlinear drift will change error and interval coverage.
- Known failure modes: with a noisier earlier generator, conformal coverage dropped to 78.3% against a 90% target — the intervals are not robust to unmodelled drift. Temperature R² of 0.2243 shows most temperature variance is noise.
- The oxygen sensitivity check (`oxygen_association_sign = -1`) is an association, not a causal claim.
- What the model must **not** be used for: real BOF control, plant performance claims, safety-critical decisions.
