# Computed results — synthetic BOF endpoint soft sensor

> All numbers below were computed locally by `python scripts/run_case.py`
> on SYNTHETIC data. No plant dataset and no paper-derived number is
> reproduced here. See `README.md` for external-literature context.

- Generator: `SYNTHETIC, physics-grounded oxygen/mass balance (no plant data)`
- Heats: 600 · seed: 20261124 · split (chronological): 360/120/120 (train/calibration/test)

| Target | Unit | Train-mean MAE | Physics-only MAE | Hybrid MAE | Improvement vs mean | Hybrid RMSE | Hybrid R² | MAE 95% bootstrap CI (unit) | 90% conformal half-width (unit) | Test coverage |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `end_c_wt_pct` | wt% | 0.06117 | 0.062815 | 0.009176 | 85.00% | 0.012532 | 0.9689 | [0.007778, 0.01077] | 0.019217 | 91.7% |
| `end_temp_c` | degC | 5.27535 | 7.38516 | 2.16028 | 59.05% | 2.72145 | 0.2243 | [1.88772, 2.4727] | 4.83746 | 93.3% |

Train-mean baseline = mean of the target over the training partition only.
Physics-only = fixed-utilisation oxygen/thermal balance, no learned correction.
Hybrid = physics prior + ridge regression
on (`actual - prior`) using train-only standardisation.
Conformal half-width = split-conformal quantile of |calibration residual|
at nominal 90%; test coverage is empirical and may differ under drift.
MAE/RMSE are in the target unit; R² is dimensionless.
