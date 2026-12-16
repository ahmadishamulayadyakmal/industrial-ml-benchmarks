# BOF endpoint soft sensor (SYNTHETIC data)

> **SYNTHETIC DATA. Not plant data.** Every number in this folder comes from a simulated 600-heat campaign. It says nothing about real-plant accuracy. No steel-fatigue model is implemented here; the NIMS fatigue data is cited as literature only and is not reproduced.

## Industrial problem

Real control problems: BOF endpoint carbon/phosphorus/temperature (Tata Steel, 28,000 heats); blast-furnace hot-metal silicon with delayed sampling (Gary Works); EAF slag-foaming height unmeasurable online. Plus fatigue strength of NIMS steels, where destructive testing is slow.

**Why it happens.** Delayed or missing online measurements, strong process nonlinearity, and confidential plant data.

This repository implements **one scoped slice**: a BOF endpoint soft sensor that predicts endpoint carbon (wt%) and endpoint temperature (°C) from early-blow measurements. It is a *synthetic, physics-grounded demonstration of the method*, not a plant-validated model. The BF-silicon, EAF-foaming and NIMS-fatigue problems remain external-literature context only.

## Data (no plant data)

**The implemented case uses no downloaded or plant dataset.** `src/bof_soft_sensor.py` generates a deterministic synthetic campaign (600 heats, seed `20261124`) from a simplified oxygen/mass balance with realistic stoichiometry (Si → SiO₂: 8.0 Nm₃ O₂ per tonne per wt%; C → CO: 9.33 Nm₃ O₂ per tonne per wt%). Inputs are hot-metal mass/temperature/C/Si, scrap mass, lime mass and total blown oxygen. The generator includes a mild, source-driven campaign drift in lance utilisation so a time-aware split is meaningful.

The wider C05 context — NIMS MatNavi / Agrawal supplementary data (D05), MatBench steels, and journal-documented plant results — is **cited, not reproduced**: it is external literature only and no dataset from it is stored or used here. No plant or proprietary data is held here; plant numbers quoted from papers are not independently reproduced.

> Only open data and published literature are used for context. No plant or proprietary data are included. All numbers in "Results" below were computed locally on synthetic data.

## Tool chain

**Implemented here:** Python 3.11, NumPy, pytest, ordinary least squares / ridge regression solved from the normal equations, a fixed-utilisation oxygen/thermal balance as physics prior, chronological train/calibration/test split, residual bootstrap confidence intervals, and split-conformal prediction intervals. No ML framework, no GPU and no network are needed.

**Referenced in the broader C05 plan but not implemented in this PR:** `metalkit` schemas, `pycalphad` equilibrium features, XGBoost, LSTM, SHAP, calibration plots and four full model cards. They are listed in `docs/model_card.md` templates only; no result in this repo depends on them.

## Method

1. **Physics prior.** Endpoint carbon is estimated from a fixed-utilisation oxygen balance; endpoint temperature from a linear thermal balance. Both ignore campaign drift — this is the hand calculation an operator could make.
2. **Learned residual.** A ridge model fitted on *standardised features* predicts `actual − prior`. Features: O₂ per charge (Nm₃/t), Si oxidation demand (Nm₃), scrap fraction, hot-metal temperature deviation (°C) and campaign fraction (known at tap time). Standardisation statistics are estimated on the training partition only.
3. **Leakage-safe split.** Heats are split by campaign time: first 60% train, next 20% conformal calibration, last 20% test. No random split and no shuffling. A test verifies that fitting does not read calibration or test labels.
4. **Baseline.** Mean of the target over the training partition only. It is deliberately simple and uses no future information.
5. **Uncertainty.** A percentile bootstrap over test absolute errors (2,000 resamples, seed `20261124`) gives a 95% CI for test MAE. Split-conformal calibration at nominal 90% gives an interval half-width; empirical test coverage is reported separately.

## Reproduce

From the repository root (no network required once dependencies are installed):

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt   # Windows
# source .venv/bin/activate && python -m pip install -r requirements.txt   # macOS/Linux
python scripts/run_case.py          # regenerates docs/results.json and docs/results.md
python scripts/run_case.py --check  # verifies checked-in results match a fresh run
python -m pytest -q                 # 14 tests
```

On Windows with an existing Python that already has NumPy and pytest, the venv can be created with `python -m venv --system-site-packages .venv`. CI uses Python 3.11 on `ubuntu-latest` and installs from `requirements.txt`.

## Results

Computed locally by `python scripts/run_case.py` on the synthetic campaign. Full machine-readable output: `docs/results.json`; rendered table: `docs/results.md`.

| Target | Unit | Train-mean MAE | Physics-only MAE | Hybrid MAE | Improvement vs mean | Hybrid RMSE | Hybrid R² | MAE 95% bootstrap CI | 90% conformal half-width | Empirical test coverage |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Endpoint carbon | wt% | 0.06117 | 0.062815 | 0.009176 | 85.00% | 0.012532 | 0.9689 | [0.007778, 0.01077] wt% | 0.019217 wt% | 91.7% |
| Endpoint temperature | °C | 5.27535 | 7.38516 | 2.16028 | 59.05% | 2.72145 | 0.2243 | [1.88772, 2.4727] °C | 4.83746 °C | 93.3% |

Split: 360 train / 120 calibration / 120 test heats. MAE and RMSE are in the target unit; R² is dimensionless. The fixed-utilisation physics prior on its own is actually *worse* than the train-mean baseline, so the gain comes from the learned residual, not from the hand calculation. The carbon result has a genuinely large MAE reduction; the temperature result is much weaker in relative variance explained (R² = 0.2243) and must not be treated as deployment-grade.

A finite-difference check confirms that increasing blown oxygen lowers the predicted endpoint carbon (association only, **not** a causal claim): `oxygen_association_sign = -1`.

## Validation & claims

- All reported metrics above are computed locally from `src/bof_soft_sensor.py` with a fixed seed; they are **synthetic-demonstration** numbers, not plant validation.
- The headlines on carbon are a time-aware result: train/calibration/test are contiguous in campaign time, so no future label enters fitting.
- Split-conformal intervals target 90% marginal coverage under exchangeability. Empirical coverage on the synthetic test slice is 91.7% (carbon) and 93.3% (temperature) — close to nominal for this generator. This is **not** a guarantee under stronger or unmodelled drift.
- The numbers 3.7%, 9.77%, 91%, 0.905 and R² > 0.97 appear **only** as cited external literature below. They are not reproduced here, and no synthetic metric in this repo should be read as a reproduction of them.
- Code verification: `test_ridge_recovers_a_known_linear_law` checks that the ridge implementation recovers known coefficients; `test_conformal_half_width_grows_with_requested_coverage` checks the conformal quantile formula.

## Limitations

- **Synthetic data.** The generator encodes a simplified balance, not a real BOF. Its error scale and drift are chosen by us, so the MAE numbers say nothing about real-plant accuracy.
- **Temperature model is weak.** R² = 0.2243; most residual variance is measurement noise. Because the temperature prior shares its coefficients with the generator, the learned residual reduces almost entirely to campaign drift plus noise — this target tests drift correction, not general nonlinear modelling. Use it as a comparator only.
- **Coverage can fail under stronger drift.** The generator's drift is mild and nearly linear. A faster or nonlinear campaign drift would break exchangeability and could make the conformal intervals under-cover. Under-coverage was in fact observed during tuning of an earlier, noisier generator (78.3% observed vs 90% nominal) — a concrete failure case that motivates the time-aware design. Do not deploy these intervals without recalibration on representative data.
- **Association, not causation.** Feature signs and finite-difference sensitivities are descriptive, not metallurgical causal effects.
- **No safety claim.** Nothing here is suitable for controlling a furnace or making safety-critical decisions.

## Journal references

- **R09** ([DOI](https://doi.org/10.1007/s11431-020-1599-5)) — 360 NIMS steels, RF comparator, key feature families.
- **R10** ([DOI](https://doi.org/10.1007/s12541-019-00048-6)) — XGBoost fatigue comparator and external R2.
- **R12** ([DOI](https://doi.org/10.1016/j.mtcomm.2025.112674)) — thermodynamic features + interpretability.
- **R13** ([DOI](https://doi.org/10.5334/jors.140)) — `pycalphad` equilibrium features.
- **R14** — CALPHAD Gibbs/sublattice model foundations (compound: 2 papers).
- **R15** — CALPHAD book reference.
- **Y2R01** ([DOI](https://doi.org/10.3390/met12050801)) — BOF endpoint problem + external, non-reproduced plant numbers.
- **Y2R02** ([DOI](https://doi.org/10.3390/ma18030632)) — blast-furnace silicon problem + external 91% figure.
- **Y2R03** ([DOI](https://doi.org/10.1016/j.jmrt.2021.02.085)) — EAF slag foaming + external RMSE/R2 figures.
- **Y2R12** ([DOI](https://doi.org/10.1186/2193-9772-3-8)) — NIMS fatigue dataset, error-modality warning.
- **D05** ([DOI](https://doi.org/10.1186/2193-9772-3-8)) — NIMS / Agrawal dataset provenance.

## Repository layout

- `README.md` — case summary, data policy, method, results and limitations.
- `src/bof_soft_sensor.py` — deterministic synthetic generator, physics prior, ridge hybrid model, metrics, conformal intervals.
- `scripts/run_case.py` — one-command reproduction and result regeneration.
- `tests/` — 14 tests covering data integrity, leakage, estimator correctness, headline result, baseline comparison and uncertainty.
- `docs/results.json`, `docs/results.md` — generated, checked-in evidence.
- `docs/model_card.md`, `docs/vv_report_bof.md` — reporting artefacts.
- `../.github/workflows/ci.yml` (repository root, job `soft-sensor-synthetic`) — installs dependencies, runs pytest and checks result reproducibility.
- `CONTRIBUTING.md` — how to propose changes.

Only open data and published literature are used for context. No plant or proprietary data are included. All artefacts are written in English.
