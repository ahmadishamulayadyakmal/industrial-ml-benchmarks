# industrial-ml-benchmarks

Honest evaluation of machine-learning models on industrial time series: bearing faults, jet-engine remaining life, steel-plant electricity use, and (synthetic only) a steelmaking soft sensor. In each folder the headline number comes from a split that does not leak, and a random-split number is shown only to prove the leak.

## Benchmark table

| # | Folder | Dataset | Real or synthetic | Task | Split protocol | Metric (n) | Headline result |
|---|---|---|---|---|---|---|---|
| 1 | [`bearings/`](bearings/) | CWRU bearing data, 12 kHz drive end, 40 files | Real | 4-class fault type (normal, inner race, ball, outer race) from 2,048-sample windows | Leave-one-load-out (train on 3 motor loads, test on the 4th), 4 folds pooled | Accuracy and macro-F1, n = 928 windows (232 per class) | Local CPU: 1D-CNN 0.9558 / 0.9552, HistGB 0.9429 / 0.9435. Kaggle T4: HistGB 0.9871 / 0.9871, 1D-CNN 0.9763 / 0.9761. The winner flips with the environment |
| 2 | [`turbofan/`](turbofan/) | NASA C-MAPSS FD001 to FD004 | Real (NASA simulation of engine degradation) | Remaining useful life (RUL), predicted at each test engine's last cycle | Official train/test split; leave-engines-out GroupKFold for validation | RMSE in cycles, n = 100 / 259 / 100 / 248 test engines (FD001 / FD002 / FD003 / FD004) | Kaggle run, best gradient-boosting baseline: 17.99 / 31.12 / 18.22 / 30.56. LSTM: 16.44 / 28.79 / 16.07 / 28.25 |
| 3 | [`steel-energy/`](steel-energy/) | UCI Steel Industry Energy Consumption (id 851), DAEWOO Steel, Gwangyang | Real | Forecast `Usage_kWh` per 15-minute interval from past usage and calendar | Time split: fit on January to October 2018, test once on November to December 2018 | RMSE in kWh, n = 5,856 test intervals (mean usage 24.9 kWh) | HistGB 8.36 kWh. Tuned XGBoost 8.52. Naive hour-of-week mean 20.14. Persistence 26.66 |
| 4 | [`soft-sensor-synthetic/`](soft-sensor-synthetic/) | Simulated BOF campaign, 600 heats, seed 20261124 | **SYNTHETIC. Not plant data** | Predict endpoint carbon (wt%) and temperature (°C) | Chronological split: 360 train, 120 calibration, 120 test heats | MAE, n = 120 test heats | Carbon MAE 0.009176 wt% vs 0.06117 for the train-mean baseline. Temperature MAE 2.16028 °C vs 5.27535. Says nothing about real-plant accuracy |

Every number is copied from the committed outputs of the folder it names. Read the folder README before you quote a number: environments differ (see bearings), and one run is one run.

What the first three folders show, in short:

- Random splits flatter the model (bearings: the CNN scores 1.0000 on a random window split; turbofan FD001: 4.58 vs 17.89 RMSE; steel-energy: same-interval CO2 gives R² 0.998, past-only features give 0.928).
- The model that wins can depend on the run environment (bearings).
- A tuned model can lose to a simpler one on the untouched test set (steel-energy).

## Results at a glance

Figures are built by `figures/make_figures.py` from the committed result tables of the three real-data folders (style in `figures/style.py`: Springer Nature column widths, 7 pt Times, Okabe-Ito colours). PNG (600 dpi) is in `figures/png/`, PDF in `figures/pdf/`. The script asserts each headline value against the number the READMEs report. `soft-sensor-synthetic/` is SYNTHETIC and is not drawn in any figure.

![Honest versus inflated scores](figures/png/fig07_honest_vs_inflated.png)

**Fig. 1.** One row per real dataset: the inflated score from a leaking protocol and the honest score from the protocol the folder reports. Bearings: CWRU, 1D-CNN, Kaggle T4 run, n = 928 windows for leave-one-load-out. Turbofan: C-MAPSS FD001, 100 test engines, Kaggle run; the 4.58 value is quoted from `turbofan/README.md`. Steel energy: UCI, 5,856 test intervals. Reading: every leaking protocol gives a better number than the honest one, by 2.4 points of accuracy, 3.9 times in RMSE and 6.3 times in RMSE.

![Bearing leakage](figures/png/fig01_bearings_leakage.png)

**Fig. 2.** CWRU 12 kHz drive-end accuracy under three splits, Kaggle T4 run (`bearings/outputs/kaggle/04_headline_table.csv`). Reading: only the 1D-CNN reaches a perfect 1.000 on the random split, which proves the leak. Holding out a fault size drops both models below 0.5, so the 0.98 of leave-one-load-out does not cover unseen fault sizes. HistGB scores lower on the random split than on leave-one-load-out in this run; the table has one run per cell.

![Bearings by environment](figures/png/fig02_bearings_environment.png)

**Fig. 3.** Pooled leave-one-load-out accuracy (n = 928) for the same code run locally on CPU and on a Kaggle T4. The y axis starts at 0.90. Reading: the better model changes with the environment, so a difference of 1 to 2 points is within run-to-run variation.

![Turbofan RMSE](figures/png/fig03_turbofan_rmse.png)

**Fig. 4.** Test RMSE at each test engine's last cycle, per C-MAPSS subset, Kaggle run (`turbofan/outputs/kaggle/`). Reading: the LSTM is best in all four subsets (by 1.6 to 2.3 cycles against the best baseline), and FD002 and FD004 are about 1.7 times harder than FD001 and FD003 for every model.

![Turbofan error by remaining life](figures/png/fig04_turbofan_error_by_rul.png)

**Fig. 5.** LSTM RMSE by true remaining life at the last cycle, computed from `turbofan/outputs/kaggle/03_lstm_test_predictions.csv`. Engines per band (FD001 / FD002 / FD003 / FD004): under 30 cycles 25 / 60 / 20 / 52, 30-60 14 / 42 / 21 / 38, 60-90 13 / 46 / 22 / 41, over 90 48 / 111 / 37 / 117. The bands re-slice the same test set as Fig. 4 (the per-subset RMSE is asserted). Reading: error is small near failure (4 to 8 cycles) and large for engines far from it. Bands of 13 to 25 engines are noisy. The saved outputs hold no baseline predictions, so no per-band baseline is drawn.

![Steel energy forecast error](figures/png/fig05_energy_forecast_error.png)

**Fig. 6.** Steel-industry energy (UCI id 851): test RMSE per 15-minute interval on November to December 2018 (n = 5,856, mean 24.9 kWh), local run. Reading: both gradient-boosting models cut the error of the hour-of-week mean by about 58%. The tuned XGBoost (8.52) does not beat the untuned HistGB (8.36).

![Steel energy error by hour](figures/png/fig06_energy_error_by_hour.png)

**Fig. 7.** Test RMSE by hour of day for the final forecast model (`steel-energy/outputs/nb04_rmse_by_hour.csv`). Reading: the error is about 1 kWh from 02:00 to 07:00 and 7.5 to 13.5 kWh from 08:00 to 17:00, so the average hides where the model fails.

## How to run

Each folder is self-contained. Datasets are downloaded by the notebooks, never committed.

```bash
cd bearings        # or turbofan, steel-energy
pip install -r requirements.txt
python -m jupyter execute notebooks/01_eda.ipynb   # then 02, 03, 04
```

Run notebooks from inside the folder (the data loaders use `./data`).

```bash
cd soft-sensor-synthetic
pip install -r requirements.txt
python scripts/run_case.py --check   # fresh run must match the committed results
python -m pytest -q
```

Data sources and download notes are in each folder (`bearings/README.md`, `turbofan/data/README.md`, `steel-energy/data/README.md`). The CNN and LSTM notebooks were also run on a Kaggle T4; the session tables are in `bearings/outputs/kaggle/` and `turbofan/outputs/kaggle/`.

## CI

One workflow, [`.github/workflows/ci.yml`](.github/workflows/ci.yml), runs one job per folder. `soft-sensor-synthetic` runs its tests and checks that the committed results reproduce. The three notebook folders get a structure check only (scripts compile, notebooks are valid, result tables are not empty).

## Limits

- CI does not re-run the notebooks, so a green check does not confirm the published numbers. The soft-sensor folder is the only one whose numbers CI reproduces.
- Notebook results were produced in the environments named in each README (local CPU, Kaggle CPU or T4, Colab T4). Same code gives slightly different decimals across environments.
- CWRU states no license, so the `.mat` files are downloaded, not redistributed (see `bearings/README.md`). The UCI energy dataset has no explicit license field (see `steel-energy/README.md`).
- `soft-sensor-synthetic/` is a method demo on simulated data. It is listed last on purpose.
- History: the code from the former repos `turbofan-rul`, `steel-industry-energy` and `steelmaking-soft-sensors` was imported with its commits (`git log -- <folder>`). The bearing project was moved into `bearings/` in one commit; use `git log --follow -- bearings/README.md` for its older history.

## Former repositories

| Folder | Former repository |
|---|---|
| `bearings/` | `bearing-fault-diagnosis` (this repository, renamed) |
| `turbofan/` | `turbofan-rul` |
| `steel-energy/` | `steel-industry-energy` |
| `soft-sensor-synthetic/` | `steelmaking-soft-sensors` |

## License

MIT, see [`LICENSE`](LICENSE). Datasets keep their own terms.
