# Changelog

## [Unreleased]

### Added

- `src/bof_soft_sensor.py`: deterministic, SYNTHETIC physics-grounded BOF heat generator; fixed-utilisation oxygen/thermal balance prior; ridge residual hybrid model; chronological train/calibration/test split; MAE/RMSE/R², residual-bootstrap CIs and split-conformal intervals.
- `scripts/run_case.py`: one-command reproduction that regenerates `docs/results.json` and `docs/results.md`, plus a `--check` mode.
- `tests/`: 14 tests covering determinism, data integrity, leakage-free splitting, ridge code verification, headline improvement, baseline comparison, metallurgical association, conformal quantile correctness and results sync.
- `requirements.txt`: `numpy>=1.24,<3`, `pytest>=7,<9`.
- `docs/results.json`, `docs/results.md`, `docs/model_card_bof.md`, `docs/vv_report_bof.md`.

### Changed

- `.github/workflows/ci.yml`: now installs dependencies, runs `python -m pytest -q` and verifies checked-in results with `python scripts/run_case.py --check`.
- `README.md`: replaced the planned-skeleton deliverables with the implemented synthetic BOF case, computed results with units, reproduction commands and explicit limitations.

### Not changed

- No plant data, proprietary data, external downloads or large binaries are included.
