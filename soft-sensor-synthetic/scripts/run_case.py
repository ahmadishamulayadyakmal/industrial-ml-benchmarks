#!/usr/bin/env python3
"""Reproduce the C05 synthetic BOF soft-sensor results from the repo root.

Usage (from repository root):
    python scripts/run_case.py           # recompute and write docs/results.{json,md}
    python scripts/run_case.py --check   # verify checked-in docs/results.json is current

No network access, no downloads and no plant data are required.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.bof_soft_sensor import run_case  # noqa: E402

RESULTS_JSON = ROOT / "docs" / "results.json"
RESULTS_MD = ROOT / "docs" / "results.md"


def render_markdown(results: dict) -> str:
    data = results["data"]
    lines = [
        "# Computed results — synthetic BOF endpoint soft sensor",
        "",
        "> All numbers below were computed locally by `python scripts/run_case.py`",
        "> on SYNTHETIC data. No plant dataset and no paper-derived number is",
        "> reproduced here. See `README.md` for external-literature context.",
        "",
        f"- Generator: `{data['kind']}`",
        f"- Heats: {data['n_heats']} · seed: {data['seed']} · split (chronological): "
        f"{data['n_train']}/{data['n_calibration']}/{data['n_test']} "
        "(train/calibration/test)",
        "",
        "| Target | Unit | Train-mean MAE | Physics-only MAE | Hybrid MAE | Improvement vs mean | "
        "Hybrid RMSE | Hybrid R² | MAE 95% bootstrap CI (unit) | "
        "90% conformal half-width (unit) | Test coverage |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, t in results["targets"].items():
        ci = t["mae_bootstrap_ci95"]
        lines.append(
            f"| `{name}` | {t['unit']} | {t['baseline_mae']:.6g} | "
            f"{t['physics_only_mae']:.6g} | {t['model_mae']:.6g} | "
            f"{t['mae_improvement_pct']:.2f}% | {t['model_rmse']:.6g} | "
            f"{t['model_r2']:.4f} | [{ci[0]:.6g}, {ci[1]:.6g}] | "
            f"{t['conformal_half_width']:.6g} | "
            f"{100 * t['conformal_empirical_coverage_test']:.1f}% |"
        )
    lines += [
        "",
        "Train-mean baseline = mean of the target over the training partition only.",
        "Physics-only = fixed-utilisation oxygen/thermal balance, no learned correction.",
        "Hybrid = physics prior + ridge regression",
        "on (`actual - prior`) using train-only standardisation.",
        "Conformal half-width = split-conformal quantile of |calibration residual|",
        "at nominal 90%; test coverage is empirical and may differ under drift.",
        "MAE/RMSE are in the target unit; R² is dimensionless.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify checked-in results are current")
    args = parser.parse_args()

    fresh = run_case()
    if args.check:
        if not RESULTS_JSON.exists():
            print(f"MISSING: {RESULTS_JSON} (run 'python scripts/run_case.py')")
            return 1
        stored = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
        if stored != fresh:
            print("STALE: docs/results.json does not match a fresh run")
            return 1
        print("OK: docs/results.json matches a fresh run")
        return 0

    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(json.dumps(fresh, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    RESULTS_MD.write_text(render_markdown(fresh), encoding="utf-8")

    print(f"Wrote {RESULTS_JSON.relative_to(ROOT)} and {RESULTS_MD.relative_to(ROOT)}")
    for name, t in fresh["targets"].items():  # type: ignore[union-attr]
        print(
            f"  {name} [{t['unit']}]: baseline MAE {t['baseline_mae']:.6g} -> "
            f"hybrid MAE {t['model_mae']:.6g} "
            f"({t['mae_improvement_pct']:.2f}% lower), "
            f"90% conformal coverage {100 * t['conformal_empirical_coverage_test']:.1f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
