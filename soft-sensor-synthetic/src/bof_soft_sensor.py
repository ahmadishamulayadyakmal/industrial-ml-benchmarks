"""Physics-grounded BOF endpoint soft sensor -- SYNTHETIC demonstration.

IMPORTANT -- DATA POLICY
------------------------
Every heat generated in this module is SYNTHETIC. No plant data, no proprietary
data and no downloaded dataset are used. The generator encodes a simplified
oxygen/mass balance with realistic stoichiometry so that the *method* (hybrid
physics + learned residual, leakage-safe time split, conformal intervals) can
be demonstrated and verified. Numbers produced here are NOT plant validation.

Units (never mixed silently)
----------------------------
mass                 t
temperature          degC
oxygen volume        Nm3 (normal cubic metres)
composition          wt% (mass percent), NOT at%
time                 heat sequence number within one campaign
MAE / RMSE           same unit as the target (wt% C or degC)

Stoichiometry used by the generator (Nm3 O2 per tonne per wt% element):
    Si -> SiO2 : 8.0
    C  -> CO   : 9.33
These follow from 1 wt% of 1 t = 10 kg and a 22.4 L/mol molar volume.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------- #
# Constants (explicit units in the names)
# --------------------------------------------------------------------------- #
O2_NM3_PER_WTPCT_SI_PER_T = 8.0
O2_NM3_PER_WTPCT_C_PER_T = 9.33
O2_UTILISATION_NOMINAL = 0.980
O2_UTILISATION_CAMPAIGN_DROP = 0.015  # end-of-campaign loss of lance efficiency

N_HEATS_DEFAULT = 600
SEED_DEFAULT = 20261124

# Chronological fractions: train / calibration / test. Calibration is used
# only for split-conformal interval width, never for fitting model weights.
SPLIT_FRACTIONS = (0.60, 0.20, 0.20)

FEATURE_NAMES: Tuple[str, ...] = (
    "o2_per_charge_nm3_per_t",   # Nm3/t
    "si_oxidation_demand_nm3",   # Nm3
    "scrap_fraction",            # dimensionless
    "hot_metal_temp_dev_c",      # degC
    "campaign_fraction",         # dimensionless, known at tap time
)

TEMPERATURE_FEATURE_NAMES: Tuple[str, ...] = (
    "hot_metal_temp_c",          # degC
    "si_wt_pct",                 # wt%
    "scrap_mass_t",              # t
    "lime_mass_t",               # t
    "o2_volume_nm3",             # Nm3
    "campaign_fraction",         # dimensionless
)


# --------------------------------------------------------------------------- #
# Synthetic heat generator
# --------------------------------------------------------------------------- #
def generate_heats(n_heats: int = N_HEATS_DEFAULT, seed: int = SEED_DEFAULT) -> Dict[str, np.ndarray]:
    """Generate one synthetic BOF campaign with SOURCE-DRIVEN process drift.

    Returns a mapping of 1-D arrays of length ``n_heats``. ``heat_number`` is
    strictly increasing and represents campaign time; it exists so that the
    time-aware split can be exercised honestly.
    """
    if n_heats < 50:
        raise ValueError("n_heats must be >= 50 for a train/calibration/test split")
    rng = np.random.default_rng(seed)
    t = np.arange(n_heats, dtype=float)
    frac = t / max(n_heats - 1, 1)

    hot_metal_mass_t = 150.0 + rng.normal(0.0, 2.0, n_heats)
    scrap_mass_t = 30.0 + rng.normal(0.0, 1.5, n_heats)
    hot_metal_temp_c = 1350.0 + rng.normal(0.0, 10.0, n_heats)
    hot_metal_c_wt_pct = 4.20 + rng.normal(0.0, 0.03, n_heats)
    hot_metal_si_wt_pct = np.clip(0.50 + rng.normal(0.0, 0.03, n_heats), 0.20, 0.90)
    lime_mass_t = 12.0 + rng.normal(0.0, 1.0, n_heats)
    o2_volume_nm3 = 8200.0 + rng.normal(0.0, 30.0, n_heats)
    blow_duration_s = 900.0 + rng.normal(0.0, 25.0, n_heats)

    # ---- endpoint carbon from an oxygen balance ---------------------------- #
    utilisation = O2_UTILISATION_NOMINAL - O2_UTILISATION_CAMPAIGN_DROP * frac
    o2_effective_nm3 = o2_volume_nm3 * utilisation
    o2_si_nm3 = O2_NM3_PER_WTPCT_SI_PER_T * hot_metal_si_wt_pct * hot_metal_mass_t
    # Fe oxidation / slag dissolution sink, approximated as a linear function
    # of charge mass and lime addition.
    o2_other_nm3 = 3.0 * hot_metal_mass_t + 12.0 * lime_mass_t
    o2_for_c_nm3 = np.maximum(o2_effective_nm3 - o2_si_nm3 - o2_other_nm3, 0.0)
    charge_t = hot_metal_mass_t + scrap_mass_t
    c_removed_wt_pct = o2_for_c_nm3 / (O2_NM3_PER_WTPCT_C_PER_T * charge_t)

    end_c_wt_pct = (
        hot_metal_c_wt_pct
        - c_removed_wt_pct
        + rng.normal(0.0, 0.010, n_heats)  # sampling/analysis noise, wt%
    )
    end_c_wt_pct = np.clip(end_c_wt_pct, 0.015, None)

    # ---- endpoint temperature --------------------------------------------- #
    # Oxidation is exothermic; scrap and lime are thermal sinks. The small
    # campaign term represents slowly changing refractory condition.
    end_temp_c = (
        1510.0
        + 22.0 * (hot_metal_si_wt_pct - 0.50)
        + 9.0 * (hot_metal_c_wt_pct - 4.20)
        - 0.55 * (scrap_mass_t - 30.0)
        - 0.70 * (lime_mass_t - 12.0)
        + 0.02 * (o2_volume_nm3 - 8200.0)
        - 8.0 * frac
        + rng.normal(0.0, 3.0, n_heats)  # degC measurement noise
    )

    return {
        "heat_number": t,
        "campaign_fraction": frac,
        "hot_metal_mass_t": hot_metal_mass_t,
        "scrap_mass_t": scrap_mass_t,
        "hot_metal_temp_c": hot_metal_temp_c,
        "hot_metal_c_wt_pct": hot_metal_c_wt_pct,
        "hot_metal_si_wt_pct": hot_metal_si_wt_pct,
        "lime_mass_t": lime_mass_t,
        "o2_volume_nm3": o2_volume_nm3,
        "blow_duration_s": blow_duration_s,
        "end_c_wt_pct": end_c_wt_pct,
        "end_temp_c": end_temp_c,
    }


# --------------------------------------------------------------------------- #
# Physics prior (what an operator's hand mass balance would predict)
# --------------------------------------------------------------------------- #
def oxygen_balance_end_c(heats: Mapping[str, np.ndarray], utilisation: float = O2_UTILISATION_NOMINAL) -> np.ndarray:
    """Endpoint carbon (wt%) from a fixed-utilisation oxygen mass balance.

    Deliberately uses the NOMINAL utilisation: it does not know about campaign
    drift. This is the physically meaningful prior that the learned residual
    is expected to correct.
    """
    charge_t = heats["hot_metal_mass_t"] + heats["scrap_mass_t"]
    o2_effective = heats["o2_volume_nm3"] * utilisation
    o2_si = O2_NM3_PER_WTPCT_SI_PER_T * heats["hot_metal_si_wt_pct"] * heats["hot_metal_mass_t"]
    o2_other = 3.0 * heats["hot_metal_mass_t"] + 12.0 * heats["lime_mass_t"]
    o2_for_c = np.maximum(o2_effective - o2_si - o2_other, 0.0)
    c_removed = o2_for_c / (O2_NM3_PER_WTPCT_C_PER_T * charge_t)
    return np.clip(heats["hot_metal_c_wt_pct"] - c_removed, 0.015, None)


def oxygen_balance_end_temp(heats: Mapping[str, np.ndarray]) -> np.ndarray:
    """Endpoint temperature (degC) from the nominal thermal balance."""
    return (
        1510.0
        + 22.0 * (heats["hot_metal_si_wt_pct"] - 0.50)
        + 9.0 * (heats["hot_metal_c_wt_pct"] - 4.20)
        - 0.55 * (heats["scrap_mass_t"] - 30.0)
        - 0.70 * (heats["lime_mass_t"] - 12.0)
        + 0.02 * (heats["o2_volume_nm3"] - 8200.0)
    )


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #
def build_end_c_features(heats: Mapping[str, np.ndarray]) -> np.ndarray:
    """Return an (n, 5) feature matrix; column names in FEATURE_NAMES."""
    charge_t = heats["hot_metal_mass_t"] + heats["scrap_mass_t"]
    return np.column_stack(
        [
            heats["o2_volume_nm3"] / charge_t,
            O2_NM3_PER_WTPCT_SI_PER_T * heats["hot_metal_si_wt_pct"] * heats["hot_metal_mass_t"],
            heats["scrap_mass_t"] / charge_t,
            heats["hot_metal_temp_c"] - 1350.0,
            heats["campaign_fraction"],
        ]
    )


def build_end_temp_features(heats: Mapping[str, np.ndarray]) -> np.ndarray:
    """Return an (n, 6) feature matrix; names in TEMPERATURE_FEATURE_NAMES."""
    return np.column_stack(
        [
            heats["hot_metal_temp_c"],
            heats["hot_metal_si_wt_pct"],
            heats["scrap_mass_t"],
            heats["lime_mass_t"],
            heats["o2_volume_nm3"],
            heats["campaign_fraction"],
        ]
    )


# --------------------------------------------------------------------------- #
# Time-aware split
# --------------------------------------------------------------------------- #
def chronological_split(n: int, fractions: Sequence[float] = SPLIT_FRACTIONS) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Contiguous, non-overlapping train / calibration / test index arrays.

    The split is by campaign time (heat number), never random. With temporal
    drift present, a random split would mix future information into training
    and produce an optimistically biased headline metric.
    """
    if len(fractions) != 3:
        raise ValueError("fractions must contain exactly three values")
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError("fractions must sum to 1")
    a = int(round(n * fractions[0]))
    b = int(round(n * (fractions[0] + fractions[1])))
    if not 0 < a < b < n:
        raise ValueError("split fractions leave an empty partition")
    return np.arange(0, a), np.arange(a, b), np.arange(b, n)


# --------------------------------------------------------------------------- #
# Ridge regression (no ML framework dependency)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RidgeModel:
    """Standardised ridge regression fitted on training data only."""

    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float
    lam: float

    def predict(self, X: np.ndarray) -> np.ndarray:
        Z = (np.asarray(X, dtype=float) - self.mean) / self.scale
        return self.intercept + Z @ self.coef


def fit_ridge(X: np.ndarray, y: np.ndarray, lam: float = 1.0) -> RidgeModel:
    """Fit ridge via the normal equations; features standardised on X only."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
        raise ValueError("X must be (n, p) and y must be (n,)")
    if X.shape[0] <= X.shape[1]:
        raise ValueError("need more rows than features for a stable fit")
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    Z = (X - mean) / scale
    Zc = Z - Z.mean(axis=0)
    yc = y - y.mean()
    p = Z.shape[1]
    coef = np.linalg.solve(Zc.T @ Zc + lam * np.eye(p), Zc.T @ yc)
    intercept = float(y.mean() - Z.mean(axis=0) @ coef)
    return RidgeModel(mean=mean, scale=scale, coef=coef, intercept=intercept, lam=lam)


# --------------------------------------------------------------------------- #
# Hybrid model: physics prior + learned residual
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class HybridSoftSensor:
    """physics prior + ridge correction of (actual - prior).

    ``target`` is either ``"end_c_wt_pct"`` or ``"end_temp_c"``.
    """

    target: str
    ridge: RidgeModel
    lam: float

    def prior(self, heats: Mapping[str, np.ndarray]) -> np.ndarray:
        if self.target == "end_c_wt_pct":
            return oxygen_balance_end_c(heats)
        if self.target == "end_temp_c":
            return oxygen_balance_end_temp(heats)
        raise ValueError(f"unknown target: {self.target}")

    def features(self, heats: Mapping[str, np.ndarray]) -> np.ndarray:
        if self.target == "end_c_wt_pct":
            return build_end_c_features(heats)
        if self.target == "end_temp_c":
            return build_end_temp_features(heats)
        raise ValueError(f"unknown target: {self.target}")

    def predict(self, heats: Mapping[str, np.ndarray], idx: np.ndarray | slice | None = None) -> np.ndarray:
        subset = _subset(heats, idx)
        return self.prior(subset) + self.ridge.predict(self.features(subset))


def _subset(heats: Mapping[str, np.ndarray], idx: np.ndarray | slice | None) -> Dict[str, np.ndarray]:
    if idx is None:
        return {k: np.asarray(v) for k, v in heats.items()}
    return {k: np.asarray(v)[idx] for k, v in heats.items()}


def fit_hybrid(
    heats: Mapping[str, np.ndarray],
    idx: np.ndarray,
    target: str,
    lam: float = 1.0,
) -> HybridSoftSensor:
    """Fit the residual ridge on training indices only."""
    if target not in ("end_c_wt_pct", "end_temp_c"):
        raise ValueError(f"unknown target: {target}")
    sub = _subset(heats, idx)
    if target == "end_c_wt_pct":
        prior = oxygen_balance_end_c(sub)
        X = build_end_c_features(sub)
    else:
        prior = oxygen_balance_end_temp(sub)
        X = build_end_temp_features(sub)
    residual = sub[target] - prior
    return HybridSoftSensor(target=target, ridge=fit_ridge(X, residual, lam=lam), lam=lam)


# --------------------------------------------------------------------------- #
# Metrics and uncertainty
# --------------------------------------------------------------------------- #
def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    ss_res = float(np.sum((y_true - np.asarray(y_pred)) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def bootstrap_mae_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    seed: int = SEED_DEFAULT,
    n_boot: int = 2000,
    alpha: float = 0.05,
) -> Tuple[float, float]:
    """Residual bootstrap percentile CI for test MAE (same unit as target)."""
    err = np.abs(np.asarray(y_true) - np.asarray(y_pred))
    rng = np.random.default_rng(seed)
    draws = rng.choice(err, size=(n_boot, err.size), replace=True).mean(axis=1)
    return float(np.quantile(draws, alpha / 2)), float(np.quantile(draws, 1 - alpha / 2))


def conformal_half_width(cal_residual: np.ndarray, coverage: float = 0.90) -> float:
    """Split-conformal interval half-width from calibration absolute residuals.

    Uses the finite-sample conformal quantile ceil((n+1)*(1-alpha))/n so the
    interval is valid under exchangeability, capped at the empirical maximum.
    """
    r = np.sort(np.abs(np.asarray(cal_residual, dtype=float)))
    n = r.size
    alpha = 1.0 - coverage
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    k = min(max(k, 1), n)
    return float(r[k - 1])


def empirical_coverage(y_true: np.ndarray, y_pred: np.ndarray, half_width: float) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred)) <= half_width))


def oxygen_association_sign(model: HybridSoftSensor, heats: Mapping[str, np.ndarray], idx: np.ndarray, eps: float = 0.01) -> int:
    """Finite-difference sign of d(predicted endpoint C)/d(oxygen volume).

    Returns -1 if more oxygen lowers predicted carbon (metallurgically
    consistent), +1 otherwise. This is an ASSOCIATION check, not causal.
    """
    if model.target != "end_c_wt_pct":
        raise ValueError("oxygen association is defined for end_c_wt_pct only")
    sub = _subset(heats, idx)
    perturbed = {k: v.copy() for k, v in sub.items()}
    perturbed["o2_volume_nm3"] = sub["o2_volume_nm3"] * (1.0 + eps)
    base = model.predict(sub).mean()
    changed = model.predict(perturbed).mean()
    return -1 if changed < base else 1


# --------------------------------------------------------------------------- #
# Full pipeline
# --------------------------------------------------------------------------- #
def run_case(n_heats: int = N_HEATS_DEFAULT, seed: int = SEED_DEFAULT) -> Dict[str, object]:
    """Run the complete time-aware case and return JSON-serialisable metrics."""
    heats = generate_heats(n_heats=n_heats, seed=seed)
    tr, cal, te = chronological_split(n_heats)

    results: Dict[str, object] = {
        "data": {
            "kind": "SYNTHETIC, physics-grounded oxygen/mass balance (no plant data)",
            "n_heats": int(n_heats),
            "seed": int(seed),
            "split_fractions": list(SPLIT_FRACTIONS),
            "n_train": int(tr.size),
            "n_calibration": int(cal.size),
            "n_test": int(te.size),
        },
        "targets": {},
    }

    for target, unit in (("end_c_wt_pct", "wt%"), ("end_temp_c", "degC")):
        model = fit_hybrid(heats, tr, target)

        # Baselines are fitted on TRAIN only; no test information is used.
        train_mean = float(np.asarray(heats[target])[tr].mean())
        baseline_pred = np.full(te.size, train_mean)

        model_pred = model.predict(heats, te)
        cal_resid = np.asarray(heats[target])[cal] - model.predict(heats, cal)

        hw = conformal_half_width(cal_resid, coverage=0.90)
        ci_lo, ci_hi = bootstrap_mae_ci(np.asarray(heats[target])[te], model_pred, seed=seed)
        y_test = np.asarray(heats[target])[te]
        baseline_mae = mean_absolute_error(y_test, baseline_pred)
        physics_mae = mean_absolute_error(y_test, model.prior(_subset(heats, te)))
        model_mae = mean_absolute_error(y_test, model_pred)

        target_result: Dict[str, object] = {
            "unit": unit,
            "baseline": "train-set mean predictor",
            "baseline_mae": round(baseline_mae, 6),
            "physics_only_mae": round(physics_mae, 6),
            "model_mae": round(model_mae, 6),
            "mae_improvement_pct": round(100.0 * (baseline_mae - model_mae) / baseline_mae, 3),
            "model_rmse": round(root_mean_squared_error(np.asarray(heats[target])[te], model_pred), 6),
            "model_r2": round(r_squared(np.asarray(heats[target])[te], model_pred), 6),
            "mae_bootstrap_ci95": [round(ci_lo, 6), round(ci_hi, 6)],
            "conformal_coverage_target": 0.90,
            "conformal_half_width": round(hw, 6),
            "conformal_empirical_coverage_test": round(
                empirical_coverage(np.asarray(heats[target])[te], model_pred, hw), 6
            ),
            "residual_calibration_mean": round(float(np.mean(cal_resid)), 6),
        }
        if target == "end_c_wt_pct":
            target_result["oxygen_association_sign"] = oxygen_association_sign(model, heats, te)
        results["targets"][target] = target_result  # type: ignore[index]

    return results
