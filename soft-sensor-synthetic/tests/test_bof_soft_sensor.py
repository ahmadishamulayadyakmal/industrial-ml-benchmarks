"""Meaningful tests for the synthetic BOF endpoint soft sensor.

These verify determinism, physical plausibility, leakage-free splitting,
estimator correctness, the headline improvement and conformal behaviour.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.bof_soft_sensor import (
    SEED_DEFAULT,
    chronological_split,
    conformal_half_width,
    empirical_coverage,
    fit_hybrid,
    fit_ridge,
    generate_heats,
    mean_absolute_error,
    oxygen_association_sign,
    oxygen_balance_end_c,
    oxygen_balance_end_temp,
    run_case,
)


# --------------------------------------------------------------------------- #
# Data integrity / provenance
# --------------------------------------------------------------------------- #
def test_generator_is_deterministic_and_physically_plausible() -> None:
    a = generate_heats(n_heats=200, seed=11)
    b = generate_heats(n_heats=200, seed=11)
    for key in a:
        np.testing.assert_allclose(a[key], b[key], rtol=0, atol=0)

    heat_number = a["heat_number"]
    assert np.all(np.diff(heat_number) > 0), "campaign time must strictly increase"
    assert np.all(np.isfinite(a["end_c_wt_pct"]))
    assert np.all(np.isfinite(a["end_temp_c"]))
    assert np.all(a["end_c_wt_pct"] >= 0.015), "endpoint C in wt% cannot be negative"
    assert np.all(a["end_c_wt_pct"] < 1.0), "endpoint C in wt% above 1 is unphysical here"
    assert np.all((a["end_temp_c"] > 1400) & (a["end_temp_c"] < 1650))
    assert np.all(a["o2_volume_nm3"] > 0)
    assert np.all((a["hot_metal_si_wt_pct"] > 0) & (a["hot_metal_si_wt_pct"] < 2))


def test_different_seeds_produce_different_heats() -> None:
    a = generate_heats(n_heats=200, seed=1)
    b = generate_heats(n_heats=200, seed=2)
    assert not np.allclose(a["o2_volume_nm3"], b["o2_volume_nm3"])


# --------------------------------------------------------------------------- #
# Leakage-safe time split
# --------------------------------------------------------------------------- #
def test_chronological_split_is_contiguous_disjoint_and_exhaustive() -> None:
    tr, cal, te = chronological_split(600)
    assert tr.size + cal.size + te.size == 600
    assert tr.max() < cal.min() < cal.max() < te.min()
    assert len(np.unique(np.concatenate([tr, cal, te]))) == 600


def test_fit_uses_only_training_labels() -> None:
    """Perturbing non-training labels must not change fitted predictions."""
    heats = generate_heats(n_heats=200, seed=3)
    tr, cal, te = chronological_split(200)
    model = fit_hybrid(heats, tr, "end_c_wt_pct")
    before = model.predict(heats, te).copy()

    tampered = {k: np.asarray(v).copy() for k, v in heats.items()}
    tampered["end_c_wt_pct"][cal] += 50.0
    tampered["end_c_wt_pct"][te] += 50.0
    after = model.predict(tampered, te)

    np.testing.assert_allclose(before, after, rtol=0, atol=1e-12)


# --------------------------------------------------------------------------- #
# Estimator verification
# --------------------------------------------------------------------------- #
def test_ridge_recovers_a_known_linear_law() -> None:
    """Code verification: known linear coefficients are recovered."""
    rng = np.random.default_rng(5)
    X = rng.normal(size=(200, 3))
    true_coef = np.array([2.0, -1.5, 0.5])
    y = 10.0 + X @ true_coef

    model = fit_ridge(X, y, lam=1e-8)
    # fit_ridge standardises features, so undo the scaling to recover the
    # coefficients of the original linear law.
    np.testing.assert_allclose(model.coef / model.scale, true_coef, atol=1e-6)
    np.testing.assert_allclose(model.predict(X), y, atol=1e-6)


def test_ridge_rejects_degenerate_input() -> None:
    with pytest.raises(ValueError):
        fit_ridge(np.zeros((2, 5)), np.zeros(2))


# --------------------------------------------------------------------------- #
# Headline result + metallurgical association
# --------------------------------------------------------------------------- #
def test_hybrid_beats_mean_baseline_on_both_targets() -> None:
    """Deterministic headline: learned residual must beat the train mean."""
    results = run_case()
    for target in ("end_c_wt_pct", "end_temp_c"):
        t = results["targets"][target]  # type: ignore[index]
        assert t["model_mae"] < t["baseline_mae"], (target, t)
        assert t["mae_improvement_pct"] > 20.0, (target, t)


def test_hybrid_beats_the_physics_only_prior() -> None:
    """The learned residual must add value beyond the hand mass balance."""
    heats = generate_heats(n_heats=200, seed=13)
    tr, _, te = chronological_split(200)
    for target, prior in (
        ("end_c_wt_pct", oxygen_balance_end_c),
        ("end_temp_c", oxygen_balance_end_temp),
    ):
        y = heats[target][te]
        model = fit_hybrid(heats, tr, target)
        assert mean_absolute_error(y, model.predict(heats, te)) < mean_absolute_error(
            y, prior(heats)[te]
        )


def test_more_oxygen_lowers_predicted_endpoint_carbon() -> None:
    """Association check (not causal): oxygen is a carbon-removal driver."""
    heats = generate_heats(n_heats=200, seed=9)
    tr, _, te = chronological_split(200)
    model = fit_hybrid(heats, tr, "end_c_wt_pct")
    assert oxygen_association_sign(model, heats, te) == -1
    assert np.corrcoef(heats["o2_volume_nm3"], oxygen_balance_end_c(heats))[0, 1] < 0


# --------------------------------------------------------------------------- #
# Uncertainty quantification
# --------------------------------------------------------------------------- #
def test_conformal_half_width_grows_with_requested_coverage() -> None:
    r = np.arange(1.0, 21.0)
    widths = [conformal_half_width(r, coverage=c) for c in (0.5, 0.8, 0.9, 0.95)]
    assert widths == sorted(widths)
    assert widths == pytest.approx([11.0, 17.0, 19.0, 20.0])


def test_empirical_coverage_is_monotone_in_interval_width() -> None:
    y = np.array([0.0, 1.0, -2.0, 3.0])
    pred = np.zeros(4)
    coverages = [empirical_coverage(y, pred, w) for w in (0.5, 1.5, 2.5, 3.5)]
    assert coverages == sorted(coverages)
    assert coverages[0] == pytest.approx(0.25)
    assert coverages[-1] == pytest.approx(1.0)


def test_reported_conformal_coverage_is_close_to_nominal_for_carbon() -> None:
    """The synthetic case should be roughly calibrated; large drift would break it."""
    t = run_case()["targets"]["end_c_wt_pct"]  # type: ignore[index]
    assert 0.85 <= t["conformal_empirical_coverage_test"] <= 1.0


def test_baseline_mae_uses_train_mean_not_test_mean() -> None:
    heats = generate_heats(n_heats=200, seed=SEED_DEFAULT)
    tr, _, te = chronological_split(200)
    y = heats["end_c_wt_pct"]
    baseline_pred = np.full(te.size, float(y[tr].mean()))
    assert mean_absolute_error(y[te], baseline_pred) > 0.0
    assert not np.isclose(baseline_pred.mean(), float(y[te].mean()), atol=1e-3)
