"""Build the README figures from the committed result tables of the three REAL-data folders.

Run from anywhere:  python figures/make_figures.py
soft-sensor-synthetic/ is SYNTHETIC and is deliberately not drawn here.
Every plotted number is read from a committed CSV (or, for two README-only values, matched
against README text); asserts tie them to the values the READMEs report.
"""
import pathlib

import numpy as np
import pandas as pd

import style
from style import OI, SINGLE, DOUBLE, panel_letter

ROOT = pathlib.Path(__file__).resolve().parent.parent
B = ROOT / "bearings/outputs"
T = ROOT / "turbofan/outputs/kaggle"
E = ROOT / "steel-energy/outputs"

# 1 Bearings: random split vs honest splits (Kaggle T4 session, the only table with both models) --------
h = pd.read_csv(B / "kaggle/04_headline_table.csv")
assert len(h) == 6
protos = [("RANDOM split (inflated)", "Random window split\n(leaks)"),
          ("LOCO pooled (headline)", "Leave-one-load-out\n(honest)"),
          ("LOSO (mean of 3 sizes)", "Leave-one-fault-size-\nout (harder)")]
models = [("HistGB + handcrafted features", "HistGB + features", OI["blue"]),
          ("1D-CNN (raw windows)", "1D-CNN", OI["orange"])]
fig, ax = style.new(SINGLE, 62)
w = 0.38
for j, (mk, ml, c) in enumerate(models):
    vals = [float(h[(h.model == mk) & (h.protocol.str.startswith(pk.split(" (")[0]))].accuracy.iloc[0])
            for pk, _ in protos]
    xs = np.arange(3) + (j - 0.5) * w
    ax.bar(xs, vals, w, color=c, label=ml)
    for x, v in zip(xs, vals):
        ax.text(x, v + 0.015, f"{v:.3f}", ha="center", fontsize=6)
    if j == 1:
        assert vals[0] == 1.0 and vals[1] == 0.9763
ax.set_xticks(range(3), [p[1] for p in protos])
ax.set_ylim(0, 1.15)
ax.set_ylabel("Accuracy (4 classes, n = 928 windows\nfor leave-one-load-out)")
ax.legend(loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.08))
style.save(fig, "fig01_bearings_leakage")

# 2 Bearings: winner flips with environment (pooled LOCO accuracy) -------------------------------------
loc = pd.read_csv(B / "04_headline_table.csv")
kag = pd.read_csv(B / "kaggle/04_headline_table.csv")
fig, ax = style.new(SINGLE, 58)
for j, (mk, ml, c) in enumerate(models):
    v = [float(d[(d.model == mk) & d.protocol.str.startswith("LOCO")].accuracy.iloc[0]) for d in (loc, kag)]
    xs = np.arange(2) + (j - 0.5) * w
    ax.bar(xs, v, w, color=c, label=ml)
    for x, y in zip(xs, v):
        ax.text(x, y + 0.002, f"{y:.4f}", ha="center", fontsize=6)
    assert v == ([0.9429, 0.9871] if j == 0 else [0.9558, 0.9763])
ax.set_xticks(range(2), ["Local CPU", "Kaggle T4"])
ax.set_ylim(0.9, 1.012)
ax.set_ylabel("Leave-one-load-out accuracy")
ax.legend(loc="upper left", ncol=2)
style.save(fig, "fig02_bearings_environment")

# 3 Turbofan: test RMSE per subset, LSTM vs gradient boosting (Kaggle run) --------------------------------
hon = pd.read_csv(T / "04_honest_evaluation.csv")
base = pd.read_csv(T / "02_baseline_results.csv")
subs = ["FD001", "FD002", "FD003", "FD004"]
hist = [float(hon[(hon.subset == s) & (hon.model == "HistGB baseline")]["test RMSE"].iloc[0]) for s in subs]
lstm = [float(hon[(hon.subset == s) & (hon.model == "LSTM")]["test RMSE"].iloc[0]) for s in subs]
xgb = [float(base[(base.subset == s) & (base.model == "XGBoost")].rmse.iloc[0]) for s in subs]
assert [round(v, 2) for v in xgb] == [17.99, 31.12, 18.22, 30.56] and lstm == [16.44, 28.79, 16.07, 28.25]
fig, ax = style.new(SINGLE, 60)
w3 = 0.27
for k, (vals, lab, c) in enumerate([(hist, "HistGB", OI["blue"]), (xgb, "XGBoost", OI["sky"]),
                                    (lstm, "LSTM", OI["red"])]):
    xs = np.arange(4) + (k - 1) * w3
    ax.bar(xs, vals, w3, color=c, label=lab)
    for x, v in zip(xs, vals):
        ax.text(x, v + 0.5, f"{v:.1f}", ha="center", fontsize=5.5)
ax.set_xticks(range(4), [f"{s}\n(n = {n})" for s, n in zip(subs, (100, 259, 100, 248))])
ax.set_ylim(0, 38)
ax.set_ylabel("Test RMSE (cycles)")
ax.set_xlabel("C-MAPSS subset (test engines)")
ax.legend(loc="upper left", ncol=3)
style.save(fig, "fig03_turbofan_rmse")

# 4 Turbofan: LSTM error by true remaining life ---------------------------------------------------------
p = pd.read_csv(T / "03_lstm_test_predictions.csv")
p["err"] = p.pred_rul - p.true_rul
rm = p.groupby("subset").err.apply(lambda e: float(np.sqrt((e ** 2).mean())))
assert [round(rm[s], 2) for s in subs] == lstm
bins = [0, 30, 60, 90, 250]
labs = ["< 30", "30-60", "60-90", "> 90"]
p["band"] = pd.cut(p.true_rul, bins, labels=labs, right=False)
fig, ax = style.new(SINGLE, 60)
for s, c, m in zip(subs, [OI["blue"], OI["orange"], OI["green"], OI["red"]], "osD^"):
    g = p[p.subset == s].groupby("band", observed=True).err.apply(lambda e: float(np.sqrt((e ** 2).mean())))
    ax.plot(range(len(g)), g.values, color=c, marker=m, label=s)
ax.set_xticks(range(4), labs)
ax.set_xlabel("True remaining useful life at the last cycle (cycles)")
ax.set_ylabel("LSTM RMSE (cycles)")
ax.legend(loc="upper left", ncol=2)
style.save(fig, "fig04_turbofan_error_by_rul")

# 5 Steel energy: honest forecast error vs baselines (test Nov-Dec 2018, n = 5,856) ------------------------
nb2 = pd.read_csv(E / "nb02_baseline_results.csv")
nb4 = pd.read_csv(E / "nb04_honest_evaluation.csv")
t2 = nb2[(nb2.split == "test") & (nb2.environment == "local")].set_index("model").rmse_kwh
final = float(nb4[(nb4.evaluation.str.startswith("FINAL")) & (nb4.environment == "local")].rmse_kwh.iloc[0])
assert (t2["Persistence (24h ago)"], t2["Hour-of-week mean"], t2["HistGB forecast"], final) == (26.66, 20.14, 8.36, 8.52)
names = ["Persistence\n(24 h ago)", "Hour-of-week\nmean", "HistGB", "XGBoost\n(final)"]
vals = [26.66, 20.14, 8.36, final]
fig, ax = style.new(SINGLE, 58)
ax.bar(range(4), vals, color=[OI["grey"], OI["grey"], OI["blue"], OI["blue"]], width=0.6)
for i, v in enumerate(vals):
    ax.text(i, v + 0.5, f"{v:.2f}", ha="center")
ax.set_xticks(range(4), names)
ax.set_ylabel("Test RMSE (kWh per 15 min)")
ax.set_ylim(0, 31)
style.save(fig, "fig05_energy_forecast_error")

# 6 Steel energy: error by hour of day ----------------------------------------------------------------------
hr = pd.read_csv(E / "nb04_rmse_by_hour.csv")
assert len(hr) == 24 and hr.test_rmse_kwh.max() == 13.51
fig, ax = style.new(SINGLE, 55)
ax.bar(hr.hour, hr.test_rmse_kwh, color=OI["blue"], width=0.75)
ax.set_xlabel("Hour of day")
ax.set_ylabel("Test RMSE (kWh per 15 min)")
ax.set_xticks(range(0, 24, 3))
style.save(fig, "fig06_energy_error_by_hour")

# 7 Honest vs inflated, one row per REAL dataset (soft-sensor-synthetic excluded: synthetic) ---------------
tf = (ROOT / "turbofan/README.md").read_text(encoding="utf-8", errors="replace")
assert "4.58" in tf and "17.89" in tf
nb_inf = float(nb4[(nb4.evaluation == "HistGB nowcast - test (Nov-Dec)") & (nb4.environment == "local")].rmse_kwh.iloc[0])
assert nb_inf == 1.32
rows = [["Bearings (CWRU),\n1D-CNN", "Accuracy\n(higher is better)", "1.0000", "0.9763",
         "Random window split", "Leave-one-load-out"],
        ["Turbofan (C-MAPSS FD001),\nHistGB", "RMSE, cycles\n(lower is better)", "4.58", "17.89",
         "Random row split", "Leave-engines-out"],
        ["Steel energy (UCI),\nHistGB", "RMSE, kWh\n(lower is better)", f"{nb_inf:.2f}", "8.36",
         "Same-interval inputs", "Past-only, time split"]]
fig, ax = style.new(DOUBLE, 52)
ax.axis("off")
tb = ax.table(cellText=rows, colLabels=["Dataset, model", "Metric", "Inflated", "Honest", "Inflated protocol",
                                        "Honest protocol"], loc="center", cellLoc="center",
              colWidths=[0.22, 0.17, 0.09, 0.09, 0.21, 0.22])
tb.auto_set_font_size(False)
tb.set_fontsize(7)
tb.scale(1, 2.6)
for (r, c), cell in tb.get_celld().items():
    cell.set_linewidth(0.4)
    cell.set_edgecolor(OI["grey"])
    if r == 0:
        cell.set_text_props(fontweight="bold")
        cell.set_facecolor("#EEEEEE")
    elif c == 2:
        cell.set_facecolor("#F6D3C0")
    elif c == 3:
        cell.set_facecolor("#CBE7DD")
style.save(fig, "fig07_honest_vs_inflated")
