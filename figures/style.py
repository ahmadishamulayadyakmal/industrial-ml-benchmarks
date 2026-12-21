"""Springer Nature journal figure style: one place for fonts, sizes, colours and saving."""
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
MM = 1 / 25.4
SINGLE = 84 * MM   # single-column width, inches
DOUBLE = 174 * MM  # double-column width, inches

# Okabe-Ito colour-blind-safe palette
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
      "yellow": "#F0E442", "blue": "#0072B2", "red": "#D55E00", "pink": "#CC79A7",
      "grey": "#7F7F7F"}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5,
    "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "lines.linewidth": 1.0, "lines.markersize": 3.5, "axes.grid": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "savefig.dpi": 600, "figure.dpi": 150,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def new(width=SINGLE, height_mm=62, **kw):
    """Figure of a Springer column width. No title inside the figure."""
    return plt.subplots(figsize=(width, height_mm * MM), constrained_layout=True, **kw)


def panel_letter(ax, letter):
    ax.text(-0.02, 1.04, letter, transform=ax.transAxes, fontsize=8, fontweight="bold",
            va="bottom", ha="right")


def save(fig, name):
    for sub, ext in (("png", "png"), ("pdf", "pdf")):
        d = HERE / sub
        d.mkdir(exist_ok=True)
        fig.savefig(d / f"{name}.{ext}", dpi=600)
    plt.close(fig)
    print("saved", name)
