"""One figure style for the whole report. No titles: the LaTeX caption is the title."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Okabe-Ito colorblind-safe palette
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]
WIDTH = {"full": 6.0, "half": 3.2}


def setup():
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
        "axes.prop_cycle": matplotlib.cycler(color=PALETTE),
        "axes.spines.top": False, "axes.spines.right": False,
        "savefig.bbox": "tight", "pdf.fonttype": 42,
    })


def new_figure(size="full", ncols=1, height_ratio=0.62):
    setup()
    w = WIDTH[size]
    fig, ax = plt.subplots(1, ncols, figsize=(w, w * height_ratio), squeeze=True)
    return fig, ax
