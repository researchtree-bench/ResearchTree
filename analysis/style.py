"""Shared figure style: serif fonts, one fixed colour per model (Claude family warm hues, OpenAI family cool
hues, lighter = smaller tier), text width 5.5 in. Call `setup()` before plotting; `save(fig, out, name)` writes
PDF and PNG into `out`."""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rt import COLOR, LAB, LADDER, NAME, ORDER  # noqa: E402,F401

TEXTWIDTH = 5.5           # inches
CAT_COLOR = {"stat-mech": "#b5572b", "hep-th": "#d9a13b", "cs.CC": "#3a78b5", "math.CO": "#5a4a9e"}
CAT_ORDER = ["stat-mech", "hep-th", "cs.CC", "math.CO"]


def setup(font=8):
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
        "font.size": font, "axes.labelsize": font, "axes.titlesize": font, "legend.fontsize": font - 1, "xtick.labelsize": font - 1, "ytick.labelsize": font - 1,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "lines.linewidth": 1.2, "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.4})


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    fig.savefig(f"{out}/{name}.pdf", bbox_inches="tight", pad_inches=0.02); fig.savefig(f"{out}/{name}.png", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig); print(f"saved {out}/{name}.pdf and .png")


def style_of(arm):
    """Line style by lab so the two families are distinguishable in grayscale too."""
    return "-" if LAB.get(arm) == "openai" else "--"
