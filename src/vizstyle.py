"""Shared figure style. Categorical hues assigned to *entities* (methods) in fixed order, never by rank.
Palette: validated reference categorical palette (light mode); markers give secondary encoding."""
import matplotlib as mpl
import matplotlib.pyplot as plt

PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

# entity -> (color, marker). Fixed for the whole project.
METHOD = {
    "FP (bf16)":          (PAL[0], "o"),
    "2-bit":              (PAL[1], "s"),
    "2-bit + fallback":   (PAL[2], "D"),
    "R1 SFT":             (PAL[3], "^"),
    "R2 OPD":             (PAL[4], "v"),
    "R3 GRPO":            (PAL[5], "P"),
    "R4 OPD+GRPO":        (PAL[6], "X"),
    "R5 Rescue":          (PAL[7], "*"),
}
MODEL = {"Qwen3-1.7B": (PAL[0], "o"), "Qwen3-4B": (PAL[1], "s"), "Qwen3-8B": (PAL[2], "D")}


def setup():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
        "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "text.color": TEXT, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "lines.linewidth": 2.0, "lines.markersize": 5, "savefig.dpi": 220, "savefig.bbox": "tight",
        "pdf.fonttype": 42,
    })


def save(fig, name):
    from .common import FIGS
    fig.savefig(FIGS / f"{name}.pdf")
    fig.savefig(FIGS / f"{name}.png")
    plt.close(fig)
