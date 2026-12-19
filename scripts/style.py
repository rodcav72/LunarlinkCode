"""Shared paths, plot style and output helpers for the paper scripts.

All paths are relative to the repository root, so the scripts run from any
working directory. The LOLA elevation model is located through the environment
variable LUNARLINK_DEM (default: data/ldem_20m_raw.npy).
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))            # lunarlink and xpic_sim packages

from lunarlink import energy as en       # noqa: E402

FIG = ROOT / "output" / "figures"
TAB = ROOT / "output" / "tables"
RES = ROOT / "results"
DEM_NPY = Path(os.environ.get("LUNARLINK_DEM", ROOT / "data" / "ldem_20m_raw.npy"))
for p in (FIG, TAB, RES):
    p.mkdir(parents=True, exist_ok=True)

# Categorical palette in fixed order, with line styles and markers as secondary encodings
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
LS = ["-", "--", "-.", ":", (0, (5, 1, 1, 1)), (0, (1, 1))]
MK = ["o", "s", "^", "D", "v", "P"]
INK, INK2 = "#191919", "#666666"
ARCH_COL = {"SISO": C[0], "DP": C[1], "MIMO2": C[2], "MIMO4": C[6], "DPMIMO2": C[4]}
ARCH_LAB = {k: v["label"] for k, v in en.ARCH.items()}
ARCH_SHORT = {"SISO": "SISO", "DP": "DP", "MIMO2": "LM 2x2", "MIMO4": "LM 4x4",
              "DPMIMO2": "DP-LM 2x2"}

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6,
    "legend.frameon": False, "savefig.bbox": "tight", "figure.dpi": 150,
})
W1, W2 = 5.9, 2.9     # double-column figure width, half width (in)
WC = 3.25             # single-column figure width (in)

GFMT = FuncFormatter(lambda v, p: f"{v:g}")


def gticks(ax, x=True, y=True):
    """Plain-number tick labels on log axes."""
    if x and ax.get_xscale() == "log":
        ax.xaxis.set_major_formatter(GFMT)
        ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, p: ""))
    if y and ax.get_yscale() == "log":
        ax.yaxis.set_major_formatter(GFMT)
        ax.yaxis.set_minor_locator(LogLocator(subs=(2, 5)))
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, p: f"{v:g}"))


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)
    print("  figure", name)


def table(name, header, rows, colspec=None):
    colspec = colspec or "l" + "r" * (len(header) - 1)
    lines = [r"\begin{tabular}{" + colspec + "}", r"\toprule",
             " & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(str(c) for c in r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / f"{name}.tex").write_text("\n".join(lines) + "\n")
    print("  table", name)


def update_json(name, data):
    """Merge data into results/<name>.json."""
    import json
    path = RES / f"{name}.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update(data)
    path.write_text(json.dumps(old, indent=1, default=float))
