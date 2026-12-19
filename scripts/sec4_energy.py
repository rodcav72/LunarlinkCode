"""Section IV (energy model) and Appendix A of the paper.

Outputs
  Fig. 6   output/figures/f6_breakdown_col.pdf  power breakdown per terminal
  Table 4  output/tables/tA_params.tex          all model parameters and defaults
           (the paper's Appendix table adds sources and ranges by hand)
  results/energy.json                            terminal powers quoted in Section IV

Usage: python scripts/sec4_energy.py
"""
from dataclasses import fields

import numpy as np
import matplotlib.pyplot as plt

from style import C, INK, WC, ARCH_SHORT, save, table, update_json
from lunarlink import energy as en

CASES = [("SISO", 1e9), ("SISO", 2e9), ("DP", 2e9), ("MIMO2", 2e9), ("DP", 3e9),
         ("MIMO2", 3e9), ("DPMIMO2", 4e9), ("MIMO4", 4e9)]


def fig6_breakdown():
    link, hw = en.LinkParams(), en.HWParams()
    comps = ["PA (DC)", "RF chains + converters", "LO synthesizers", "Baseband",
             "DC-DC loss", "Thermal make-up"]
    vals, labels, out = [], [], {}
    for a, R in CASES:
        r = en.evaluate(a, R, link, hw)
        labels.append(f"{ARCH_SHORT[a]}, {R/1e9:g} Gb/s")
        fixed = r["p_chain"] - r["p_pa_dc"]
        raw = r["p_chain"] + r["p_synth"] + r["p_bb"]
        v = [r["p_pa_dc"], fixed, r["p_synth"], r["p_bb"], raw / hw.eta_dcdc - raw, r["p_heater"]]
        vals.append(v)
        out[f"{a}_{R/1e9:g}G"] = dict(zip(comps, map(float, v)), P_term=float(r["P_term"]))
    vals = np.array(vals)[::-1]; labels = labels[::-1]
    fig, ax = plt.subplots(figsize=(WC, 3.3))
    y = np.arange(len(CASES)); left = np.zeros(len(CASES))
    for k, lab in enumerate(comps):
        if vals[:, k].max() <= 0:
            continue
        ax.barh(y, vals[:, k], 0.66, left=left, color=C[k], label=lab, edgecolor="white", lw=0.8)
        left += vals[:, k]
    for yi, b in zip(y, left):
        ax.text(b + 0.4, yi, f"{b:.1f}", va="center", fontsize=6.5, color=INK)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=6.5)
    ax.set_xlabel("Power per terminal (W)"); ax.set_xlim(0, left.max() * 1.12)
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=2, fontsize=6.2, loc="upper center", bbox_to_anchor=(0.42, -0.17))
    fig.tight_layout(); save(fig, "f6_breakdown_col")
    update_json("energy", {"breakdown_10km": out})


def tab4_params():
    hw, lk = en.HWParams(), en.LinkParams()

    def fmt(v):
        if isinstance(v, float):
            return f"{v:.3g}".replace("e-", "e$-$") if abs(v) < 1e-3 or abs(v) >= 1e5 else f"{v:g}"
        return str(v).replace("_", r"\_")
    rows = [[r"\texttt{" + f.name.replace("_", r"\_") + "}", fmt(getattr(obj, f.name))]
            for obj in (hw, lk) for f in fields(obj)]
    table("tA_params", ["Code name", "Default"], rows, colspec="lr")


if __name__ == "__main__":
    fig6_breakdown()
    tab4_params()
