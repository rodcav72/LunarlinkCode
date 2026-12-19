"""Section V-A, Fig. 7: steady-state MER of a two-stream LoS-MIMO link versus the
normalized oscillator linewidth. Reads results/mimo_pn.json (sec5_sim_mimo_pn.py).

Usage: python scripts/sec5_fig_mimo_pn.py
"""
import json
import matplotlib.pyplot as plt

from style import C, LS, MK, WC, RES, save

d = json.loads((RES / "mimo_pn.json").read_text())
fig, ax = plt.subplots(figsize=(WC, 2.5))
for i, (k, v) in enumerate(d.items()):
    ax.semilogx(v["linewidth_T"], v["mer"], color=C[i], ls=LS[i], marker=MK[i], ms=3.5, label=k)
ax.set_xlabel(r"Linewidth $\times$ symbol period, $\Delta\nu T$")
ax.set_ylabel("Steady-state MER (dB)"); ax.set_ylim(10, 45); ax.legend(fontsize=6.2, loc="lower left")
fig.tight_layout(); save(fig, "f9_mimo_pn_col")
