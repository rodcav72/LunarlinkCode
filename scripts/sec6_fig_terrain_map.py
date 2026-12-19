"""Section VI-C, Fig. 12(b): energy-optimal architecture on the south-pole site
pairs with diffraction loss up to 10 dB (20 m masts), at 1, 2 and 3 Gbit/s,
over the smooth-sphere decision map. Reads results/southpole.json
(sec6_southpole.py); prints the number of cases in which the terrain choice
matches the smooth-sphere choice.

Usage: python scripts/sec6_fig_terrain_map.py
"""
import json
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, to_rgb
from matplotlib.lines import Line2D

from style import INK, ARCH_COL, ARCH_SHORT, RES, save, update_json
from lunarlink import energy as E, geometry as geo
from lunarlink.energy import LinkParams

# Printed size: 0.42 textwidth (211.7 pt) beside Fig. 12(a), with the same height (about 225 pt)
FIG_W, FIG_H = 2.98, 3.23
LEG_TOP = 0.80   # fraction of the height left to the axes below the legend
H = E.HWParams()
sp = json.loads((RES / "southpole.json").read_text())
archs = ["SISO", "DP", "MIMO2", "DPMIMO2", "MIMO4"]

# smooth-sphere background map
d = np.linspace(4e3, 60e3, 57); r = np.linspace(0.4e9, 4.6e9, 43)
W = np.full((len(r), len(d)), -1)
for j, dd in enumerate(d):
    L = replace(LinkParams(), distance_m=dd)
    for i, R in enumerate(r):
        w, _ = E.best_architecture(R, L, H); W[i, j] = archs.index(w) if w else -1
light = lambda c: tuple(0.68 + 0.32 * np.array(to_rgb(c)))
cmap = ListedColormap(["#f0f0f0"] + [light(ARCH_COL[a]) for a in archs])
fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
ax.pcolormesh(d / 1e3, r / 1e9, W + 1, cmap=cmap, vmin=-0.5, vmax=len(archs) + 0.5, shading="nearest", rasterized=True)

# terrain links: diffraction loss added to the fade margin
links = [l for l in sp["links"] if l["loss20"] <= 10]
n = m = 0; mismatch = []
for R in (1, 2, 3):
    for l in links:
        lt = replace(LinkParams(), distance_m=l["d"], fade_margin_db=3 + l["loss20"])
        wt, _ = E.best_architecture(R * 1e9, lt, H)
        ws, _ = E.best_architecture(R * 1e9, replace(LinkParams(), distance_m=l["d"]), H)
        n += 1; m += (wt == ws)
        lossy = l["loss20"] > 0
        ax.scatter(l["d"] / 1e3, R, s=22 if not lossy else 30, marker="o" if not lossy else "D",
                   facecolor=ARCH_COL[wt], edgecolor="k" if lossy else "white",
                   linewidth=0.9 if lossy else 0.4, zorder=4 if lossy else 3)
        if wt != ws:
            ax.scatter(l["d"] / 1e3, R, s=110, facecolor="none", edgecolor="k", linewidth=0.8, zorder=2)
            mismatch.append(dict(a=l["a"], b=l["b"], d_km=l["d"] / 1e3, loss20=l["loss20"], rate=R,
                                 terrain=wt, smooth=ws))
for hh, ls in ((20, "--"), (50, ":")):
    x = geo.max_los(hh, hh) / 1e3; ax.axvline(x, color=INK, lw=0.9, ls=ls)
    ax.text(x - 0.4, 4.45, f"{hh} m horizon", fontsize=6.5, va="top", ha="right", rotation=90)
ax.set_xlabel("Link distance (km)"); ax.set_ylabel("Net rate (Gbit/s)"); ax.set_xlim(4, 60); ax.set_ylim(0.4, 4.6)
h = [Line2D([], [], ls="", marker="s", ms=6, color=ARCH_COL[a], label=ARCH_SHORT[a]) for a in archs[:4]]
h += [Line2D([], [], ls="", marker="o", ms=4, mfc="#999", mec="white", label="clear path"),
      Line2D([], [], ls="", marker="D", ms=4, mfc="#999", mec="k", label="diffraction 1-10 dB")]
h += [Line2D([], [], ls="", marker="o", ms=7, mfc="none", mec="k", label="choice differs from smooth sphere")]
fig.legend(handles=h, loc="upper center", ncol=2, fontsize=7, frameon=False, bbox_to_anchor=(0.55, 1.0),
           columnspacing=1.0, handletextpad=0.3, labelspacing=0.35)
fig.tight_layout(rect=(0, 0, 1, LEG_TOP)); save(fig, "f12_terrain_map")
print("terrain choice = smooth-sphere choice in", m, "of", n, "cases")
update_json("southpole_match", dict(n_cases=n, n_match=m, mismatches=mismatch))
