"""Section VI-A/B (energy per bit, decision maps, sensitivity) of the paper.

Outputs
  Fig. 8   output/figures/f13_ebit.pdf           link energy per bit, 10 km and 40 km
  Fig. 9   output/figures/f13_map_dist_gain.pdf  decision maps vs distance, and vs dish size (0.59-2.4 m) at 40 km
  Fig. 10  output/figures/f13_map_bw.pdf         decision maps vs bandwidth (XPD 30 and 35 dB)
  Fig. 11  output/figures/f13_sens.pdf           boundaries vs phase noise, XPD, coding gap
  (supplementary, not in the paper) output/figures/f13_map_aperture.pdf
           equal-total-aperture maps behind the last paragraph of Section VI-A
  results/decision.json

Usage: python scripts/sec6_decision.py [fig8 fig9_10 fig11]   (no argument: all)
"""
import sys
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from style import C, LS, INK, W1, ARCH_COL, ARCH_LAB, gticks, save, update_json
from lunarlink.constants import G_ANT_DBI, dish_diameter, dish_gain_dbi
from lunarlink import energy as en, geometry as geo, costbenefit as cb

RESULTS = {}

def _setter_rate_dist(link, hw, x, y):
    return replace(link, distance_m=x), hw, y



def _setter_rate_gain(link, hw, x, y):
    return replace(link, g_ant_dbi=dish_gain_dbi(x)), hw, y



def _setter_rate_bw(link, hw, x, y):
    return replace(link, bw_hz=x), hw, y



def _map(ax, xv, yv, W, archs, xlabel, ylabel, logx=True, labels=True, label_min=60):
    cols = [ARCH_COL[a] for a in archs]
    cmap = ListedColormap(["#f0f0f0"] + cols)
    ax.pcolormesh(xv, yv, W + 1, cmap=cmap, vmin=-0.5, vmax=len(archs) + 0.5, shading="nearest", edgecolors="face", linewidth=0, rasterized=True)
    if logx:
        ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.grid(False)
    gticks(ax)
    if labels:
        for k, a in enumerate(archs):
            m = W == k
            if m.sum() > label_min:
                ii, jj = np.nonzero(m)
                xi = np.exp(np.mean(np.log(xv[jj]))) if logx else np.mean(xv[jj])
                yi = np.exp(np.mean(np.log(yv[ii])))
                ax.text(xi, yi, ARCH_LAB[a].replace(" LoS-MIMO", "\nLoS-MIMO"), ha="center",
                        va="center", fontsize=6.5, color="white",
                        fontweight="bold")



def _legend(fig, archs, extra_none=True):
    h = [Patch(color=ARCH_COL[a], label=ARCH_LAB[a]) for a in archs]
    if extra_none:
        h.append(Patch(color="#f0f0f0", label="none feasible"))
    fig.legend(handles=h, loc="lower center", ncol=len(h), fontsize=6.5, bbox_to_anchor=(0.5, -0.02))



def f_maps():
    archs = cb.ARCHS
    rates = np.logspace(np.log10(0.2e9), np.log10(8e9), 46)
    dists = np.logspace(np.log10(0.5e3), np.log10(80e3), 46)
    diam = np.logspace(np.log10(0.59), np.log10(2.4), 46)    # reference dish and larger
    bws = np.logspace(np.log10(25e6), np.log10(1e9), 46)
    out = {}
    fig, ax = plt.subplots(1, 2, figsize=(W1, 2.9))
    W, P = cb.decision_map(dists, rates, _setter_rate_dist, archs)
    _map(ax[0], dists / 1e3, rates / 1e9, W, archs, "Distance (km)", "Net rate (Gbit/s)")
    for hh, ls in ((20, "--"), (50, ":")):
        ax[0].axvline(geo.max_los(hh, hh) / 1e3, color=INK, lw=0.8, ls=ls)
        ax[0].text(geo.max_los(hh, hh) / 1e3 * 0.93, 0.24, f"horizon, {hh} m masts",
                   fontsize=5.5, color="white", rotation=90, ha="right", va="bottom")
    ax[0].set_title("(a) 42.5 dBi per element, 250 MHz", loc="left")
    out["rate_dist"] = dict(W=W.tolist())
    # (b) larger dishes on a 40 km hop, starting from the reference dish
    W2_, P2 = cb.decision_map(diam, rates, _setter_rate_gain, archs,
                              link0=replace(en.LinkParams(), distance_m=40e3))
    _map(ax[1], diam, rates / 1e9, W2_, archs, "Dish diameter per element (m)", "Net rate (Gbit/s)")
    ax[1].set_xticks([0.6, 0.9, 1.2, 1.8, 2.4]); ax[1].set_xticklabels(["0.6", "0.9", "1.2", "1.8", "2.4"])
    ax[1].xaxis.set_minor_formatter(plt.NullFormatter())
    ax[1].axvline(0.9, color=INK, lw=0.8, ls="--")
    ax[1].text(0.9 * 0.97, 0.24, "0.9 m", fontsize=5.5, color="white", rotation=90, ha="right", va="bottom")
    ax[1].set_title("(b) 40 km, 250 MHz", loc="left")
    _legend(fig, archs); fig.tight_layout(rect=(0, 0.07, 1, 1)); save(fig, "f13_map_dist_gain")

    fig, ax = plt.subplots(1, 2, figsize=(W1, 2.9))
    W3, P3 = cb.decision_map(bws, rates, _setter_rate_bw, archs)
    _map(ax[0], bws / 1e6, rates / 1e9, W3, archs, "Channel bandwidth (MHz)", "Net rate (Gbit/s)", label_min=500)
    ax[0].set_title("(a) 10 km, 42.5 dBi", loc="left")
    W4, P4 = cb.decision_map(bws, rates, _setter_rate_bw, archs, hw=replace(en.HWParams(), xpd_db=35.0))
    _map(ax[1], bws / 1e6, rates / 1e9, W4, archs, "Channel bandwidth (MHz)", "Net rate (Gbit/s)", label_min=500)
    ax[1].set_title("(b) same, antenna XPD 35 dB", loc="left")
    _legend(fig, archs); fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "f13_map_bw")

    # equal total aperture
    fig, ax = plt.subplots(1, 2, figsize=(W1, 2.9))
    lt = replace(en.LinkParams(), aperture="total")
    W5, _ = cb.decision_map(dists, rates, _setter_rate_dist, archs, link0=lt)
    _map(ax[0], dists / 1e3, rates / 1e9, W5, archs, "Distance (km)", "Net rate (Gbit/s)")
    ax[0].set_title("(a) equal total aperture, 250 MHz", loc="left")
    W6, _ = cb.decision_map(bws, rates, _setter_rate_bw, archs, link0=lt)
    _map(ax[1], bws / 1e6, rates / 1e9, W6, archs, "Channel bandwidth (MHz)", "Net rate (Gbit/s)", label_min=500)
    ax[1].set_title("(b) equal total aperture, 10 km", loc="left")
    _legend(fig, archs); fig.tight_layout(rect=(0, 0.07, 1, 1)); save(fig, "f13_map_aperture")
    RESULTS["maps"] = out



def f_ebit():
    link, hw = en.LinkParams(), en.HWParams()
    rates = np.logspace(np.log10(0.1e9), np.log10(6e9), 120)
    fig, ax = plt.subplots(1, 2, figsize=(W1, 2.6))
    for k, (lk, ttl) in enumerate([(link, "(a) 10 km, 42.5 dBi"),
                                   (replace(link, distance_m=40e3), "(b) 40 km, 42.5 dBi")]):
        for i, a in enumerate(("SISO", "DP", "MIMO2", "MIMO4", "DPMIMO2")):
            e = [en.evaluate(a, r, lk, hw) for r in rates]
            y = [1e9 * x["ebit"] if x["feasible"] else np.nan for x in e]
            ax[k].loglog(rates / 1e9, y, color=ARCH_COL[a], ls=LS[i % 6], label=ARCH_LAB[a])
        ax[k].set_xlabel("Net rate (Gbit/s)"); ax[k].set_ylabel("Link energy per bit (nJ/bit)")
        ax[k].set_title(ttl, loc="left"); gticks(ax[k])
    ax[0].legend(fontsize=6, loc="lower left")
    fig.tight_layout(); save(fig, "f13_ebit")



def f_sens():
    """Crossover-rate sensitivity to the decisive parameters."""
    link = en.LinkParams()
    rates = np.linspace(0.5e9, 12e9, 231)

    def boundaries(hw, lk=link, archs=cb.ARCHS):
        win = []
        for r in rates:
            w, _ = en.best_architecture(r, lk, hw, archs)
            win.append(w)
        # first rate at which SISO stops winning, DP stops winning, and max feasible
        def last(a):
            idx = [i for i, w in enumerate(win) if w == a]
            return rates[idx[-1]] / 1e9 if idx else np.nan
        feas = [i for i, w in enumerate(win) if w is not None]
        return last("SISO"), last("DP"), rates[feas[-1]] / 1e9 if feas else np.nan

    fig, ax = plt.subplots(1, 3, figsize=(W1, 2.3), sharey=True)
    xs = np.arange(30, 50.1, 1.0)
    b = np.array([boundaries(replace(en.HWParams(), snr_pn_db=x)) for x in xs])
    for i, lab in enumerate(("SISO limit", "Dual-pol limit", "max feasible")):
        ax[0].plot(xs, b[:, i], color=C[i], ls=LS[i], label=lab)
    ax[0].set_xlabel("Phase-noise floor (dB)"); ax[0].set_ylabel("Rate (Gbit/s)"); ax[0].legend(fontsize=6)
    xs2 = np.arange(20, 40.1, 1.0)
    b2 = np.array([boundaries(replace(en.HWParams(), xpd_db=x)) for x in xs2])
    for i in range(3):
        ax[1].plot(xs2, b2[:, i], color=C[i], ls=LS[i])
    ax[1].set_xlabel("Antenna XPD (dB)")
    xs3 = np.arange(1.0, 4.01, 0.25)
    b3 = np.array([boundaries(replace(en.HWParams(), gap_db=x)) for x in xs3])
    for i in range(3):
        ax[2].plot(xs3, b3[:, i], color=C[i], ls=LS[i])
    ax[2].set_xlabel("Coding gap (dB)")
    fig.tight_layout(); save(fig, "f13_sens")
    RESULTS["sens"] = dict(pn=dict(x=xs.tolist(), b=b.tolist()), xpd=dict(x=xs2.tolist(), b=b2.tolist()),
                           gap=dict(x=xs3.tolist(), b=b3.tolist()))



if __name__ == "__main__":
    jobs = {"fig8": f_ebit, "fig9_10": f_maps, "fig11": f_sens}
    for k, fn in jobs.items():
        if len(sys.argv) == 1 or k in sys.argv[1:]:
            print(k, flush=True)
            fn()
    update_json("decision", RESULTS)
