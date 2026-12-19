"""Section VI-C of the paper: fixed links on real south-pole terrain (LOLA
LDEM_85S_20M). Site selection, site-to-site diffraction losses with 20 m and
50 m masts, random-pair line-of-sight statistics, and the energy-optimal
architecture on every site pair with diffraction loss up to 10 dB.

Outputs
  Fig. 12(a)  output/figures/f12_dem.pdf
  output/tables/t12_sites.tex, t12_links.tex   (supplementary data tables)
  results/southpole.json                       (read by sec6_fig_terrain_map.py)

Needs the elevation model as a NumPy array (see prepare_dem.py); its path is
taken from LUNARLINK_DEM (default data/ldem_20m_raw.npy). Run time: ~15 min.

Usage: python scripts/sec6_southpole.py
"""
import json
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe

from style import C, ARCH_SHORT, RES, DEM_NPY, save, table
from lunarlink.lola import PolarDEM
from lunarlink import terrain as tr, energy as en
from lunarlink.constants import F_C

HALO = [pe.withStroke(linewidth=2.2, foreground="black")]
DEM = PolarDEM.load(str(DEM_NPY))
CRATERS = [("Shackleton", -89.67, 129.8, 21), ("de Gerlache", -88.5, -87.1, 32),
           ("Shoemaker", -88.1, 44.9, 51), ("Haworth", -87.4, -5.0, 51),
           ("Faustini", -87.3, 77.0, 39), ("Sverdrup", -88.5, -152.0, 33)]
OUT = {}


def link_eval(p1, p2, h):
    dist, gr = DEM.profile(p1, p2, step=10.0)
    loss, nu, ok = tr.deygout_loss_db(dist, gr, h, h, F_C)
    return dist[-1], loss, nu, ok


def label_site(x, y):
    best = None
    for name, lat, lon, D in CRATERS:
        cx, cy = PolarDEM.ll_to_xy(lat, lon)
        d = np.hypot(x - cx, y - cy)
        dr = abs(d - 0.5 * D * 1e3)          # distance from the rim
        if dr < 3e3 and (best is None or dr < best[1]):
            best = (name, dr)
    return f"{best[0]} rim" if best else "massif, ridge or plain"


def sites_and_links():
    sites = DEM.peaks(radius_m=45e3, window_m=3e3, min_sep_m=6e3, k=14)
    rows, S = [], []
    for k, (x, y, h) in enumerate(sites):
        lat, lon = PolarDEM.xy_to_ll(x, y)
        S.append(dict(id=f"S{k+1}", x=x, y=y, h=h, lat=lat, lon=lon, note=label_site(x, y)))
        rows.append([f"S{k+1}", f"{lat:.2f}", f"{lon:.1f}", f"{h:.0f}", f"{np.hypot(x, y)/1e3:.1f}",
                     label_site(x, y)])
    table("t12_sites", ["Site", r"Lat ($^\circ$)", r"Lon ($^\circ$)", "Height (m)", "From pole (km)", "Note"],
          rows, colspec="lrrrrl")
    links = []
    for i in range(len(S)):
        for j in range(i + 1, len(S)):
            d = np.hypot(S[i]["x"] - S[j]["x"], S[i]["y"] - S[j]["y"])
            if d > 60e3:
                continue
            res = {}
            for h in (20, 50):
                _, loss, nu, ok = link_eval((S[i]["x"], S[i]["y"]), (S[j]["x"], S[j]["y"]), h)
                res[h] = (float(loss), bool(ok))
            links.append(dict(a=i, b=j, d=float(d), loss20=res[20][0], clear20=res[20][1],
                              loss50=res[50][0], clear50=res[50][1]))
    OUT["sites"] = S
    OUT["links"] = links
    return S, links


def f_dem(S, links):
    half = 50e3
    dec = 2
    r0, r1 = int(DEM.c - half / DEM.px), int(DEM.c + half / DEM.px)
    sub = np.asarray(DEM.z[r0:r1:dec, r0:r1:dec])
    ls = LightSource(azdeg=315, altdeg=35)
    hs = ls.hillshade(sub, vert_exag=2, dx=DEM.px * dec, dy=DEM.px * dec)
    fig, ax = plt.subplots(figsize=(4.3, 3.85))
    ext = [-half / 1e3, half / 1e3, -half / 1e3, half / 1e3]
    ax.imshow(hs, cmap="gray", extent=ext, origin="upper", alpha=1.0)
    im = ax.imshow(sub, cmap="cividis", extent=ext, origin="upper", alpha=0.45)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label("Elevation (m)")
    for L in links:
        a, b = S[L["a"]], S[L["b"]]
        if L["clear20"]:
            st = dict(color=C[2], lw=1.4, ls="-")
        elif L["loss20"] <= 10:
            st = dict(color=C[3], lw=1.0, ls="--")
        else:
            continue
        ax.plot([a["x"] / 1e3, b["x"] / 1e3], [a["y"] / 1e3, b["y"] / 1e3], zorder=3, **st)
    for s in S:
        ax.plot(s["x"] / 1e3, s["y"] / 1e3, "o", ms=5, mfc=C[1], mec="white", mew=0.8, zorder=4)
        ax.annotate(s["id"], (s["x"] / 1e3, s["y"] / 1e3), xytext=(3, 3), textcoords="offset points",
                    fontsize=7.5, color="white", fontweight="bold", zorder=5, path_effects=HALO)
    for name, lat, lon, D in CRATERS:
        x, y = PolarDEM.ll_to_xy(lat, lon)
        if abs(x) < half and abs(y) < half:
            ax.text(x / 1e3, y / 1e3, name, fontsize=7.5, color="#ffd27a", ha="center", va="center",
                    style="italic", path_effects=HALO, zorder=5)
    ax.plot(0, 0, "+", color="white", ms=8)
    ax.set_xlabel("x (km, polar stereographic)"); ax.set_ylabel("y (km)"); ax.grid(False)
    h = [Line2D([], [], color=C[2], lw=1.4, label="20 m masts: 0.6 Fresnel clear"),
         Line2D([], [], color=C[3], lw=1.0, ls="--", label="20 m masts: diffraction ≤ 10 dB"),
         Line2D([], [], marker="o", ls="", mfc=C[1], mec="white", label="selected high sites")]
    ax.legend(handles=h, loc="lower left", fontsize=7, frameon=True, framealpha=0.85)
    fig.tight_layout(); save(fig, "f12_dem")


def random_pairs():
    rng = np.random.default_rng(5)
    dists = np.array([1, 2, 3, 5, 7.5, 10, 15, 20, 30]) * 1e3
    masts = (2, 10, 20, 50)
    out = {str(h): [] for h in masts}
    losses20 = []
    for d in dists:
        P = []
        for _ in range(200):
            rr = 40e3 * np.sqrt(rng.random()); th = rng.random() * 2 * np.pi
            cx, cy = rr * np.sin(th), rr * np.cos(th)
            a = rng.random() * 2 * np.pi
            P.append(((cx - d / 2 * np.sin(a), cy - d / 2 * np.cos(a)),
                      (cx + d / 2 * np.sin(a), cy + d / 2 * np.cos(a))))
        for h in masts:
            ok_n = 0
            for p1, p2 in P:
                dist, gr = DEM.profile(p1, p2, step=10.0)
                loss, nu, ok = tr.deygout_loss_db(dist, gr, h, h, F_C)
                ok_n += ok
                if h == 20:
                    losses20.append((d, loss))
            out[str(h)].append(ok_n / len(P))
        print("  random pairs", d / 1e3, {h: round(out[str(h)][-1], 2) for h in masts}, flush=True)
    OUT["random"] = dict(dists=dists.tolist(), p_clear=out, losses20=losses20)
    return dists, out, np.array(losses20)



def link_table(S, links):
    """Energy-optimal architecture and terminal power (W) on every site pair with
    diffraction loss up to 10 dB (20 m masts); the loss is added to the fade margin."""
    hw = en.HWParams()
    rows = []
    feas = sorted([L for L in links if L["loss20"] <= 10], key=lambda L: L["d"])
    for L in feas:
        out = []
        for R in (1e9, 2e9, 3e9):
            lk = replace(en.LinkParams(), distance_m=L["d"], fade_margin_db=3 + L["loss20"])
            w, res = en.best_architecture(R, lk, hw)
            out.append(f"{ARCH_SHORT[w]} ({res[w]['P_term']:.1f})" if w else "--")
        L["best"] = out
        rows.append([f"{S[L['a']]['id']}--{S[L['b']]['id']}", f"{L['d']/1e3:.1f}",
                     "clear" if L["clear20"] else f"{L['loss20']:.1f}",
                     "clear" if L["clear50"] else f"{L['loss50']:.1f}"] + out)
    table("t12_links", ["Link", "km", "20 m: loss", "50 m: loss", "1 Gbit/s", "2 Gbit/s", "3 Gbit/s"], rows,
          colspec="lrrrlll")
    OUT["n_links_total"] = len(links)
    OUT["n_clear20"] = int(sum(L["clear20"] for L in links))
    OUT["n_clear50"] = int(sum(L["clear50"] for L in links))
    OUT["n_le10_20"] = len(feas)


if __name__ == "__main__":
    S, links = sites_and_links(); print("sites/links done", flush=True)
    f_dem(S, links)
    link_table(S, links)
    random_pairs()
    (RES / "southpole.json").write_text(json.dumps(OUT, indent=1, default=float))
    print(json.dumps({k: v for k, v in OUT.items() if k not in ("sites", "links", "random")}, indent=1, default=float))
