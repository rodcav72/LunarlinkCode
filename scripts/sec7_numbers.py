"""Numbers quoted in Section VII (Discussion) of the paper, computed with the
energy model (no figure). Writes results/sec7.json and prints it.

  - SISO limit versus phase-noise floor (where the floor becomes binding)
  - antenna XPD at which LoS-MIMO 2x2 disappears from the decision map
  - architecture boundaries versus additional path loss (Step 4)
  - worked example: 3 Gbit/s over 12 km with 250, 500 and 125 MHz
  - indicative terminal masses (Section VII-B) and their components; reflector mass
    versus dish diameter (0.59-2.4 m)
  - largest distance at which an orthogonal 4x4 array fits in a 20 m span

Usage: python scripts/sec7_numbers.py      (about 5 min)
"""
import json
from dataclasses import replace

import numpy as np

from style import RES
from lunarlink import energy as en, costbenefit as cb, losmimo as lm

L0, H0 = en.LinkParams(), en.HWParams()


def last_win(arch, grid, link=L0, hw=H0):
    w = [en.best_architecture(R, link, hw)[0] for R in grid]
    idx = [i for i, a in enumerate(w) if a == arch]
    return round(grid[idx[-1]] / 1e9, 2) if idx else None


def transitions(link=L0, hw=H0, grid=np.arange(0.05, 8.0001, 0.05) * 1e9):
    w = [en.best_architecture(R, link, hw)[0] for R in grid]
    return [(round(grid[i] / 1e9, 2), w[i]) for i in range(len(grid)) if i == 0 or w[i] != w[i - 1]]


def main():
    T = {}
    g = np.arange(1.5, 2.1, 0.01) * 1e9
    T["SISO_last_rate_vs_pn_floor_gbps"] = {f"{pn}": last_win("SISO", g, hw=replace(H0, snr_pn_db=pn))
                                            for pn in (34, 35, 36, 37, 38, 40)}
    r = en.evaluate("SISO", 2e9, L0, H0)
    T["SISO_2G_required_vs_floor_dB"] = dict(required=round(r["g_req_db"], 2), floor=round(r["floor_db"], 2))
    g = np.arange(3.0, 4.5, 0.01) * 1e9
    T["MIMO2_winning_points_vs_xpd"] = {
        f"{x:g}": sum(en.best_architecture(R, L0, replace(H0, xpd_db=x))[0] == "MIMO2" for R in g)
        for x in np.arange(35, 40.01, 0.5)}
    T["transitions_vs_extra_loss_dB"] = {
        f"{xl}": transitions(link=replace(L0, misc_loss_db=L0.misc_loss_db + xl)) for xl in (0, 3, 6, 10, 15, 20)}
    ex = {}
    for bw in (250e6, 500e6, 125e6):
        L = replace(L0, distance_m=12e3, bw_hz=bw)
        w, res = en.best_architecture(3e9, L, H0)
        ex[f"{bw/1e6:g}MHz"] = dict(arch=w, P_term=round(res[w]["P_term"], 2),
                                     boom_m=round(res[w].get("spacing", 0.0) * (en.ARCH[w]["nsp"] - 1), 2))
    ex["saving_500_vs_250_pct"] = round(100 * (1 - ex["500MHz"]["P_term"] / ex["250MHz"]["P_term"]), 1)
    T["example_3G_12km"] = ex
    T["masses_kg"] = {}
    for a, R in [("SISO", 0.05e9), ("DP", 2.05e9), ("MIMO2", 3.3e9), ("DPMIMO2", 3.95e9), ("MIMO4", 6.45e9)]:
        m = cb.mass_kg(a, L0, P_avg=en.evaluate(a, R, L0, H0)["P_term"])
        T["masses_kg"][f"{a}_{R/1e9:g}G"] = {k: round(float(v), 1) for k, v in m.items()}
    from lunarlink.constants import dish_gain_dbi
    T["reflector_mass_by_dish_m"] = {}
    for D in (0.59, 0.9, 1.2, 2.4):
        L = replace(L0, distance_m=40e3, g_ant_dbi=dish_gain_dbi(D))
        m = cb.mass_kg("SISO", L, P_avg=en.evaluate("SISO", 1.5e9, L, H0)["P_term"])
        T["reflector_mass_by_dish_m"][f"{D:g}"] = dict(reflector=round(float(m["antenna"]), 2),
                                                        SISO_terminal_40km=round(float(m["total"]), 1))
    T["mimo4_orthogonal_20m_span_up_to_km"] = max(
        d / 1e3 for d in np.arange(1e3, 40e3, 0.1e3) if 3 * lm.optimal_spacing(d, 4) <= 20.0)
    (RES / "sec7.json").write_text(json.dumps(T, indent=1, default=float))
    print(json.dumps(T, indent=1, default=float))


if __name__ == "__main__":
    main()
