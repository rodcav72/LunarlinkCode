"""Numbers quoted in Section VI-A and Table 3 of the paper, computed with the
energy model (no figure). Writes results/table3.json and prints a summary.

  - architecture boundaries at the reference scenario (0.05 Gbit/s steps)
  - energy per bit at each architecture's maximum rate; power of the next architecture
    at the same rate near each boundary (exact limit and 0.05 Gbit/s grid)
  - Table 3: power range per row (rates of the row, distances 5-20 km),
    mass per terminal at the row's lower and upper rate (10 km)
  - Table 3 modifiers: XPD 35/40 dB, 40 km hops with 0.59-2.4 m dishes, 30 dB phase-noise floor,
    extra-loss margin of SISO at 2 Gbit/s and DP at 3 Gbit/s,
    4x4 range, 4x4/SISO power ratio at 10% duty cycle

Usage: python scripts/sec6_numbers.py      (about 10 min)
"""
import json
from dataclasses import replace

import numpy as np

from style import RES
from lunarlink import energy as en, costbenefit as cb
from lunarlink.constants import dish_gain_dbi

L0, H0 = en.LinkParams(), en.HWParams()
ORDER = ["SISO", "DP", "MIMO2", "DPMIMO2", "MIMO4"]
GRID = np.round(np.arange(0.05, 9.0001, 0.05), 2) * 1e9


def winners(link=L0, hw=H0, grid=GRID):
    return [en.best_architecture(R, link, hw)[0] for R in grid]


def limits(link=L0, hw=H0, grid=GRID):
    """Last rate (Gbit/s) at which each architecture wins; None = never."""
    w = winners(link, hw, grid)
    out = {a: None for a in ORDER}
    for R, a in zip(grid, w):
        if a:
            out[a] = round(R / 1e9, 2)
    return out


def max_feasible(arch, link=L0, hw=H0, lo=0.05e9, hi=12e9):
    """Maximum feasible rate (Gbit/s, bisection to 1 Mbit/s)."""
    if not en.evaluate(arch, lo, link, hw)["feasible"]:
        return None
    while hi - lo > 1e6:
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if en.evaluate(arch, m, link, hw)["feasible"] else (lo, m)
    return lo / 1e9


def extra_loss_margin_db(arch, R, link=L0, hw=H0):
    """Largest extra path loss (0.1 dB steps) that keeps arch feasible at rate R."""
    x = 0.0
    while en.evaluate(arch, R, replace(link, misc_loss_db=link.misc_loss_db + x + 0.1), hw)["feasible"]:
        x += 0.1
        if x > 60:
            break
    return round(x, 1)


def main():
    T = {}
    lim = limits()
    T["boundaries_gbps"] = lim
    mf = {a: max_feasible(a) for a in ORDER}
    T["max_feasible_gbps"] = {a: round(v, 3) for a, v in mf.items()}
    # energy per bit at the maximum feasible rate of each architecture
    # (exact limit, and last point of the 0.05 Gbit/s grid, which is the convention of Fig. 8 and Table 3)
    T["ebit_at_limit_nJ"] = {a: round(1e9 * en.evaluate(a, mf[a] * 1e9, L0, H0)["ebit"], 1) for a in ORDER}
    T["ebit_at_grid_limit_nJ"] = {a: round(1e9 * en.evaluate(a, lim[a] * 1e9, L0, H0)["ebit"], 1) for a in ORDER}
    # power of the next architecture at the same rate, just below each boundary
    jumps = {}
    seq = [a for a in ORDER if lim[a]]
    for a, b in zip(seq, seq[1:]):
        R = mf[a] * 1e9
        Pa = en.evaluate(a, R, L0, H0)["P_term"]
        Pb = en.evaluate(b, R, L0, H0)["P_term"]
        jumps[f"{a}->{b}"] = dict(rate_gbps=round(R / 1e9, 3), P_a=round(Pa, 2), P_b=round(Pb, 2),
                                  pct=round(100 * (Pb / Pa - 1), 1))
    T["jumps"] = jumps
    # same comparison at the last grid point of each architecture (0.05 Gbit/s grid)
    T["jumps_grid"] = {}
    for a, b in zip(seq, seq[1:]):
        Pa = en.evaluate(a, lim[a] * 1e9, L0, H0)["P_term"]
        Pb = en.evaluate(b, lim[a] * 1e9, L0, H0)["P_term"]
        T["jumps_grid"][f"{a}->{b}"] = dict(rate_gbps=lim[a], P_a=round(Pa, 2), P_b=round(Pb, 2),
                                            pct=round(100 * (Pb / Pa - 1), 1))

    # Table 3, power and mass columns
    lo_edge = {"SISO": 0.05}
    for a, b in zip(seq, seq[1:]):
        lo_edge[b] = lim[a] + 0.05
    rows = {}
    for a in seq:
        lo, hi = lo_edge[a], lim[a]
        P = []
        for d in np.arange(5e3, 20.0001e3, 0.25e3):
            L = replace(L0, distance_m=d)
            for R in np.arange(lo, hi + 1e-9, 0.01) * 1e9:
                r = en.evaluate(a, R, L, H0)
                if r["feasible"]:
                    P.append(r["P_term"])
        mass = [cb.mass_kg(a, L0, P_avg=en.evaluate(a, R * 1e9, L0, H0)["P_term"])["total"] for R in (lo, hi)]
        rows[a] = dict(rate_gbps=[round(lo, 2), hi], spectral_eff=[round(lo / 0.25, 1), round(hi / 0.25, 1)],
                       P_term_W=[round(min(P), 1), round(max(P), 1)], mass_kg=[round(m, 1) for m in mass])
    T["table3_rows"] = rows

    # Table 3, modifiers
    T["xpd35_limits"] = limits(hw=replace(H0, xpd_db=35.0))
    T["xpd40_limits"] = limits(hw=replace(H0, xpd_db=40.0))
    T["DP_max_xpd35_gbps"] = round(max_feasible("DP", hw=replace(H0, xpd_db=35.0)), 3)
    T["DP_max_xpd40_gbps"] = round(max_feasible("DP", hw=replace(H0, xpd_db=40.0)), 3)
    L40 = replace(L0, distance_m=40e3)
    T["limits_40km_by_dish_m"] = {f"{D:g}": limits(link=replace(L40, g_ant_dbi=dish_gain_dbi(D)))
                                  for D in (0.59, 0.9, 1.2, 2.4)}
    T["max_feasible_40km_gbps"] = {a: (round(v, 3) if (v := max_feasible(a, link=L40)) else None) for a in ORDER}
    T["pn30_limits"] = limits(hw=replace(H0, snr_pn_db=30.0))
    T["margin_SISO_2G_dB"] = extra_loss_margin_db("SISO", 2e9)
    T["margin_DP_2G_dB"] = extra_loss_margin_db("DP", 2e9)
    from lunarlink.losmimo import optimal_spacing
    T["mimo4_orthogonal_span_le_20m_up_to_km"] = max(
        d / 1e3 for d in np.arange(1e3, 40e3, 0.1e3) if 3 * optimal_spacing(d, 4) <= 20.0)
    T["mimo4_max_distance_km"] = {}
    for R in (rows["MIMO4"]["rate_gbps"][0], 7.0, rows["MIMO4"]["rate_gbps"][1]):
        ok = [d for d in np.arange(5e3, 80.0001e3, 0.5e3)
              if en.evaluate("MIMO4", R * 1e9, replace(L0, distance_m=d), H0)["feasible"]]
        T["mimo4_max_distance_km"][f"{R:g}G"] = ok[-1] / 1e3 if ok else None
    # Section VI-B and VII-A (Step 5): same rate (2 Gbit/s), full night, continuous vs 10% duty cycle
    T["ratio_4x4_to_SISO_2G_full_night"] = {}
    for duty in (1.0, 0.1):
        h = replace(H0, duty=duty, f_night=1.0)
        T["ratio_4x4_to_SISO_2G_full_night"][f"duty{duty:g}"] = round(
            en.evaluate("MIMO4", 2e9, L0, h)["P_term"] / en.evaluate("SISO", 2e9, L0, h)["P_term"], 2)
    (RES / "table3.json").write_text(json.dumps(T, indent=1, default=float))
    print(json.dumps(T, indent=1, default=float))


if __name__ == "__main__":
    main()
