"""Decision maps and non-energy criteria (mass, complexity)."""
from dataclasses import replace
import numpy as np
from .energy import evaluate, ARCH, LinkParams, HWParams
from .constants import dish_diameter

ARCHS = ("SISO", "DP", "MIMO2", "MIMO4", "DPMIMO2")


def decision_map(xvals, yvals, setter, archs=ARCHS, hw=None, link0=None):
    """Winner index over a grid. setter(link, hw, x, y) -> (link, hw, rate)."""
    hw0 = hw or HWParams()
    link0 = link0 or LinkParams()
    W = np.full((len(yvals), len(xvals)), -1)
    P = np.full((len(yvals), len(xvals), len(archs)), np.inf)
    for i, y in enumerate(yvals):
        for j, x in enumerate(xvals):
            link, h, rate = setter(link0, hw0, x, y)
            for k, a in enumerate(archs):
                r = evaluate(a, rate, link, h)
                if r["feasible"]:
                    P[i, j, k] = r["P"]
            if np.isfinite(P[i, j]).any():
                W[i, j] = int(np.argmin(P[i, j]))
    return W, P


def mass_kg(arch, link=None, rho_dish=4.0, m_chain=1.2, m_encl=2.0,
            m_bb=2.5, truss_kg_m=1.5, kg_per_w=0.4, P_avg=None):
    """Indicative terminal mass: antennas + array structure + electronics +
    power system (solar + night storage) proportional to average power."""
    link = link or LinkParams()
    a = ARCH[arch]
    D = dish_diameter(link.g_ant_dbi, link.f_hz)
    n_ant = a["nsp"]
    if link.aperture == "total" and a["nsp"] > 1:
        D = D / np.sqrt(a["nsp"])
    m_ant = n_ant * rho_dish * np.pi * D ** 2 / 4 * (1.3 if a["npol"] == 2 else 1.0)
    span = 0.0
    if a["nsp"] > 1:
        from .losmimo import optimal_spacing
        span = min(optimal_spacing(link.distance_m, a["nsp"], link.f_hz) * (a["nsp"] - 1),
                   link.max_array_m)
    m_struct = truss_kg_m * span
    m_el = a["chains"] * m_chain + a["enclosures"] * m_encl + m_bb
    m_pow = kg_per_w * (P_avg if P_avg is not None else 0.0)
    return dict(antenna=m_ant, structure=m_struct, electronics=m_el, power=m_pow,
                total=m_ant + m_struct + m_el + m_pow)
