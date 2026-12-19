"""Section V-A: symbol-by-symbol simulation of a two-stream LoS-MIMO link with
independent oscillators (xpic_sim platform). Writes results/mimo_pn.json, which
sec5_fig_mimo_pn.py plots as Fig. 7.

The optimal LoS-MIMO 2x2 channel is represented by the dual-polarization
butterfly of xpic_sim with 0 dB coupling and cross phases of -pi/2
(H = [1 -j; -j 1]). Run time: about an hour on one core.

Usage: python scripts/sec5_sim_mimo_pn.py
"""
import json
import numpy as np

from style import RES
import xpic_sim.channel as chm
import xpic_sim.link as lk
from xpic_sim import LOConfig, LinkConfig, ReceiverConfig, simulate_link, evaluate


def coupling(self, n):
    k = np.exp(-1j * np.pi / 2) * np.ones(n)
    return k, k


chm.DualPolChannel.coupling = coupling
lk.DualPolChannel.coupling = coupling

BASE = dict(M=1024, n_sym=100_000, snr_dB=38, notch_dB=0.0, xpd_dB=0.0)
CONFS = [("Shared LO per terminal", dict(), False),
         ("Independent LOs, per-output PLL only", dict(tx_shared=False, rx_shared=False), False),
         ("Independent LOs + cross-phase loop", dict(tx_shared=False, rx_shared=False), True)]


def run_best(lw, lod, xph, seeds=(1, 2), kps=(0.03, 0.06, 0.12), xks=(0.01, 0.03, 0.1)):
    """Best steady-state MER over the loop gains, averaged over seeds."""
    best = None
    for kp in kps:
        for xk in (xks if xph else (0.0,)):
            mers = []
            for sd in seeds:
                cfg = LinkConfig(lo=LOConfig(lw, **lod), seed=sd, **BASE)
                rx = ReceiverConfig(M=cfg.M, n_taps=11, n_train=30000, mu_train=5e-3,
                                    mu_dd=1e-4, pll_kp=kp, pll_ki=0.0,
                                    cross_phase_loop=xph, xph_kp=xk, xph_ki=0.0)
                out = simulate_link(cfg, rx)
                r = evaluate(out["z"], out["aH"], out["aV"], out["D"], cfg.M, start=60_000)
                mers.append(r["mer"])
            m = float(np.mean(mers))
            if best is None or m > best["mer"]:
                best = dict(mer=m, kp=kp, xk=xk)
    return best


if __name__ == "__main__":
    lws = [1e-8, 3e-8, 1e-7, 2e-7, 4e-7]
    res = {}
    for name, lod, xph in CONFS:
        rows = [run_best(lw, lod, xph) for lw in lws]
        res[name] = dict(linewidth_T=lws, mer=[r["mer"] for r in rows])
        print(name, [round(r["mer"], 1) for r in rows], flush=True)
    (RES / "mimo_pn.json").write_text(json.dumps(res, indent=1))
