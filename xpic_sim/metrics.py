"""Métricas: MER (SNR efetiva na saída) e taxa de erro de símbolo (SER).

Resolve as ambiguidades de uma partida cega (rotação de k*90° e troca de
polarização — o 'problema de singularidade' do CMA 2x2) escolhendo a
combinação de menor erro.
"""
import numpy as np
from .constellation import qam_decide


def _align(z, a, D, start, stop):
    zz = z[start:stop]
    aa = a[start - D:stop - D]
    return zz, aa


def evaluate(z, aH, aV, D, M, start, stop=None):
    stop = z.shape[1] if stop is None else stop
    best = None
    for swap in (False, True):
        refs = (aV, aH) if swap else (aH, aV)
        res = []
        for p in range(2):
            zz, aa = _align(z[p], refs[p], D, start, stop)
            cand = []
            for k in range(4):
                zr = zz * np.exp(-1j * np.pi / 2 * k)
                err = np.mean(np.abs(zr - aa) ** 2)
                cand.append((err, k, zr, aa))
            res.append(min(cand, key=lambda t: t[0]))
        tot = res[0][0] + res[1][0]
        if best is None or tot < best[0]:
            best = (tot, swap, res)
    _, swap, res = best
    out = {"swap": swap}
    for name, (err, k, zr, aa) in zip(("H", "V"), res):
        dec = qam_decide(zr, M)
        out[f"mer_{name}"] = 10 * np.log10(np.mean(np.abs(aa) ** 2) / err)
        out[f"ser_{name}"] = np.mean(np.abs(dec - aa) > 1e-9)
    out["mer"] = 0.5 * (out["mer_H"] + out["mer_V"])
    out["ser"] = 0.5 * (out["ser_H"] + out["ser_V"])
    return out


def windowed_mer(z, a, D, win=2000):
    """MER em janelas deslizantes (para acompanhar transitórios)."""
    n = z.shape[0]
    e = np.full(n, np.nan)
    e[D:] = np.abs(z[D:] - a[:n - D]) ** 2
    k = np.ones(win) / win
    valid = ~np.isnan(e)
    ef = np.convolve(np.where(valid, e, 0), k, mode="same")
    return 10 * np.log10(1.0 / np.maximum(ef, 1e-12))
