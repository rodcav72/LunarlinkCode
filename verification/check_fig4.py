"""Independent check of Fig. 4 (paper v1.3): 2x2 LoS-MIMO at 10 km with
regolith reflection, horizontal vs vertical arrays.
Model A (as in the figure): flat-ground image per element pair.
Model B (consistent with Sec. II): spherical-Moon two-ray per element pair
(cubic reflection point, effective heights, divergence factor, dish pattern,
S = 6 %)."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, numpy as np
from check_fig2 import geom, eps, gamma_v, rough, pat, C0, FC, A
lam = C0 / FC; k = 2 * np.pi / lam
R0 = 10e3; N = 2
d = np.sqrt(lam * R0 / N)

def positions(h, orient, x=0.0):
    off = (np.arange(N) - (N - 1) / 2) * d
    P = np.zeros((N, 3)); P[:, 0] = x
    if orient == 'h': P[:, 1] = off; P[:, 2] = h
    else: P[:, 2] = h + off
    return P

def H_direct(Pt, Pr):
    r = np.linalg.norm(Pr[:, None, :] - Pt[None, :, :], axis=2)
    return (R0 / r) * np.exp(-1j * k * (r - R0)), r

def H_flat(Pt, Pr, S=6.0, sh=0.02):
    Hd, r = H_direct(Pt, Pr)
    img = Pt.copy(); img[:, 2] *= -1
    diff = Pr[:, None, :] - img[None, :, :]
    r2 = np.linalg.norm(diff, axis=2); hz = np.linalg.norm(diff[:, :, :2], axis=2)
    psi = np.arctan2(Pr[:, None, 2] + Pt[None, :, 2], hz)
    e = eps(FC, 1.6, S)
    gam = np.vectorize(lambda p: gamma_v(p, e) * rough(p, FC, sh))(psi)
    return Hd + gam * (R0 / r2) * np.exp(-1j * k * (r2 - R0))

def H_sphere(Pt, Pr, S=6.0, sh=0.02):
    Hd, r = H_direct(Pt, Pr)
    H = Hd.copy(); e = eps(FC, 1.6, S)
    for i in range(N):
        for j in range(N):
            dist = np.linalg.norm(Pr[i, :2] - Pt[j, :2]) + R0  # ground distance (x along link)
            dist = np.hypot(R0, Pr[i, 1] - Pt[j, 1])
            g = geom(dist, Pt[j, 2], Pr[i, 2])
            if g is None: continue
            thd = np.arctan((Pr[i, 2] - Pt[j, 2]) / dist)
            disc = pat(g['psi'] + thd) * pat(abs(g['psi'] - thd))
            refl = disc * g['D'] * gamma_v(g['psi'], e) * rough(g['psi'], FC, sh)
            H[i, j] = Hd[i, j] * (1 + refl * np.exp(-1j * k * g['delta']))
    return H

def zf(H):
    G = H.conj().T @ H
    return 10 * np.log10(np.mean(np.real(np.diag(np.linalg.inv(G)))) * N)

out = {}
hs = np.linspace(15, 30, 600)
for name, fn in (('flat', H_flat), ('sphere', H_sphere)):
    res = {}
    for orient in ('h', 'v'):
        cl, gain = [], []
        for h in hs:
            hc = h if orient == 'h' else h + d / 2
            Pt = positions(hc, orient); Pr = positions(hc, orient, R0)
            H = fn(Pt, Pr); Hf, _ = H_direct(Pt, Pr)
            gdb = 10 * np.log10(np.sum(abs(H) ** 2) / np.sum(abs(Hf) ** 2))
            cl.append(zf(H) + gdb); gain.append(gdb)
        cl = np.array(cl); gain = np.array(gain)
        res[orient] = dict(cond_max=float(cl.max()), cond_median=float(np.median(cl)),
                           frac_gt20=float(np.mean(cl > 20)), gain_min=float(gain.min()), gain_max=float(gain.max()),
                           n_null_lt_10dB=int(np.sum((gain[1:-1] < gain[:-2]) & (gain[1:-1] < gain[2:]) & (gain[1:-1] < -10))))
    out[name] = res
out['spacing_m'] = d
# also reproduce with S=19 (value used by the original figure code) on flat model
cl = []
for h in hs:
    hc = h + d / 2; Pt = positions(hc, 'v'); Pr = positions(hc, 'v', R0); H = H_flat(Pt, Pr, S=19.0); Hf, _ = H_direct(Pt, Pr)
    cl.append(zf(H) + 10 * np.log10(np.sum(abs(H) ** 2) / np.sum(abs(Hf) ** 2)))
out['flat_S19_v_median'] = float(np.median(cl))
json.dump(out, open(os.path.join(ROOT,'results','verification','fig4_check.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
