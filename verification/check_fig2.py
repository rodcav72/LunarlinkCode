"""Independent re-computation of Fig. 2 (paper v1.3, f5_flatness).
Re-implements geometry, regolith reflection, roughness, antenna pattern,
ripple and post-equalizer SIR without using lunarlink.channel/geometry,
then cross-checks the frequency-domain equalizer metric with a
time-domain symbol simulation on the worst cases.
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, sys, time
import numpy as np
from scipy.special import j1, i0e

C0 = 299792458.0; A = 1737400.0
FC = 27.925e9; BW = 250e6; ROLL = 0.35; RS = BW / (1 + ROLL)
G_DBI = 42.5; EFF = 0.6
lam = C0 / FC
DIAM = lam / np.pi * np.sqrt(10 ** (G_DBI / 10) / EFF)

def geom(d, h1, h2):
    # cubic 2 d1^3 - 3 R d1^2 + [R^2 - 2a(h1+h2)] d1 + 2 a h1 R = 0
    r = np.roots([2.0, -3 * d, d * d - 2 * A * (h1 + h2), 2 * A * h1 * d])
    r = r[np.abs(r.imag) < 1e-6].real
    r = r[(r > 0) & (r < d)]
    if r.size == 0: return None
    d1 = r[np.argmin(np.abs(r - d * h1 / (h1 + h2)))]
    d2 = d - d1
    he1 = h1 - d1 ** 2 / (2 * A); he2 = h2 - d2 ** 2 / (2 * A)
    if he1 <= 0 or he2 <= 0: return None
    psi = np.arctan((he1 + he2) / d)
    delta = 2 * he1 * he2 / d
    D = (1 + 2 * d1 * d2 / (A * d * np.tan(psi))) ** -0.5
    return dict(d1=d1, he1=he1, he2=he2, psi=psi, delta=delta, D=D)

def eps(f, rho=1.6, S=6.0):
    er = 1.919 ** rho
    tand = 10 ** ((0.0272 * f / 1e9 + 0.2967) * rho + 0.027 * S - 3.058)
    return er * (1 - 1j * tand)

def gamma_v(psi, e):
    s, c2 = np.sin(psi), np.cos(psi) ** 2
    q = np.sqrt(e - c2)
    return (e * s - q) / (e * s + q)

def rough(psi, f, sh):
    g = 2 * np.pi * sh * np.sin(psi) / (C0 / f)
    x = 2 * g * g
    return np.exp(-x) * np.exp(x) * i0e(x) if x > 0 else 1.0  # e^{-x} I0(x)

def pat(th):
    u = np.pi * DIAM / lam * np.sin(th)
    u = np.where(np.abs(u) < 1e-12, 1e-12, u)
    return np.abs(2 * j1(u) / u)

def H_of(d, h, fb, sh=0.02):
    g = geom(d, h, h)
    if g is None: return None
    f = FC + fb
    gam = np.array([gamma_v(g['psi'], eps(x)) * rough(g['psi'], x, sh) for x in f])
    disc = pat(g['psi']) ** 2          # equal heights: theta_d = 0
    return 1 + disc * g['D'] * gam * np.exp(-2j * np.pi * f * g['delta'] / C0)

def rc_weight(fb):
    a = np.abs(fb); f1 = (1 - ROLL) * RS / 2; f2 = (1 + ROLL) * RS / 2
    w = np.where(a <= f1, 1.0, 0.5 * (1 + np.cos(np.pi / (ROLL * RS) * np.clip(a - f1, 0, None))))
    return np.where(a > f2, 0.0, w)

def sir_freq(H, fb, L, snr_db=45.0):
    T = 1 / RS; w = rc_weight(fb)
    k = np.arange(L) - (L - 1) / 2
    E = np.exp(-2j * np.pi * fb[:, None] * k[None, :] * T / 2)
    Am = H[:, None] * E * np.sqrt(w)[:, None]; b = np.sqrt(w) * H.mean()
    n0 = 10 ** (-snr_db / 10) * np.mean(np.abs(H) ** 2)
    c = np.linalg.solve(Am.conj().T @ Am + n0 * w.sum() * np.eye(L), Am.conj().T @ b)
    e = Am @ c - b
    return 10 * np.log10(np.sum(np.abs(b) ** 2) / np.sum(np.abs(e) ** 2))

# ---- time-domain cross-check ------------------------------------------------
SPS = 8
def rrc(span=40):
    t = np.arange(-span * SPS, span * SPS + 1) / SPS
    h = np.zeros_like(t); b = ROLL
    for i, x in enumerate(t):
        if abs(x) < 1e-12: h[i] = 1 + b * (4 / np.pi - 1)
        elif abs(abs(x) - 1 / (4 * b)) < 1e-9:
            h[i] = b / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * b)) + (1 - 2 / np.pi) * np.cos(np.pi / (4 * b)))
        else:
            h[i] = (np.sin(np.pi * x * (1 - b)) + 4 * b * x * np.cos(np.pi * x * (1 + b))) / (np.pi * x * (1 - (4 * b * x) ** 2))
    return h / np.sqrt(np.sum(h ** 2))
P = rrc()
rng = np.random.default_rng(1)
NSYM = 6000
SYM = (rng.integers(0, 64, NSYM) - 31.5)  # 64-PAM per rail -> 4096-QAM
SYM = (SYM + 1j * (rng.integers(0, 64, NSYM) - 31.5)); SYM /= np.sqrt(np.mean(np.abs(SYM) ** 2))

def sir_time(d, h, L, sh=0.02, snr_db=None):
    g = geom(d, h, h)
    up = np.zeros(NSYM * SPS, complex); up[::SPS] = SYM
    x = np.convolve(up, P)
    N = x.size; nfft = 1 << int(np.ceil(np.log2(N + 64)))
    fs = RS * SPS
    fb = np.fft.fftfreq(nfft, 1 / fs)
    f = FC + fb
    # reflection coefficient varies slowly; evaluate at each bin
    gam = gamma_v(g['psi'], eps(f)) * rough(g['psi'], FC, sh)
    Hf = 1 + pat(g['psi']) ** 2 * g['D'] * gam * np.exp(-2j * np.pi * f * g['delta'] / C0)
    y = np.fft.ifft(np.fft.fft(x, nfft) * Hf)[:N]
    z = np.convolve(y, P)
    d0 = 2 * (len(P) - 1) // 2 * 2 // 2  # total filter delay in samples
    d0 = len(P) - 1
    z = z[d0: d0 + NSYM * SPS]
    s2 = z[::SPS // 2]             # T/2 samples
    # build regression: output at symbol n uses s2[2n - (L-1)/2 ... ] centred
    half = (L - 1) / 2
    idx = np.arange(200, NSYM - 200)
    cols = []
    for k in range(L):
        off = int(round(2 * 0 + k - half)) if L % 2 == 1 else int(np.floor(k - half))
        cols.append(s2[2 * idx + off])
    X = np.stack(cols, 1); t = SYM[idx]
    lam_r = 0 if snr_db is None else 10 ** (-snr_db / 10) * np.mean(np.abs(X) ** 2) * len(idx)
    c = np.linalg.solve(X.conj().T @ X + lam_r * np.eye(L), X.conj().T @ t)
    e = X @ c - t
    return 10 * np.log10(np.mean(np.abs(t) ** 2) / np.mean(np.abs(e) ** 2))

if __name__ == "__main__":
    t0 = time.time(); out = {}
    fb = np.linspace(-BW / 2, BW / 2, 401)
    # (0) geometry spot checks quoted in the paper
    g = geom(10e3, 20, 20)
    out['geom_20m_10km'] = dict(he=g['he1'], psi_deg=np.degrees(g['psi']), delta_cm=g['delta'] * 100, D=g['D'])
    out['delays_ns'] = {f"{h}m_{d/1e3:.0f}km": geom(d, h, h)['delta'] / C0 * 1e9 for h in (20, 30, 50) for d in (5e3, 10e3)}
    e = eps(FC); out['eps'] = dict(er=e.real, tand=-e.imag / e.real)
    # (a) ripple, same grid as the figure
    rip = {}
    for h in (20, 35):
        vals = []
        for d in np.linspace(1e3, 16e3, 3000):
            H = H_of(d, h, fb)
            if H is None: continue
            if 10 * np.log10(np.mean(np.abs(H) ** 2)) < -3: continue
            vals.append((d, 20 * np.log10(np.abs(H).max() / np.abs(H).min())))
        v = np.array(vals)
        rip[str(h)] = dict(n=len(v), max=v[:, 1].max(), d_at_max=v[v[:, 1].argmax(), 0],
                           p95=np.percentile(v[:, 1], 95), median=np.median(v[:, 1]))
    out['ripple'] = rip
    # unequalized worst SIR (1 tap) over masts 5-35 m
    # (b) worst post-eq SIR (freq-domain, independent code)
    taps = [1, 3, 5, 7, 9, 11]; worst = {}; worst_case = {}
    for hmax in (20, 35, 50):
        cases = []
        for h in np.linspace(5, hmax, int((hmax - 5) / 0.5) + 1):
            for d in np.linspace(1e3, 25e3, 97):
                H = H_of(d, h, fb)
                if H is None or 10 * np.log10(np.mean(np.abs(H) ** 2)) < -3: continue
                cases.append((h, d, H))
        worst[str(hmax)] = []; worst_case[str(hmax)] = []
        for L in taps:
            s = [(sir_freq(H, fb, L), h, d) for h, d, H in cases]
            m = min(s); worst[str(hmax)].append(m[0]); worst_case[str(hmax)].append(m[1:])
        print('freq done', hmax, len(cases), time.time() - t0, flush=True)
    out['worst_sir_freq'] = worst; out['worst_case'] = worst_case
    # time-domain cross-check on the worst cases (no noise; and with 45 dB ridge)
    td = {}
    sanity = None
    for hmax in ('35', '50'):
        td[hmax] = []
        for L, (h, d) in zip(taps, worst_case[hmax]):
            td[hmax].append(dict(L=L, h=h, d=d, freq=sir_freq(H_of(d, h, fb), fb, L),
                                 time_noiseless=sir_time(d, h, L), time_45dB=sir_time(d, h, L, snr_db=45)))
        print('time done', hmax, time.time() - t0, flush=True)
    out['time_domain'] = td
    # sanity: near-flat channel (very short masts far away is beyond horizon; use 50 m at 1 km)
    out['time_sanity_flat_11taps'] = sir_time(1e3, 5.0, 11)
    json.dump(out, open(os.path.join(ROOT,'results','verification','fig2_check.json'), 'w'), indent=1, default=float)
    print('ALL DONE', time.time() - t0)
