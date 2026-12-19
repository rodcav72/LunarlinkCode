"""
Receptor borboleta 2x2 para a camada 2: espaçamento T (sps = 1) ou
fracionário T/2 (sps = 2), saída uma vez por símbolo.

Em relação ao receptor da camada 1, acrescenta o LAÇO DE TEMPORIZAÇÃO CRUZADA
(opcional), para o caso de troca digital do sinal cruzado: o fluxo xc[p]
chega amostrado pelo relógio do outro modem, e o modem p o lê numa posição
fracionária u_p que avança 1 + r_p amostras por amostra. u_p e a taxa r_p são
ajustados pelo gradiente do erro quadrático:

    z_p = e^{-j theta_p} [ w_pp^T x_p + e^{-j psi_p} w_qp^T c_p(u) ]
    dz/du ~ e^{-j(theta_p+psi_p)} w_qp^T c'_p(u)
    eps_t = Re{ e^* dz/du } / <|dz/du|^2>   (~ erro de posição, em amostras)
    u_p <- u_p - k_t eps_t ,  r_p <- r_p - k_ti eps_t

c_p e c'_p são o sinal interpolado e sua derivada (sinc janelado de 16
coeficientes). É o análogo, no tempo, do laço de fase cruzada psi_p.
"""
from dataclasses import dataclass
import numpy as np

try:
    from numba import njit
except ImportError:
    def njit(*a, **k):
        def deco(f):
            return f
        return deco if not (len(a) == 1 and callable(a[0])) else a[0]

from .constellation import qam_scale, cma_radius
from .receiver import _dec


@dataclass
class FSEReceiverConfig:
    M: int = 4096
    n_taps: int = 41               # em amostras (41 a T/2 ~ 20 símbolos)
    n_train: int = 30000
    n_cma: int = 0
    mu_train: float = 3e-3
    mu_cma: float = 1e-4
    mu_dd: float = 1e-4
    pll_kp: float = 0.03
    pll_ki: float = 0.0
    use_xpic: bool = True
    cross_phase_loop: bool = False
    xph_kp: float = 0.03
    xph_ki: float = 0.0
    cross_timing_loop: bool = False
    ct_kp: float = 2e-3
    ct_ki: float = 2e-6
    leak: float = 0.0              # vazamento do LMS: w <- (1 - mu*leak) w - mu e x*


@njit(cache=True)
def _interp(x, u, half):
    n = x.shape[0]
    k0 = int(np.floor(u))
    val = 0j; der = 0j
    for k in range(k0 - half + 1, k0 + half + 1):
        if k < 0 or k >= n:
            continue
        d = u - k
        if abs(d) < 1e-12:
            sv = 1.0; sd = 0.0
        else:
            pd = np.pi * d
            sv = np.sin(pd) / pd
            sd = (pd * np.cos(pd) - np.sin(pd)) / (np.pi * d * d)
        wv = 0.5 + 0.5 * np.cos(np.pi * d / half)
        wd = -0.5 * (np.pi / half) * np.sin(np.pi * d / half)
        val += x[k] * sv * wv
        der += x[k] * (sd * wv + sv * wd)
    return val, der


@njit(cache=True)
def _kernel_fse(xd, xc, aH, aV, sps, N, m, s, R2, n_train, n_cma,
                mu_train, mu_cma, mu_dd, kp, ki, use_xpic, xph, xkp, xki,
                ct, tkp, tki, leak):
    n_sym = aH.shape[0]
    ns = xd.shape[1]
    c = (N - 1) // 2
    w = np.zeros((2, 2, N), dtype=np.complex128)
    w[0, 0, c] = 1.0; w[1, 0, c] = 1.0
    theta = np.zeros(2); nu = np.zeros(2)
    psi = np.zeros(2); nup = np.zeros(2)
    Pc = np.ones(2) * 1e-2; Pd = np.ones(2) * 1e-2
    u = np.zeros(2); rate = np.zeros(2)
    cb = np.zeros((2, N), dtype=np.complex128)
    db = np.zeros((2, N), dtype=np.complex128)
    xdl = np.zeros((2, N), dtype=np.complex128)
    xcl = np.zeros((2, N), dtype=np.complex128)
    z_out = np.zeros((2, n_sym), dtype=np.complex128)
    u_out = np.zeros((2, n_sym)); th_out = np.zeros((2, n_sym)); ps_out = np.zeros((2, n_sym))
    a = (aH, aV)
    n_valid = 0
    n0 = (N - 1 - c + sps - 1) // sps
    last_j = sps * n0 + c - N
    for p in range(2):
        u[p] = float(last_j)
    for n in range(n0, n_sym):
        j = sps * n + c
        if j >= ns - 20:
            break
        n_valid = n + 1
        # ---- linhas de atraso
        if ct:
            for jj in range(last_j + 1, j + 1):
                for p in range(2):
                    u[p] += 1.0 + rate[p]
                    v, dv = _interp(xc[p], u[p], 8)
                    for k in range(N - 1, 0, -1):
                        cb[p, k] = cb[p, k - 1]; db[p, k] = db[p, k - 1]
                    cb[p, 0] = v; db[p, 0] = dv
            last_j = j
        for p in range(2):
            for k in range(N):
                xdl[p, k] = xd[p, j - k]
                xcl[p, k] = cb[p, k] if ct else xc[p, j - k]
        for p in range(2):
            ydir = 0j; ycrs = 0j; dcrs = 0j
            for k in range(N):
                ydir += w[p, 0, k] * xdl[p, k]
                ycrs += w[p, 1, k] * xcl[p, k]
                if ct:
                    dcrs += w[p, 1, k] * db[p, k]
            rot_psi = np.exp(-1j * psi[p])
            y = ydir + rot_psi * ycrs
            rot_th = np.exp(-1j * theta[p])
            z = rot_th * y
            z_out[p, n] = z
            u_out[p, n] = u[p] - j; th_out[p, n] = theta[p]; ps_out[p, n] = psi[p]
            cterm = rot_th * rot_psi * ycrs
            Pc[p] = 0.999 * Pc[p] + 0.001 * (abs(cterm) ** 2 + 1e-12)
            if n < n_train or n >= n_train + n_cma:
                if n < n_train:
                    d = a[p][n]; mu = mu_train
                else:
                    d = _dec(z, m, s); mu = mu_dd
                e = z - d
                g_dir = mu * e * np.exp(1j * theta[p])
                g_crs = g_dir * np.exp(1j * psi[p])
                lk = 1.0 - mu * leak
                for k in range(N):
                    w[p, 0, k] = lk * w[p, 0, k] - g_dir * np.conj(xdl[p, k])
                    if use_xpic:
                        w[p, 1, k] = lk * w[p, 1, k] - g_crs * np.conj(xcl[p, k])
                ad = abs(d) ** 2
                if ad > 1e-12:
                    eps = (z * np.conj(d)).imag / ad
                    nu[p] += ki * eps
                    theta[p] += kp * eps + nu[p]
                if xph and use_xpic:
                    epsx = (np.conj(e) * cterm).imag / Pc[p]
                    epsx = min(1.0, max(-1.0, epsx))
                    nup[p] += xki * epsx
                    psi[p] -= xkp * epsx + nup[p]
                if ct and use_xpic:
                    dterm = rot_th * rot_psi * dcrs
                    Pd[p] = 0.999 * Pd[p] + 0.001 * (abs(dterm) ** 2 + 1e-12)
                    epst = (np.conj(e) * dterm).real / Pd[p]
                    epst = min(0.5, max(-0.5, epst))
                    rate[p] -= tki * epst
                    u[p] -= tkp * epst
            else:
                mod = abs(y) ** 2 - R2
                ec = mu_cma * y * mod
                for k in range(N):
                    w[p, 0, k] -= ec * np.conj(xdl[p, k])
                    if use_xpic:
                        w[p, 1, k] -= ec * np.exp(1j * psi[p]) * np.conj(xcl[p, k])
    return z_out, u_out, th_out, ps_out, w, n_valid


def run_receiver_fse(sim, cfg: FSEReceiverConfig):
    """sim = saída de simulate_waveform. Retorna z (2, n_valid) alinhado a aH/aV (D = 0)."""
    m = int(round(np.sqrt(cfg.M)))
    z, u, th, ps, w, nv = _kernel_fse(
        np.ascontiguousarray(sim["xd"], np.complex128),
        np.ascontiguousarray(sim["xc"], np.complex128),
        np.ascontiguousarray(sim["aH"], np.complex128),
        np.ascontiguousarray(sim["aV"], np.complex128),
        sim["sps"], cfg.n_taps, m, qam_scale(cfg.M), cma_radius(cfg.M),
        cfg.n_train, cfg.n_cma, cfg.mu_train, cfg.mu_cma, cfg.mu_dd,
        cfg.pll_kp, cfg.pll_ki, cfg.use_xpic, cfg.cross_phase_loop,
        cfg.xph_kp, cfg.xph_ki, cfg.cross_timing_loop, cfg.ct_kp, cfg.ct_ki, cfg.leak)
    return dict(z=z[:, :nv], u=u[:, :nv], theta=th[:, :nv], psi=ps[:, :nv], w=w, D=0,
                n_valid=nv)
