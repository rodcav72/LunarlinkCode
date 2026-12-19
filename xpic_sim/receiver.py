"""
Receptor borboleta 2x2: equalizador + XPIC adaptativos (Fig. 3.10 da
dissertação), com recuperação de portadora por polarização e um laço opcional
de rastreio de fase cruzada.

Saída da polarização p (q é a outra):
    y_p = w_pp^T x_p + e^{-j psi_p} w_qp^T x_q        (antes do PLL)
    z_p = e^{-j theta_p} y_p                           (após o PLL)
x_p = [r_p(n), ..., r_p(n-N+1)]  (ou [x_p ; x_p*] no modo widely-linear)

Modos (em sequência no tempo):
  1) treinamento  : n < n_train,  erro e = z - a(n-D)      (LMS)
  2) cego (CMA)   : n < n_train + n_cma, erro de Godard y(|y|^2 - R2)
  3) decisão-direta: e = z - Dec(z)                         (LMS-DD)

theta_p : PLL de 2a ordem dirigido por decisão (eq. 3-18 generalizada).
psi_p   : laço de fase cruzada. Com LOs de recepção independentes, a parcela
          que chega pelo ramo do XPIC gira com phi_Rq - phi_Rp; um único
          parâmetro de fase, rastreado rapidamente, evita que os
          coeficientes do XPIC (passo pequeno, exigido em 4096-QAM) tenham de
          seguir o ruído de fase.
"""
from dataclasses import dataclass
import numpy as np

try:
    from numba import njit
except ImportError:            # funciona sem numba, só que bem mais lento
    def njit(*a, **k):
        def deco(f):
            return f
        return deco if not (len(a) == 1 and callable(a[0])) else a[0]

from .constellation import qam_scale, cma_radius


@dataclass
class ReceiverConfig:
    M: int = 4096
    n_taps: int = 21
    n_train: int = 20000          # símbolos de treinamento (0 -> partida cega)
    n_cma: int = 0                # símbolos em CMA antes do DD
    mu_train: float = 2e-3
    mu_cma: float = 1e-4
    mu_dd: float = 3e-4
    pll_kp: float = 0.02
    pll_ki: float = 2e-4
    use_xpic: bool = True
    cross_phase_loop: bool = False
    xph_kp: float = 0.02
    xph_ki: float = 2e-4
    widely_linear: bool = False


@njit(cache=True)
def _dec(z, m, s):
    def d1(x):
        k = np.floor((x * s - (1 - m)) / 2.0 + 0.5)
        if k < 0:
            k = 0.0
        if k > m - 1:
            k = m - 1.0
        return (2 * k + (1 - m)) / s
    return d1(z.real) + 1j * d1(z.imag)


@njit(cache=True)
def _kernel(rH, rV, aH, aV, D, N, m, s, R2, n_train, n_cma,
            mu_train, mu_cma, mu_dd, kp, ki, use_xpic, xph, xkp, xki, wl):
    n_tot = rH.shape[0]
    Lx = 2 * N if wl else N
    c = N // 2
    # w[p, 0] = filtro direto, w[p, 1] = filtro cruzado (XPIC)
    w = np.zeros((2, 2, Lx), dtype=np.complex128)
    w[0, 0, c] = 1.0
    w[1, 0, c] = 1.0
    theta = np.zeros(2); nu = np.zeros(2)
    psi = np.zeros(2); nup = np.zeros(2)
    Pc = np.ones(2) * 1e-2
    z_out = np.zeros((2, n_tot), dtype=np.complex128)
    th_out = np.zeros((2, n_tot)); ps_out = np.zeros((2, n_tot))
    xb = np.zeros((2, Lx), dtype=np.complex128)
    r = (rH, rV)
    a = (aH, aV)
    for n in range(N - 1, n_tot):
        for p in range(2):
            src = r[p]
            for k in range(N):
                xb[p, k] = src[n - k]
                if wl:
                    xb[p, N + k] = np.conj(src[n - k])
        for p in range(2):
            q = 1 - p
            ydir = 0j; ycrs = 0j
            for k in range(Lx):
                ydir += w[p, 0, k] * xb[p, k]
                ycrs += w[p, 1, k] * xb[q, k]
            rot_psi = np.exp(-1j * psi[p])
            y = ydir + rot_psi * ycrs
            rot_th = np.exp(-1j * theta[p])
            z = rot_th * y
            z_out[p, n] = z
            th_out[p, n] = theta[p]; ps_out[p, n] = psi[p]
            cterm = rot_th * rot_psi * ycrs            # contribuição do XPIC em z
            Pc[p] = 0.999 * Pc[p] + 0.001 * (abs(cterm) ** 2 + 1e-12)

            if n < n_train or n >= n_train + n_cma:
                # ---------- modos MSE: treinamento ou decisão-direta ----------
                if n < n_train:
                    idx = n - D
                    d = a[p][idx] if idx >= 0 else 0j
                    mu = mu_train
                    if idx < 0:
                        continue
                else:
                    d = _dec(z, m, s)
                    mu = mu_dd
                e = z - d
                g_dir = mu * e * np.exp(1j * theta[p])
                g_crs = g_dir * np.exp(1j * psi[p])
                for k in range(Lx):
                    w[p, 0, k] -= g_dir * np.conj(xb[p, k])
                    if use_xpic:
                        w[p, 1, k] -= g_crs * np.conj(xb[q, k])
                # PLL (2a ordem) dirigido por decisão
                ad = abs(d) ** 2
                if ad > 1e-12:
                    eps = (z * np.conj(d)).imag / ad
                    nu[p] += ki * eps
                    theta[p] += kp * eps + nu[p]
                # laço de fase cruzada
                if xph and use_xpic:
                    epsx = (np.conj(e) * cterm).imag / Pc[p]
                    if epsx > 1.0:
                        epsx = 1.0
                    if epsx < -1.0:
                        epsx = -1.0
                    nup[p] += xki * epsx
                    psi[p] -= xkp * epsx + nup[p]
            else:
                # ---------- modo cego: critério de Godard (CMA) ----------
                mod = abs(y) ** 2 - R2
                ec = mu_cma * y * mod
                for k in range(Lx):
                    w[p, 0, k] -= ec * np.conj(xb[p, k])
                    if use_xpic:
                        w[p, 1, k] -= ec * np.exp(1j * psi[p]) * np.conj(xb[q, k])
                if xph and use_xpic:
                    cp = rot_psi * ycrs
                    epsx = mod * (np.conj(y) * cp).imag / (Pc[p] + 1e-9)
                    if epsx > 1.0:
                        epsx = 1.0
                    if epsx < -1.0:
                        epsx = -1.0
                    psi[p] -= 0.1 * xkp * epsx
    return z_out, th_out, ps_out, w


def run_receiver(rH, rV, aH, aV, delay, cfg: ReceiverConfig):
    """Executa o receptor. delay = atraso do cursor principal do canal (L)."""
    N = cfg.n_taps
    D = delay + N // 2
    m = int(round(np.sqrt(cfg.M)))
    z, th, ps, w = _kernel(np.ascontiguousarray(rH, np.complex128),
                           np.ascontiguousarray(rV, np.complex128),
                           np.ascontiguousarray(aH, np.complex128),
                           np.ascontiguousarray(aV, np.complex128),
                           D, N, m, qam_scale(cfg.M), cma_radius(cfg.M),
                           cfg.n_train, cfg.n_cma, cfg.mu_train, cfg.mu_cma,
                           cfg.mu_dd, cfg.pll_kp, cfg.pll_ki, cfg.use_xpic,
                           cfg.cross_phase_loop, cfg.xph_kp, cfg.xph_ki,
                           cfg.widely_linear)
    return dict(z=z, theta=th, psi=ps, w=w, D=D)
