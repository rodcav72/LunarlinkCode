"""
Canal rádio-digital em dupla polarização.

Modelo de Rummler (eq. 2-9 da dissertação):  H(w) = a [1 - b e^{-j(w - w0) tau}]
Resposta ao impulso com filtragem Tx/Rx em cosseno levantado r(t):
    h(t) = r(t) - b e^{j 2 pi f0 tau} r(t - tau)
amostrada em t0 + kT, k = -L..L, com t0 no máximo de |h(t)| (seção 2.4.2).

Profundidade do notch B (dB):  b = 1 - 10^(-B/20)  (fase mínima, FMIN)
                               b = 1 + 10^(-B/20)  (fase não mínima, FNM)

Canais cruzados (eqs. 2-10, 2-11):
    H_HV = K1 H_HH + K2 H_VV ,   H_VH = K3 H_HH + K4 H_VV
Na dissertação usou-se K1=K2=K3=K4=K, H_HH=H_VV  ->  H_cross = 2K H,
XPD = -20 log10(|2K|). Aqui K pode ser complexo e variar no tempo.
"""
import numpy as np


def raised_cosine(t, T, beta):
    t = np.asarray(t, dtype=float)
    x = t / T
    out = np.sinc(x)
    denom = 1.0 - (2.0 * beta * x) ** 2
    sing = np.isclose(denom, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(sing, (np.pi / 4) * np.sinc(1 / (2 * beta)),
                       out * np.cos(np.pi * beta * x) / denom)
    return out


def rummler_discrete(B_dB=20.0, f0=10e6, phase="min", Rs=25e6, tau=6.3e-9,
                     beta=0.35, L=5, normalize=True):
    """Canal discreto Mic(B, f0, Fmin/Fnm) com 2L+1 coeficientes (T-espaçado).

    Retorna h (complexo, len 2L+1) com o cursor principal no índice L.
    """
    T = 1.0 / Rs
    if B_dB is None or np.isinf(B_dB):
        b = 0.0
    else:
        d = 10 ** (-B_dB / 20.0)
        b = 1 - d if phase.lower().startswith("min") else 1 + d
    rot = b * np.exp(1j * 2 * np.pi * f0 * tau)

    def h_of_t(t):
        return raised_cosine(t, T, beta) - rot * raised_cosine(t - tau, T, beta)

    # instante ótimo de amostragem: máximo de |h(t)|
    tg = np.linspace(-T, T + tau, 4001)
    t0 = tg[np.argmax(np.abs(h_of_t(tg)))]
    k = np.arange(-L, L + 1)
    h = h_of_t(t0 + k * T)
    if normalize:
        h = h / np.sqrt(np.sum(np.abs(h) ** 2))
    return h


class DualPolChannel:
    """Canal 2x2 T-espaçado com XPD (possivelmente variante no tempo).

    r_H = h_HH * s_H + kHV(n) * (h_x * s_V)
    r_V = h_VV * s_V + kVH(n) * (h_x * s_H)
    onde h_x é a forma de onda do canal cruzado (por padrão a média de h_HH e
    h_VV, i.e. K1 = K2) e kHV, kVH carregam o nível de XPD e uma fase.
    """

    def __init__(self, h_HH, h_VV=None, xpd_dB=15.0, xpol_phase=0.7,
                 h_cross=None):
        self.h_HH = np.asarray(h_HH, complex)
        self.h_VV = self.h_HH.copy() if h_VV is None else np.asarray(h_VV, complex)
        self.h_x = 0.5 * (self.h_HH + self.h_VV) if h_cross is None else np.asarray(h_cross, complex)
        self.xpd_dB = xpd_dB
        self.xpol_phase = xpol_phase
        self.L = (len(self.h_HH) - 1) // 2

    def coupling(self, n):
        """Coeficientes de acoplamento por amostra (arrays de comprimento n)."""
        xpd = np.broadcast_to(np.asarray(self.xpd_dB, float), (n,))
        mag = 10 ** (-xpd / 20.0)
        kHV = mag * np.exp(1j * self.xpol_phase)
        kVH = mag * np.exp(1j * (self.xpol_phase + 0.4))
        return kHV, kVH

    def apply(self, sH, sV):
        n = len(sH)
        conv = lambda h, s: np.convolve(s, h)[:n]
        kHV, kVH = self.coupling(n)
        rH = conv(self.h_HH, sH) + kHV * conv(self.h_x, sV)
        rV = conv(self.h_VV, sV) + kVH * conv(self.h_x, sH)
        return rH, rV


def rain_xpd_profile(n, xpd_clear=28.0, xpd_min=10.0, center=0.5, width=0.15):
    """Perfil de XPD (dB) com uma 'chuva' gaussiana no tempo (fração de n)."""
    t = np.arange(n) / n
    return xpd_clear - (xpd_clear - xpd_min) * np.exp(-0.5 * ((t - center) / width) ** 2)
