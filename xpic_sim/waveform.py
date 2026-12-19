"""
Camada 2 — simulação em banda básica sobreamostrada.

Diferenças em relação à camada 1 (taxa de símbolo):
  * pulso em raiz de cosseno levantado (RRC) no Tx e filtro casado no Rx;
  * canal de Rummler em tempo contínuo (atraso fracionário tau = 6,3 ns);
  * PA, ruído de fase e desbalanceamento IQ aplicados amostra a amostra na
    grade fina (OS amostras por símbolo nominal);
  * relógios de símbolo de transmissão com desvio (ppm) por polarização;
  * amostragem pelo conversor A/D de cada modem, a sps amostras por símbolo
    (1 -> espaçamento T, 2 -> espaçamento T/2), em instantes arbitrários
    obtidos por interpolação de banda limitada (sinc janelado);
  * dois modos de troca do sinal cruzado entre os modems de H e de V:
      'analog'  : o modem p amostra o ramo q com o SEU relógio (troca do
                  sinal cruzado em FI/analógico; amostragem síncrona dentro
                  de cada modem);
      'digital' : o ramo q chega já amostrado pelo relógio do modem q
                  (troca digital); para o modem p ele é um fluxo
                  plesiócrono, com atraso fracionário que deriva no tempo.

Recuperação de relógio do sinal desejado: 'genie' (o modem p amostra
exatamente nos instantes do relógio de símbolo do Tx p, mais um erro fixo
opcional). Isso isola o efeito do ramo cruzado; um laço de Gardner ou
Mueller-Müller é o próximo passo.
"""
from dataclasses import dataclass, field
import numpy as np

try:
    from numba import njit
except ImportError:
    def njit(*a, **k):
        def deco(f):
            return f
        return deco if not (len(a) == 1 and callable(a[0])) else a[0]

from .constellation import random_symbols
from .channel import rummler_discrete, raised_cosine
from .impairments import LOConfig, iq_imbalance, rapp_pa, adc_quantize, wiener_phase_noise


# ------------------------------------------------------------------ pulsos
def rrc_taps(os, beta=0.35, span=32):
    """Raiz de cosseno levantado, span símbolos, normalizado para sum(g^2) = 1."""
    t = np.arange(-span * os // 2, span * os // 2 + 1) / os
    g = np.zeros_like(t)
    for i, ti in enumerate(t):
        if np.isclose(ti, 0.0):
            g[i] = 1 + beta * (4 / np.pi - 1)
        elif np.isclose(abs(ti), 1 / (4 * beta)):
            g[i] = (beta / np.sqrt(2)) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * beta))
                                          + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta)))
        else:
            g[i] = (np.sin(np.pi * ti * (1 - beta)) + 4 * beta * ti * np.cos(np.pi * ti * (1 + beta))) / \
                   (np.pi * ti * (1 - (4 * beta * ti) ** 2))
    return g / np.sqrt(np.sum(g ** 2))


# ------------------------------------------------------------ reamostragem
@njit(cache=True)
def resample_at(x, pos, half=16):
    """Interpolação de banda limitada de x (complexo) nas posições fracionárias
    pos (em amostras). Sinc com janela de Hann, 2*half coeficientes."""
    n = x.shape[0]
    out = np.zeros(pos.shape[0], dtype=np.complex128)
    for m in range(pos.shape[0]):
        p = pos[m]
        k0 = int(np.floor(p))
        acc = 0j
        for k in range(k0 - half + 1, k0 + half + 1):
            if k < 0 or k >= n:
                continue
            d = p - k
            if d == 0.0:
                s = 1.0
            else:
                s = np.sin(np.pi * d) / (np.pi * d)
            # janela de Hann (suficiente com sinal sobreamostrado 8x)
            wv = 0.5 + 0.5 * np.cos(np.pi * d / half)
            acc += x[k] * s * wv
        out[m] = acc
    return out


def fractional_delay(x, delay):
    """x(t - delay), delay em amostras (fracionário)."""
    pos = np.arange(x.shape[0], dtype=float) - delay
    return resample_at(np.ascontiguousarray(x, np.complex128), pos)


# ---------------------------------------------------------------- config
@dataclass
class WaveConfig:
    M: int = 4096
    n_sym: int = 100_000
    os: int = 8                       # amostras por símbolo na grade fina
    beta: float = 0.35
    snr_dB: float = 44.0
    Rs: float = 100e6
    notch_dB: object = 6.0
    notch_f0: float = 10e6
    notch_phase: str = "min"
    tau: float = 6.3e-9
    xpd_dB: float = 15.0
    xpol_phase: float = 0.7
    cross_notch_dB: object = "same"   # 'same' -> H_cruzado = k*H (modelo da dissertação)
    cross_notch_f0: float = -20e6     # notch próprio do canal cruzado, se != 'same'
    lo: LOConfig = field(default_factory=LOConfig)
    tx_ppm: tuple = (0.0, 0.0)        # desvio do relógio de símbolo do Tx (H, V)
    exchange: str = "analog"          # 'analog' ou 'digital'
    sps: int = 2                      # amostras por símbolo no A/D (1 ou 2)
    timing_err: tuple = (0.0, 0.0)    # erro fixo de fase de amostragem (fração de T)
    tx_iq: tuple = (0.0, 0.0)
    rx_iq: tuple = (0.0, 0.0)
    pa_ibo_dB: object = None
    pa_p: float = 2.0
    adc_bits: object = None
    adc_backoff_dB: float = 12.0
    seed: int = 1


def simulate_waveform(cfg: WaveConfig):
    """Gera os fluxos amostrados que cada modem entrega ao equalizador.

    Retorna dict com:
      xd[p] : ramo direto do modem p (sps amostras/símbolo, alinhado ao
              relógio do Tx p; amostra sps*k = centro do símbolo k)
      xc[p] : ramo cruzado como chega ao modem p ('analog' -> mesmos instantes
              de xd[p]; 'digital' -> instantes do modem q)
      aH, aV, n_out
    """
    rng = np.random.default_rng(cfg.seed)
    n, os = cfg.n_sym, cfg.os
    aH = random_symbols(cfg.M, n, rng)
    aV = random_symbols(cfg.M, n, rng)
    g = rrc_taps(os, cfg.beta)
    Lg = (len(g) - 1) // 2

    def tx(a, ppm):
        up = np.zeros(n * os, complex); up[::os] = a
        s = np.convolve(up, g)                          # pulso na grade nominal
        if ppm != 0.0:                                  # relógio de símbolo desviado
            eps = ppm * 1e-6
            pos = np.arange(int(len(s) * (1 + eps))) / (1 + eps)
            s = resample_at(np.ascontiguousarray(s), pos)
        return s

    sH = tx(aH, cfg.tx_ppm[0]); sV = tx(aV, cfg.tx_ppm[1])
    L = max(len(sH), len(sV)) + 4 * os
    pad = lambda s: np.concatenate([s, np.zeros(L - len(s), complex)])
    sH, sV = pad(sH), pad(sV)

    # IQ e PA do transmissor (grade fina)
    sH = rapp_pa(iq_imbalance(sH, *cfg.tx_iq), cfg.pa_ibo_dB, cfg.pa_p)
    sV = rapp_pa(iq_imbalance(sV, *cfg.tx_iq), cfg.pa_ibo_dB, cfg.pa_p)

    # osciladores (ruído de fase por amostra fina)
    lo_fine = LOConfig(cfg.lo.linewidth_T / os, cfg.lo.cfo_T_max / os,
                       cfg.lo.tx_shared, cfg.lo.rx_shared)
    txH, txV, rxH, rxV = lo_fine.generate(L, rng)
    sH = sH * np.exp(1j * txH); sV = sV * np.exp(1j * txV)

    # canal de Rummler em tempo contínuo: x(t) - b e^{j2pi f0 tau} x(t - tau)
    if cfg.notch_dB is None:
        b = 0.0
    else:
        d = 10 ** (-cfg.notch_dB / 20.0)
        b = 1 - d if cfg.notch_phase.startswith("min") else 1 + d
    rot = b * np.exp(1j * 2 * np.pi * cfg.notch_f0 * cfg.tau)
    tau_s = cfg.tau * cfg.Rs * os
    href = rummler_discrete(cfg.notch_dB, cfg.notch_f0, cfg.notch_phase, Rs=cfg.Rs,
                            tau=cfg.tau, beta=cfg.beta, normalize=False)
    norm = 1.0 / np.sqrt(np.sum(np.abs(href) ** 2))
    # instante de pico (t0) do pulso total, em amostras finas
    T = 1.0 / cfg.Rs
    tg = np.linspace(-T, T + cfg.tau, 4001)
    ht = raised_cosine(tg, T, cfg.beta) - rot * raised_cosine(tg - cfg.tau, T, cfg.beta)
    t0s = tg[np.argmax(np.abs(ht))] * cfg.Rs * os

    chan = lambda s: norm * (s - rot * fractional_delay(s, tau_s)) if b != 0 else s
    cH, cV = chan(sH), chan(sV)
    if cfg.cross_notch_dB == "same":
        xH, xV = cH, cV
    else:   # canal cruzado com seletividade própria (Rummler com outro notch)
        bx = 0.0 if cfg.cross_notch_dB is None else 1 - 10 ** (-cfg.cross_notch_dB / 20.0)
        rotx = bx * np.exp(1j * 2 * np.pi * cfg.cross_notch_f0 * cfg.tau)
        hx = rummler_discrete(cfg.cross_notch_dB, cfg.cross_notch_f0, "min", Rs=cfg.Rs,
                              tau=cfg.tau, beta=cfg.beta, normalize=False)
        nx = 1.0 / np.sqrt(np.sum(np.abs(hx) ** 2))
        chx = lambda s: nx * (s - rotx * fractional_delay(s, tau_s)) if bx != 0 else s
        xH, xV = chx(sH), chx(sV)
    k = 10 ** (-cfg.xpd_dB / 20.0)
    kHV = k * np.exp(1j * cfg.xpol_phase); kVH = k * np.exp(1j * (cfg.xpol_phase + 0.4))
    rH = cH + kHV * xV
    rV = cV + kVH * xH

    # ruído térmico: variância por amostra fina = N0 (filtro casado com sum g^2 = 1)
    N0 = 10 ** (-cfg.snr_dB / 10.0)
    nz = lambda: np.sqrt(N0 / 2) * (rng.normal(size=L) + 1j * rng.normal(size=L))
    rH = rH + nz(); rV = rV + nz()

    # receptor analógico: LO, IQ, filtro casado
    rH = np.convolve(iq_imbalance(rH * np.exp(-1j * rxH), *cfg.rx_iq), g)[:L]
    rV = np.convolve(iq_imbalance(rV * np.exp(-1j * rxV), *cfg.rx_iq), g)[:L]
    r = (rH, rV)

    # instantes de amostragem de cada modem (relógio travado no Tx próprio)
    n_out = n - 64
    ns = cfg.sps * n_out
    def grid(p):
        eps = cfg.tx_ppm[p] * 1e-6
        j = np.arange(ns, dtype=float)
        return (Lg + (j / cfg.sps + cfg.timing_err[p]) * os) * (1 + eps) + Lg + t0s
    G = (grid(0), grid(1))

    adc = lambda x: adc_quantize(x, cfg.adc_bits, cfg.adc_backoff_dB)
    xd, xc = [], []
    for p in range(2):
        q = 1 - p
        xd.append(resample_at(np.ascontiguousarray(r[p]), G[p]))
        gq = G[p] if cfg.exchange == "analog" else G[q]
        xc.append(resample_at(np.ascontiguousarray(r[q]), gq))
    # AGC + A/D independentes por ramo (cada ramo tem a sua cadeia de recepção)
    out_d = [adc(x) for x in xd]
    out_c = [adc(x) for x in xc]
    return dict(xd=np.array(out_d), xc=np.array(out_c), aH=aH[:n_out], aV=aV[:n_out],
                n_out=n_out, sps=cfg.sps)
