"""
Não idealidades de hardware.

Todas operam em taxa de símbolo (modelo discreto equivalente, como na
dissertação). Limitação conhecida: a não linearidade do PA em taxa de símbolo
captura a compressão/rotação da constelação (AM/AM), mas não o recrescimento
espectral nem a interação com a memória do filtro de formatação. Para isso,
será preciso sobreamostrar (próximo passo natural da plataforma).
"""
from dataclasses import dataclass
import numpy as np


def wiener_phase_noise(n, linewidth_T, rng, cfo_T=0.0, phi0=None):
    """Ruído de fase de Wiener: incrementos ~ N(0, 2*pi*(Delta_nu*T)).

    linewidth_T : produto largura de linha x período de símbolo (Delta_nu * T)
    cfo_T       : desvio de frequência normalizado (ciclos por símbolo)
    Para um LO com densidade L(f) = Delta_nu / (pi f^2) (dBc/Hz),
        Delta_nu = pi f^2 10^(L(f)/10).
    """
    sigma = np.sqrt(2 * np.pi * linewidth_T)
    phi = np.cumsum(rng.normal(0.0, sigma, n))
    phi += 2 * np.pi * cfo_T * np.arange(n)
    phi += rng.uniform(-np.pi, np.pi) if phi0 is None else phi0
    return phi


@dataclass
class LOConfig:
    """Configuração dos osciladores locais.

    tx_shared / rx_shared: True -> um único LO para H e V (modem
    'dual-polar' integrado); False -> LOs independentes (duas ODUs).
    """
    linewidth_T: float = 0.0       # Delta_nu * T de CADA LO
    cfo_T_max: float = 0.0         # desvio de frequência máx. por LO (ciclos/símbolo)
    tx_shared: bool = True
    rx_shared: bool = True

    def generate(self, n, rng):
        def lo():
            cfo = rng.uniform(-self.cfo_T_max, self.cfo_T_max)
            return wiener_phase_noise(n, self.linewidth_T, rng, cfo)
        txH = lo(); txV = txH if self.tx_shared else lo()
        rxH = lo(); rxV = rxH if self.rx_shared else lo()
        return txH, txV, rxH, rxV


def iq_imbalance(x, gain_dB=0.0, phase_deg=0.0):
    """y = mu x + nu x*, com  mu = (1 + g e^{-j phi})/2, nu = (1 - g e^{j phi})/2."""
    if gain_dB == 0.0 and phase_deg == 0.0:
        return x
    g = 10 ** (gain_dB / 20.0)
    ph = np.deg2rad(phase_deg)
    mu = 0.5 * (1 + g * np.exp(-1j * ph))
    nu = 0.5 * (1 - g * np.exp(1j * ph))
    return mu * x + nu * np.conj(x)


def image_rejection_dB(gain_dB, phase_deg):
    g = 10 ** (gain_dB / 20.0); ph = np.deg2rad(phase_deg)
    mu = 0.5 * (1 + g * np.exp(-1j * ph)); nu = 0.5 * (1 - g * np.exp(1j * ph))
    return 10 * np.log10(abs(mu) ** 2 / abs(nu) ** 2)


def rapp_pa(x, ibo_dB=None, p=2.0):
    """Modelo de Rapp (AM/AM, sem AM/PM). ibo_dB: back-off de entrada em
    relação à saturação, medido sobre a potência média. None -> PA ideal."""
    if ibo_dB is None:
        return x
    rms = np.sqrt(np.mean(np.abs(x) ** 2))
    Asat = rms * 10 ** (ibo_dB / 20.0)
    a = np.abs(x)
    g = 1.0 / (1.0 + (a / Asat) ** (2 * p)) ** (1.0 / (2 * p))
    return x * g


def adc_quantize(x, nbits=None, backoff_dB=12.0):
    """AGC (potência unitária) + quantização uniforme por trilho I/Q.
    backoff_dB: fundo de escala acima do valor rms de cada trilho."""
    rms = np.sqrt(np.mean(np.abs(x) ** 2))
    x = x / rms
    if nbits is None:
        return x
    fs = 10 ** (backoff_dB / 20.0) / np.sqrt(2)   # rms por trilho = 1/sqrt(2)
    step = 2 * fs / 2 ** nbits
    def q(v):
        v = np.clip(v, -fs, fs - step)
        return (np.floor(v / step) + 0.5) * step
    return q(x.real) + 1j * q(x.imag)
