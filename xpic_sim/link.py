"""Montagem do enlace completo: Tx -> canal 2x2 -> Rx."""
from dataclasses import dataclass, field
import numpy as np

from .constellation import random_symbols
from .channel import rummler_discrete, DualPolChannel
from .impairments import LOConfig, iq_imbalance, rapp_pa, adc_quantize
from .receiver import ReceiverConfig, run_receiver


@dataclass
class LinkConfig:
    M: int = 4096
    n_sym: int = 150_000
    snr_dB: float = 42.0                 # Es/N0 na entrada do receptor
    Rs: float = 100e6                    # taxa de símbolos (canal de 112 MHz)
    notch_dB: float = 15.0               # profundidade do notch (Rummler)
    notch_f0: float = 10e6
    notch_phase: str = "min"
    xpd_dB: object = 15.0                # escalar ou array (dB por símbolo)
    lo: LOConfig = field(default_factory=LOConfig)
    tx_iq: tuple = (0.0, 0.0)            # (ganho dB, fase graus)
    rx_iq: tuple = (0.0, 0.0)
    pa_ibo_dB: object = None             # None -> PA ideal
    pa_p: float = 2.0
    adc_bits: object = None              # None -> sem quantização
    adc_backoff_dB: float = 12.0
    seed: int = 1


def simulate_link(cfg: LinkConfig, rx: ReceiverConfig):
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n_sym
    aH = random_symbols(cfg.M, n, rng)
    aV = random_symbols(cfg.M, n, rng)

    # --- transmissor (por polarização): IQ -> PA -> LO ---
    txH, txV, rxH, rxV = cfg.lo.generate(n, rng)
    sH = rapp_pa(iq_imbalance(aH, *cfg.tx_iq), cfg.pa_ibo_dB, cfg.pa_p) * np.exp(1j * txH)
    sV = rapp_pa(iq_imbalance(aV, *cfg.tx_iq), cfg.pa_ibo_dB, cfg.pa_p) * np.exp(1j * txV)

    # --- canal de micro-ondas em dupla polarização ---
    h = rummler_discrete(cfg.notch_dB, cfg.notch_f0, cfg.notch_phase, Rs=cfg.Rs)
    ch = DualPolChannel(h, xpd_dB=cfg.xpd_dB)
    rH, rV = ch.apply(sH, sV)

    # --- ruído térmico (referido à potência do sinal direto) ---
    N0 = 10 ** (-cfg.snr_dB / 10.0)
    noise = lambda: np.sqrt(N0 / 2) * (rng.normal(size=n) + 1j * rng.normal(size=n))
    rH = rH + noise(); rV = rV + noise()

    # --- receptor analógico: LO -> IQ -> AGC/ADC ---
    rH = adc_quantize(iq_imbalance(rH * np.exp(-1j * rxH), *cfg.rx_iq),
                      cfg.adc_bits, cfg.adc_backoff_dB)
    rV = adc_quantize(iq_imbalance(rV * np.exp(-1j * rxV), *cfg.rx_iq),
                      cfg.adc_bits, cfg.adc_backoff_dB)

    out = run_receiver(rH, rV, aH, aV, ch.L, rx)
    out.update(aH=aH, aV=aV, h=h)
    return out
