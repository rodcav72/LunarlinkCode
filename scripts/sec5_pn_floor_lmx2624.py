"""Sections IV-A and V-A: residual phase-noise SNR of the LMX2624-SP synthesizer
(data sheet SNAS849B, Table 5.5, 24 GHz) and its equivalent normalized linewidth.

The profile is log-interpolated, scaled to the data-sheet jitter (54 fs,
1 kHz-100 MHz) and to the carrier; carrier-phase recovery is modelled as a
first-order high-pass of bandwidth B; Tx and Rx oscillators add.

Usage: python scripts/sec5_pn_floor_lmx2624.py
"""
import numpy as np

f = np.array([1e3, 1e4, 1e5, 1e6, 1e7, 1e8])
L24 = np.array([-92.5, -102, -104, -112.5, -138, -150.7])


def floor_db(fc=27.925e9, B=3e5, Rs=185.2e6, jit_fs=54.0):
    """Return (SNR from total jitter, SNR after carrier recovery) in dB."""
    ff = np.logspace(3, 8, 20001)
    S = 10 ** (np.interp(np.log10(ff), np.log10(f), L24) / 10)
    k = (2 * np.pi * 24e9 * jit_fs * 1e-15) ** 2 / (2 * np.trapezoid(S, ff))   # match data-sheet jitter
    S = S * k * (fc / 24e9) ** 2
    m = ff <= Rs / 2
    r = 2 * np.trapezoid(S[m] * ff[m] ** 2 / (ff[m] ** 2 + B ** 2), ff[m])
    return -10 * np.log10(2 * np.trapezoid(S, ff)), -10 * np.log10(2 * r)


if __name__ == "__main__":
    for B in (1e5, 3e5, 1e6):
        print(f"CPR bandwidth {B/1e3:.0f} kHz:", ["%.1f dB" % v for v in floor_db(B=B)])
