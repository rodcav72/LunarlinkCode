"""Constelações M-QAM quadradas normalizadas (energia média unitária)."""
import numpy as np


def qam_constellation(M):
    m = int(round(np.sqrt(M)))
    if m * m != M:
        raise ValueError("Apenas M-QAM quadrada (M = 4, 16, 64, 256, 1024, 4096...)")
    levels = np.arange(-(m - 1), m, 2, dtype=float)
    I, Q = np.meshgrid(levels, levels)
    pts = (I + 1j * Q).ravel()
    scale = np.sqrt(np.mean(np.abs(pts) ** 2))
    return pts / scale, scale


def qam_scale(M):
    """Fator que leva a grade inteira ímpar {±1, ±3, ...} à energia unitária."""
    return qam_constellation(M)[1]


def qam_decide(z, M):
    """Decisão de mínima distância para M-QAM normalizada (vetorizada)."""
    m = int(round(np.sqrt(M)))
    s = qam_scale(M)
    def dim(x):
        k = np.round((x * s - (1 - m)) / 2.0)
        k = np.clip(k, 0, m - 1)
        return (2 * k + (1 - m)) / s
    return dim(z.real) + 1j * dim(z.imag)


def cma_radius(M):
    """R2 = E|a|^4 / E|a|^2 (critério de Godard, p = 2)."""
    pts, _ = qam_constellation(M)
    return np.mean(np.abs(pts) ** 4) / np.mean(np.abs(pts) ** 2)


def random_symbols(M, n, rng):
    pts, _ = qam_constellation(M)
    return pts[rng.integers(0, M, n)]
