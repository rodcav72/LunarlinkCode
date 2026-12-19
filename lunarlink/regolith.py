"""Electrical properties of the lunar regolith and ground reflection.

Permittivity model: Rec. ITU-R P.2170-0, Part C (after Olhoeft & Strangway):
    eps'  = 1.919 ** rho                    (rho: bulk density, g/cm^3)
    tan d = 10 ** ((a1 f_GHz + a2) rho + b1 S - b2)
    a1 = 0.0272 /GHz, a2 = 0.2967, b1 = 0.027, b2 = 3.058, S = %TiO2 + %FeO
"""
import numpy as np
from scipy.special import i0e
from .constants import wavelength


def regolith_permittivity(f_hz, rho=1.6, S=19.0):
    """Complex relative permittivity eps' - j eps'' (engineering sign)."""
    ep = 1.919 ** rho
    tand = 10 ** ((0.0272 * f_hz / 1e9 + 0.2967) * rho + 0.027 * S - 3.058)
    return ep * (1 - 1j * tand), ep, tand


def fresnel(psi, eps):
    """Fresnel reflection coefficients for grazing angle psi (rad).

    Returns (Gamma_H, Gamma_V): horizontal (TE) and vertical (TM) polarization.
    """
    s = np.sin(psi)
    c2 = np.cos(psi) ** 2
    root = np.sqrt(eps - c2)
    gh = (s - root) / (s + root)
    gv = (eps * s - root) / (eps * s + root)
    return gh, gv


def roughness_factor(psi, sigma_h, f_hz):
    """Specular reduction factor of a rough surface (Boithias / Miller-Brown):
    rho_s = exp(-2 g^2) I0(2 g^2) with g = 2 pi sigma sin(psi)/lambda.
    """
    g = 2 * np.pi * sigma_h * np.sin(psi) / wavelength(f_hz)
    x = 2 * g ** 2
    # exp(-x) I0(x) = i0e(x) (numerically stable)
    return i0e(x)


def rayleigh_limit(psi, f_hz):
    """Rayleigh smoothness criterion: surface considered smooth if the rms
    height is below lambda / (8 sin psi)."""
    return wavelength(f_hz) / (8 * np.sin(psi))


def tilted_facet_reflection(psi, eps, chi):
    """Reflection matrix (co- and cross-polar) for a reflecting facet whose
    normal is rotated by chi (rad) about the path axis (side slope).

    Incident field in the global (V, H) basis is rotated by chi into the local
    plane of incidence, reflected with (Gamma_V, Gamma_H), and rotated back.
    Returns (r_vv, r_hv): co-polar and cross-polar (V->H) coefficients for a
    vertically polarized incident wave.
    """
    gh, gv = fresnel(psi, eps)
    c, s = np.cos(chi), np.sin(chi)
    r_vv = gv * c ** 2 + gh * s ** 2
    r_hv = (gv - gh) * s * c
    return r_vv, r_hv
