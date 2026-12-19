"""Two-ray (direct + regolith-reflected) channel over the airless Moon."""
import numpy as np
from .constants import C0, F_C, BW, R_MOON, wavelength
from .geometry import two_ray
from .regolith import regolith_permittivity, fresnel, roughness_factor


def reflection_coefficient(psi, f=F_C, pol="V", rho=1.6, S=19.0, sigma_h=0.05):
    eps, _, _ = regolith_permittivity(f, rho, S)
    gh, gv = fresnel(psi, eps)
    g = gv if pol == "V" else gh
    return g * roughness_factor(psi, sigma_h, f)


def two_ray_response(d, h1, h2, freqs, pol="V", rho=1.6, S=19.0, sigma_h=0.05,
                     ant_disc=None, a=R_MOON):
    """Complex channel gain normalized to free space, H(f) = 1 + G D e^{-j2pi f tau}.

    ant_disc: optional callable(angle_rad) -> amplitude factor of the antenna
    pattern towards the reflected ray (applied at both ends).
    Returns (H, info) or (None, None) beyond the horizon.
    """
    g = two_ray(d, h1, h2, a)
    if g is None:
        return None, None
    psi, delta, D = g["psi"], g["delta"], g["D"]
    tau = delta / C0
    freqs = np.atleast_1d(freqs)
    gam = np.array([reflection_coefficient(psi, f, pol, rho, S, sigma_h)
                    for f in freqs])
    disc = 1.0
    if ant_disc is not None:
        # antennas boresighted on the direct ray: the reflected ray leaves
        # terminal 1 at (psi + theta_d) and arrives at terminal 2 at
        # (psi - theta_d) below boresight, theta_d the direct-ray elevation
        th_d = np.arctan((h2 - h1) / d)
        disc = ant_disc(psi + th_d) * ant_disc(abs(psi - th_d))
    H = 1 + disc * D * gam * np.exp(-2j * np.pi * freqs * tau)
    info = dict(g, tau=tau, gamma=gam, disc=disc)
    return H, info


def dish_pattern(diam, f=F_C):
    """Amplitude pattern of a uniformly illuminated circular aperture with a
    cosine taper approximation: returns callable(theta)."""
    from scipy.special import j1
    lam = wavelength(f)

    def pat(theta):
        u = np.pi * diam / lam * np.sin(theta)
        u = np.where(np.abs(u) < 1e-9, 1e-9, u)
        return np.abs(2 * j1(u) / u)
    return pat


def inband_ripple_db(d, h1, h2, f0=F_C, bw=BW, **kw):
    """Peak-to-peak amplitude variation (dB) of the two-ray response across
    the channel bandwidth, and the mean gain (dB)."""
    f = np.linspace(f0 - bw / 2, f0 + bw / 2, 201)
    H, info = two_ray_response(d, h1, h2, f, **kw)
    if H is None:
        return np.nan, np.nan
    m = 20 * np.log10(np.abs(H) + 1e-12)
    return m.max() - m.min(), 10 * np.log10(np.mean(np.abs(H) ** 2))


def post_equalizer_sir(H, fb, n_taps, rs, rolloff, snr_db=45.0):
    """Signal-to-residual-distortion ratio (dB) after a least-squares
    fractionally spaced (T/2) linear equalizer with n_taps taps, fitted over
    the channel band fb (offsets from the carrier, Hz) with raised-cosine
    spectral weighting. The target is a flat response at the mean channel
    gain. A small ridge term at snr_db limits noise enhancement."""
    T = 1.0 / rs
    a = np.abs(fb)
    f1 = (1 - rolloff) * rs / 2
    w = np.where(a <= f1, 1.0, 0.5 * (1 + np.cos(np.pi / (rolloff * rs) * np.clip(a - f1, 0, None))))
    w = np.where(a > (1 + rolloff) * rs / 2, 0.0, w)
    k = np.arange(n_taps) - (n_taps - 1) / 2
    E = np.exp(-2j * np.pi * fb[:, None] * k[None, :] * T / 2)
    A = (H[:, None] * E) * np.sqrt(w)[:, None]
    b = np.sqrt(w) * np.mean(H)
    n0 = 10 ** (-snr_db / 10) * np.mean(np.abs(H) ** 2)
    R = A.conj().T @ A + n0 * np.sum(w) * np.eye(n_taps)
    c = np.linalg.solve(R, A.conj().T @ b)
    err = A @ c - b
    return 10 * np.log10(np.sum(np.abs(b) ** 2) / np.sum(np.abs(err) ** 2))
