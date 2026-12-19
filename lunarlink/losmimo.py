"""Line-of-sight MIMO channel with exact spherical wavefronts and an optional
specular ground image (regolith reflection).

Coordinates: x along the link, y horizontal transverse, z vertical. Terminal 1
at x = 0, terminal 2 at x = R. The channel is normalized so that a single
element pair in free space has unit gain (equal per-element gain convention).
"""
import numpy as np
from .constants import F_C, wavelength
from .regolith import regolith_permittivity, fresnel, roughness_factor


def optimal_spacing(R, N=2, f=F_C, d_other=None):
    """Optimal uniform spacing for N x N ULAs broadside: d1 d2 = lambda R / N."""
    lam = wavelength(f)
    if d_other is None:
        return np.sqrt(lam * R / N)
    return lam * R / (N * d_other)


def ula(N, d, h, orient="h", x=0.0, rot=0.0):
    """Element positions of an N-element ULA centred at height h.

    orient: 'h' (horizontal, along y) or 'v' (vertical, along z).
    rot: rotation (rad) of a horizontal array about z (misalignment).
    """
    off = (np.arange(N) - (N - 1) / 2) * d
    P = np.zeros((N, 3))
    P[:, 0] = x
    if orient == "h":
        P[:, 1] = off * np.cos(rot)
        P[:, 0] = x + off * np.sin(rot)
        P[:, 2] = h
    else:
        P[:, 2] = h + off
    return P


def channel_sphere(Ptx, Prx, f=F_C, pol="V", rho=1.6, S=6.0, sigma_h=0.02,
                   ant_disc=None, normalize_to=None, a=None):
    """Channel matrix with the regolith reflection computed per element pair
    over a spherical Moon (Sec. II model): reflection point from the cubic,
    effective heights, divergence factor, Fresnel and roughness factors and,
    optionally, the antenna pattern towards the reflected ray.
    Arrays are assumed broadside to the link along x."""
    from .geometry import two_ray
    from .constants import R_MOON
    a = R_MOON if a is None else a
    lam = wavelength(f); k = 2 * np.pi / lam
    diff = Prx[:, None, :] - Ptx[None, :, :]
    r = np.linalg.norm(diff, axis=2)
    R0 = normalize_to if normalize_to is not None else np.mean(r)
    Hd = (R0 / r) * np.exp(-1j * k * r)
    eps, _, _ = regolith_permittivity(f, rho, S)
    H = Hd.copy()
    for i in range(Prx.shape[0]):
        for j in range(Ptx.shape[0]):
            dist = np.hypot(Prx[i, 0] - Ptx[j, 0], Prx[i, 1] - Ptx[j, 1])
            g = two_ray(dist, Ptx[j, 2], Prx[i, 2], a)
            if g is None:
                continue
            gh, gv = fresnel(g["psi"], eps)
            gam = (gv if pol == "V" else gh) * roughness_factor(g["psi"], sigma_h, f)
            disc = 1.0
            if ant_disc is not None:
                th_d = np.arctan((Prx[i, 2] - Ptx[j, 2]) / dist)
                disc = ant_disc(g["psi"] + th_d) * ant_disc(abs(g["psi"] - th_d))
            H[i, j] = Hd[i, j] * (1 + disc * g["D"] * gam * np.exp(-1j * k * g["delta"]))
    return H * np.exp(1j * k * R0)


def channel(Ptx, Prx, f=F_C, ground=False, pol="V", rho=1.6, S=19.0,
            sigma_h=0.05, normalize_to=None):
    """Channel matrix H (Nr x Nt) between element positions.

    With ground=True a specular image (z -> -z) is added for each element
    pair with the Fresnel coefficient at its own grazing angle.
    """
    lam = wavelength(f)
    k = 2 * np.pi / lam
    diff = Prx[:, None, :] - Ptx[None, :, :]
    r = np.linalg.norm(diff, axis=2)
    R0 = normalize_to if normalize_to is not None else np.mean(r)
    H = (R0 / r) * np.exp(-1j * k * r)
    if ground:
        img = Ptx.copy()
        img[:, 2] = -img[:, 2]
        diff2 = Prx[:, None, :] - img[None, :, :]
        r2 = np.linalg.norm(diff2, axis=2)
        horiz = np.linalg.norm(diff2[:, :, :2], axis=2)
        psi = np.arctan2(Prx[:, None, 2] + Ptx[None, :, 2], horiz)
        eps, _, _ = regolith_permittivity(f, rho, S)
        gh, gv = fresnel(psi, eps)
        gam = (gv if pol == "V" else gh) * roughness_factor(psi, sigma_h, f)
        H = H + gam * (R0 / r2) * np.exp(-1j * k * r2)
    # remove the common phase of the direct path (irrelevant)
    return H * np.exp(1j * k * R0)


def eig_gains(H):
    s = np.linalg.svd(H, compute_uv=False)
    return s ** 2


def zf_loss_db(H):
    """Mean ZF noise-enhancement loss (dB) per stream relative to an ideal
    orthogonal channel with H^H H = Nr I (equal per-element gain)."""
    Nr, Nt = H.shape
    G = H.conj().T @ H
    try:
        Ginv = np.linalg.inv(G)
    except np.linalg.LinAlgError:
        return np.inf
    enh = np.real(np.diag(Ginv)) * Nr
    return 10 * np.log10(np.mean(enh))


def zf_loss_worst_db(H):
    Nr, Nt = H.shape
    Ginv = np.linalg.inv(H.conj().T @ H)
    return 10 * np.log10(np.max(np.real(np.diag(Ginv))) * Nr)


def capacity(H, snr_lin, equal_power=True):
    """Capacity (bit/s/Hz) with total transmit SNR snr_lin (per-element-pair
    reference) shared equally among Nt antennas."""
    Nr, Nt = H.shape
    lam = eig_gains(H)
    return np.sum(np.log2(1 + snr_lin / Nt * lam))


def twobytwo_phase(d1, d2, R, f=F_C):
    """Phase parameter phi = pi d1 d2/(lambda R) of the 2x2 broadside LoS
    channel; eigenvalues are 2 +/- 2|cos phi|."""
    return np.pi * d1 * d2 / (wavelength(f) * R)
