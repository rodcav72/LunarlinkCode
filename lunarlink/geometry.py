"""Two-ray geometry over a smooth airless sphere (no refraction, k = 1)."""
import numpy as np
from .constants import R_MOON


def horizon(h, a=R_MOON):
    """Distance to the radio horizon from height h (m) above a smooth sphere."""
    return np.sqrt(2 * a * h + h ** 2)


def max_los(h1, h2, a=R_MOON):
    return horizon(h1, a) + horizon(h2, a)


def reflection_point(d, h1, h2, a=R_MOON):
    """Ground distance d1 from terminal 1 to the specular point (Reed-Russell
    cubic). Returns None if the path is beyond the smooth-sphere horizon."""
    if d >= max_los(h1, h2, a):
        return None
    coeffs = [2.0, -3.0 * d, d ** 2 - 2 * a * (h1 + h2), 2 * a * h1 * d]
    roots = np.roots(coeffs)
    roots = roots[np.isreal(roots)].real
    roots = roots[(roots > 0) & (roots < d)]
    if roots.size == 0:
        return None
    # the physical root gives d1 closest to the flat-earth value d h1/(h1+h2)
    d1f = d * h1 / (h1 + h2)
    return roots[np.argmin(np.abs(roots - d1f))]


def two_ray(d, h1, h2, a=R_MOON):
    """Two-ray parameters over a sphere.

    Returns dict with d1, d2, effective heights, grazing angle psi (rad),
    path difference delta (m) and divergence factor D. None beyond horizon or
    when the effective heights become non-positive.
    """
    d1 = reflection_point(d, h1, h2, a)
    if d1 is None:
        return None
    d2 = d - d1
    h1e = h1 - d1 ** 2 / (2 * a)
    h2e = h2 - d2 ** 2 / (2 * a)
    if h1e <= 0 or h2e <= 0:
        return None
    psi = np.arctan((h1e + h2e) / d)
    delta = 2 * h1e * h2e / d
    D = 1.0 / np.sqrt(1 + 2 * d1 * d2 / (a * d * np.tan(psi)))
    return dict(d1=d1, d2=d2, h1e=h1e, h2e=h2e, psi=psi, delta=delta, D=D)


def fresnel_radius(d1, d2, lam, n=1):
    return np.sqrt(n * lam * d1 * d2 / (d1 + d2))
