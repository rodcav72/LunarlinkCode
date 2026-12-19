"""Synthetic cratered terrain and path-profile analysis.

The terrain is a statistical stand-in for a LOLA digital elevation model:
a self-affine background (power-law spectrum) plus a crater population with
a cumulative size-frequency distribution N(>D) = c D^-q (q ~ 2 for small
craters in equilibrium on the highlands). Crater shape follows a parabolic
bowl with a raised rim and an exponential ejecta blanket (Fassett & Thomson,
Pike). It is not a site-specific model; site studies require real DEMs.
"""
import numpy as np
from .constants import R_MOON, wavelength, F_C


def fractal_surface(n, dx, hurst=0.9, rms=20.0, rng=None):
    rng = rng or np.random.default_rng(0)
    kx = np.fft.fftfreq(n, dx)
    k = np.sqrt(kx[:, None] ** 2 + kx[None, :] ** 2)
    k[0, 0] = np.inf
    amp = k ** (-(hurst + 1))
    amp[0, 0] = 0
    ph = np.exp(2j * np.pi * rng.random((n, n)))
    z = np.real(np.fft.ifft2(amp * ph))
    return z / z.std() * rms


def add_craters(z, dx, density_1km=None, q=2.0, dmin=40.0, dmax=4000.0,
                depth_ratio=(0.08, 0.2), rng=None):
    """Add craters with cumulative SFD N(>D) per km^2 = c (D/1 km)^-q."""
    rng = rng or np.random.default_rng(1)
    n = z.shape[0]
    L = n * dx
    area_km2 = (L / 1e3) ** 2
    c = density_1km if density_1km is not None else 0.05   # craters >1 km per km^2
    Nmin = c * (dmin / 1e3) ** (-q) * area_km2
    Nmax = c * (dmax / 1e3) ** (-q) * area_km2
    ncr = rng.poisson(Nmin - Nmax)
    ncr = min(ncr, 200000)
    # sample diameters from truncated power law
    u = rng.random(ncr)
    D = (dmin ** -q - u * (dmin ** -q - dmax ** -q)) ** (-1 / q)
    D = np.sort(D)[::-1]
    yy, xx = np.mgrid[0:n, 0:n] * dx
    for Di in D:
        cx, cy = rng.random(2) * L
        R = Di / 2
        h = Di * rng.uniform(*depth_ratio)          # depth (degraded craters shallower)
        rim = 0.036 * Di * (h / (0.2 * Di))
        r_ext = 3 * R
        i0, i1 = int(max(0, (cy - r_ext) / dx)), int(min(n, (cy + r_ext) / dx + 1))
        j0, j1 = int(max(0, (cx - r_ext) / dx)), int(min(n, (cx + r_ext) / dx + 1))
        if i1 <= i0 or j1 <= j0:
            continue
        rr = np.hypot(xx[i0:i1, j0:j1] - cx, yy[i0:i1, j0:j1] - cy) / R
        prof = np.where(rr <= 1, -h + (h + rim) * rr ** 2,
                        rim * np.exp(-3.0 * (rr - 1)))
        prof = np.where(rr > 3, 0.0, prof)
        z[i0:i1, j0:j1] += prof
    return z


def make_terrain(n=1024, dx=20.0, seed=0, rms=15.0, hurst=0.85, crater_c=0.05):
    rng = np.random.default_rng(seed)
    z = fractal_surface(n, dx, hurst, rms, rng)
    z = add_craters(z, dx, crater_c, rng=rng)
    return z


def bilinear(z, dx, x, y):
    n = z.shape[0]
    fx, fy = x / dx, y / dx
    j = np.clip(np.floor(fx).astype(int), 0, n - 2)
    i = np.clip(np.floor(fy).astype(int), 0, n - 2)
    tx, ty = fx - j, fy - i
    return ((1 - tx) * (1 - ty) * z[i, j] + tx * (1 - ty) * z[i, j + 1]
            + (1 - tx) * ty * z[i + 1, j] + tx * ty * z[i + 1, j + 1])


def profile(z, dx, p1, p2, step=None):
    step = step or dx / 2
    d = np.hypot(p2[0] - p1[0], p2[1] - p1[1])
    m = max(int(d / step), 2)
    s = np.linspace(0, 1, m + 1)
    x = p1[0] + s * (p2[0] - p1[0])
    y = p1[1] + s * (p2[1] - p1[1])
    dist = s * d
    # earth (moon) curvature bulge relative to the chord
    bulge = dist * (d - dist) / (2 * R_MOON)
    return dist, bilinear(z, dx, x, y) + bulge


def knife_edge_loss_db(nu):
    """ITU-R P.526 single knife-edge approximation J(nu)."""
    nu = np.asarray(nu, float)
    J = 6.9 + 20 * np.log10(np.sqrt((nu - 0.1) ** 2 + 1) + nu - 0.1)
    return np.where(nu > -0.78, J, 0.0)


def _nu(dist, ground, h_tx, h_rx, lam, i0, i1):
    """Fresnel-Kirchhoff parameter of every interior point between indices
    i0 and i1 relative to the line joining the end points (heights include
    masts at the true ends only)."""
    d = dist[i1] - dist[i0]
    hs = ground[i0] + (h_tx if i0 == 0 else 0.0)
    he = ground[i1] + (h_rx if i1 == len(dist) - 1 else 0.0)
    idx = np.arange(i0 + 1, i1)
    if idx.size == 0:
        return idx, np.array([])
    d1 = dist[idx] - dist[i0]
    d2 = d - d1
    line = hs + (he - hs) * d1 / d
    hcl = ground[idx] - line
    nu = hcl * np.sqrt(2 * d / (lam * d1 * d2))
    return idx, nu


def deygout_loss_db(dist, ground, h_tx, h_rx, f=F_C, depth=3, min_sep=200.0):
    """Deygout multiple knife-edge diffraction loss (dB), up to `depth`
    recursion levels; secondary edges closer than min_sep (m) to a chosen edge
    are ignored. Returns (loss_dB, nu_main, los_clear) where los_clear
    means the 0.6 first Fresnel zone is unobstructed (nu_max < -0.8)."""
    lam = wavelength(f)

    def rec(i0, i1, lev):
        idx, nu = _nu(dist, ground, h_tx, h_rx, lam, i0, i1)
        # secondary edges must be distinct obstacles: discard samples closer than
        # min_sep to an edge already chosen (adjacent samples of the same ridge)
        keep = np.ones(idx.size, bool)
        if i0 > 0:
            keep &= (dist[idx] - dist[i0]) >= min_sep
        if i1 < len(dist) - 1:
            keep &= (dist[i1] - dist[idx]) >= min_sep
        idx, nu = idx[keep], nu[keep]
        if idx.size == 0:
            return 0.0, -np.inf
        k = np.argmax(nu)
        L = float(knife_edge_loss_db(nu[k]))
        if lev < depth and L > 0:
            L += rec(i0, idx[k], lev + 1)[0] + rec(idx[k], i1, lev + 1)[0]
        return L, nu[k]

    L, numax = rec(0, len(dist) - 1, 1)
    return L, numax, numax < -0.8


def los_statistics(z, dx, distances, h_mast, n_paths=300, f=F_C, seed=3):
    """Monte Carlo over random path placements on the synthetic terrain.

    Returns arrays (p_clear, p_geometric_los, median_loss_dB, p90_loss_dB)
    for each distance: p_clear = 0.6 Fresnel clearance; geometric LOS = nu<0.
    """
    rng = np.random.default_rng(seed)
    n = z.shape[0]
    L = n * dx
    out = []
    for d in distances:
        clear = geo = 0
        losses = []
        for _ in range(n_paths):
            th = rng.random() * 2 * np.pi
            m = d / 2 + 50
            cx, cy = rng.uniform(m, L - m, 2)
            p1 = (cx - d / 2 * np.cos(th), cy - d / 2 * np.sin(th))
            p2 = (cx + d / 2 * np.cos(th), cy + d / 2 * np.sin(th))
            dist, gr = profile(z, dx, p1, p2)
            loss, numax, ok = deygout_loss_db(dist, gr, h_mast, h_mast, f)
            clear += ok
            geo += numax < 0
            losses.append(loss)
        losses = np.array(losses)
        out.append((clear / n_paths, geo / n_paths, np.median(losses),
                    np.percentile(losses, 90)))
    return np.array(out)
