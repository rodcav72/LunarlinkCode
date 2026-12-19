"""LOLA polar digital elevation models (PDS GDR, polar stereographic).

Verified for LDEM_85S_20M.JP2 (PDS LOLA GDR, 15168 x 15168 pixels, 20 m/pixel,
85-90 deg S). Pixel values are unsigned 16-bit; height above the 1737.4 km
reference sphere is (v - 32768) * 0.5 m. Projection (south polar
stereographic, origin at the pole): x = rho sin(lon), y = rho cos(lon),
rho = 2 R tan(pi/4 + lat/2) (lat negative); image column increases with x and
image row increases with -y. Scaling and orientation were checked against the
positions and depths of Shackleton, de Gerlache, Shoemaker, Haworth, Faustini
and Sverdrup craters.
"""
import numpy as np
from .constants import R_MOON

RAW_OFFSET = 32768
RAW_SCALE = 0.5


class PolarDEM:
    def __init__(self, raw, px=20.0):
        self.z = ((raw.astype(np.float32) - RAW_OFFSET) * RAW_SCALE)
        self.n = raw.shape[0]
        self.px = px
        self.c = (self.n - 1) / 2.0

    @classmethod
    def load(cls, path_npy, px=20.0):
        return cls(np.load(path_npy, mmap_mode="r"), px)

    # ---------- coordinates
    @staticmethod
    def ll_to_xy(lat, lon):
        rho = np.abs(2 * R_MOON * np.tan(np.pi / 4 + np.radians(lat) / 2))
        return rho * np.sin(np.radians(lon)), rho * np.cos(np.radians(lon))

    @staticmethod
    def xy_to_ll(x, y):
        rho = np.hypot(x, y)
        lat = -(90 - np.degrees(2 * np.arctan(rho / (2 * R_MOON))))
        lon = np.degrees(np.arctan2(x, y))
        return lat, lon

    def xy_to_rc(self, x, y):
        return self.c - np.asarray(y) / self.px, self.c + np.asarray(x) / self.px

    def rc_to_xy(self, r, c):
        return (np.asarray(c) - self.c) * self.px, (self.c - np.asarray(r)) * self.px

    def height(self, x, y):
        """Bilinear interpolation of height at projected coordinates (m)."""
        r, c = self.xy_to_rc(x, y)
        n = self.n
        i = np.clip(np.floor(r).astype(int), 0, n - 2)
        j = np.clip(np.floor(c).astype(int), 0, n - 2)
        tr, tc = r - i, c - j
        z = self.z
        return ((1 - tr) * (1 - tc) * z[i, j] + (1 - tr) * tc * z[i, j + 1]
                + tr * (1 - tc) * z[i + 1, j] + tr * tc * z[i + 1, j + 1])

    def profile(self, p1, p2, step=None):
        """Profile between projected points p1, p2 (m). Heights include the
        curvature bulge relative to the chord, as in terrain.profile."""
        step = step or self.px / 2
        d = np.hypot(p2[0] - p1[0], p2[1] - p1[1])
        m = max(int(d / step), 2)
        s = np.linspace(0, 1, m + 1)
        x = p1[0] + s * (p2[0] - p1[0])
        y = p1[1] + s * (p2[1] - p1[1])
        dist = s * d
        return dist, self.height(x, y) + dist * (d - dist) / (2 * R_MOON)

    # ---------- sites and visibility
    def peaks(self, radius_m=45e3, window_m=3e3, min_sep_m=6e3, k=14, decim=2):
        """Greedy selection of the k highest local maxima within radius_m of
        the pole, separated by at least min_sep_m."""
        from scipy.ndimage import maximum_filter
        r0 = int(self.c - radius_m / self.px); r1 = int(self.c + radius_m / self.px)
        sub = np.asarray(self.z[r0:r1:decim, r0:r1:decim])
        w = max(3, int(window_m / (self.px * decim)) | 1)
        mx = maximum_filter(sub, size=w)
        ii, jj = np.nonzero(sub == mx)
        rr = r0 + ii * decim; cc = r0 + jj * decim
        x, y = self.rc_to_xy(rr, cc)
        keep = np.hypot(x, y) < radius_m
        x, y, h = x[keep], y[keep], sub[ii[keep], jj[keep]]
        order = np.argsort(-h)
        sel = []
        for o in order:
            if all(np.hypot(x[o] - x[s], y[o] - y[s]) >= min_sep_m for s in sel):
                sel.append(o)
            if len(sel) == k:
                break
        return [(float(x[s]), float(y[s]), float(h[s])) for s in sel]

    def viewshed(self, p0, h_tx, h_rx, rmax=40e3, n_az=1440, step=None):
        """Geometric line-of-sight viewshed from p0 (mast h_tx) to receivers
        of height h_rx, by radial sweep. Returns (az, ranges, visible[n_az, nr])."""
        step = step or self.px
        rng = np.arange(step, rmax, step)
        az = np.linspace(0, 2 * np.pi, n_az, endpoint=False)
        X = p0[0] + np.sin(az)[:, None] * rng[None, :]
        Y = p0[1] + np.cos(az)[:, None] * rng[None, :]
        Z = self.height(X, Y) - rng[None, :] ** 2 / (2 * R_MOON)   # drop below tangent plane
        z0 = float(self.height(np.array(p0[0]), np.array(p0[1]))) + h_tx
        ang_ground = (Z - z0) / rng[None, :]
        ang_target = (Z + h_rx - z0) / rng[None, :]
        horizon = np.maximum.accumulate(ang_ground, axis=1)
        prev = np.concatenate([np.full((n_az, 1), -np.inf), horizon[:, :-1]], axis=1)
        vis = ang_target >= prev
        return az, rng, vis


def jp2_to_npy(jp2_path, npy_path):
    """Decode the PDS JPEG2000 product to a raw uint16 .npy (needs Pillow
    with OpenJPEG; about 20 s and 0.5 GB for LDEM_85S_20M)."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    im = Image.open(jp2_path)
    im.load()
    np.save(npy_path, np.array(im))
