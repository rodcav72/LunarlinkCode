"""Physical constants and reference parameters.

Reference system parameters follow Report ITU-R SA.2553-0 (2025), lunar surface
backhaul: 27.5-28.35 GHz, 250 MHz channel, 42.5 dBi antennas, vertical
polarization, up to 1 Gbit/s; stationary terminals with antennas 16-50 m above
ground. The lunar radius is the value used in Rec. ITU-R P.2170-0.
"""
import numpy as np

C0 = 299_792_458.0          # m/s
KB = 1.380649e-23           # J/K
T0 = 290.0                  # K, reference noise temperature
R_MOON = 1_737_400.0        # m, ITU-R P.2170 (physical radius, no refraction)

# --- reference backhaul (ITU-R SA.2553) ---
F_C = 27.925e9              # Hz, centre of 27.5-28.35 GHz
BW = 250e6                  # Hz, channel bandwidth
G_ANT_DBI = 42.5            # dBi
ROLLOFF = 0.35              # RRC roll-off assumed in this work
RS = BW / (1 + ROLLOFF)     # symbol rate, ~185 Mbaud


def wavelength(f=F_C):
    return C0 / f


def db(x):
    return 10 * np.log10(x)


def undb(x):
    return 10 ** (np.asarray(x) / 10.0)


def dish_diameter(g_dbi, f=F_C, eff=0.6):
    """Parabolic-dish diameter giving gain g_dbi with aperture efficiency eff."""
    return wavelength(f) / np.pi * np.sqrt(undb(g_dbi) / eff)


def dish_gain_dbi(diam, f=F_C, eff=0.6):
    return db(eff * (np.pi * diam / wavelength(f)) ** 2)


def beamwidth_deg(diam, f=F_C):
    """Approximate half-power beamwidth of a parabolic dish (70 lambda/D)."""
    return 70.0 * wavelength(f) / diam
