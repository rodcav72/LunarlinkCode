"""lunarlink — analysis toolkit for energy-efficient fixed point-to-point radio
links on the lunar surface (SISO vs dual-polarization vs LoS-MIMO).

Modules
-------
constants   physical constants and reference system parameters (ITU-R SA.2553)
regolith    complex permittivity of lunar regolith (ITU-R P.2170 Part C) and
            Fresnel reflection with roughness and facet tilt (depolarization)
geometry    radio horizon and two-ray geometry over a smooth airless sphere
channel     two-ray frequency response, flat-fading validity metrics
losmimo     LoS-MIMO channel matrices with spherical waves and ground image
energy      transceiver power-consumption model and required-SNR model
terrain     synthetic cratered terrain and path-profile diffraction analysis
costbenefit architecture comparison and decision maps
"""
