"""Power-consumption model of a bidirectional fixed point-to-point link and
the required-SNR model with an implementation (EVM) floor.

All powers in watts. The link is symmetric and full duplex (FDD): each
terminal has N_tx = N_rx = n_chains transmit and receive chains.

Model summary (Chapter 6 of the monograph):

  per-stream required effective SNR   g_req = Gamma (2^eta - 1)
  implementation floor                1/g_fl = sum_i 1/g_i   (PN, PA, IQ, ADC,
                                      XPD for dual-pol, residual MIMO coupling)
  required thermal SNR                g_th = 1/(1/g_req - 1/g_fl)  (inf if
                                      g_req >= g_fl)
  radiated power (total, per terminal) P_rad = g_th N0 B FSPL/(Gt Gr) / s_arch
                                      with s_arch the per-stream SNR scaling of
                                      the architecture (see ARCH)
  terminal DC power                   P_term = [chains + synths + baseband]/eta_dc
                                      + thermal make-up power
"""
from dataclasses import dataclass, field, replace
from functools import lru_cache
import numpy as np
from .constants import KB, T0, C0, F_C, BW, ROLLOFF, G_ANT_DBI, db, undb, wavelength


# --------------------------------------------------------------------------
# Power amplifier: distortion and efficiency evaluated on a real waveform
# --------------------------------------------------------------------------
def _rrc(beta, sps, span):
    t = np.arange(-span * sps, span * sps + 1) / sps
    h = np.zeros_like(t)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-12:
            h[i] = 1 - beta + 4 * beta / np.pi
        elif abs(abs(ti) - 1 / (4 * beta)) < 1e-9:
            h[i] = beta / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * beta))
                                       + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta)))
        else:
            h[i] = (np.sin(np.pi * ti * (1 - beta)) + 4 * beta * ti * np.cos(np.pi * ti * (1 + beta))) / \
                   (np.pi * ti * (1 - (4 * beta * ti) ** 2))
    return h / np.sqrt(np.sum(h ** 2))


@lru_cache(maxsize=8)
def reference_waveform(beta=ROLLOFF, M=64, n=40000, sps=4, seed=1):
    rng = np.random.default_rng(seed)
    m = int(np.sqrt(M))
    lv = 2 * np.arange(m) - (m - 1)
    a = rng.choice(lv, n) + 1j * rng.choice(lv, n)
    a /= np.sqrt(np.mean(np.abs(a) ** 2))
    up = np.zeros(n * sps, complex)
    up[::sps] = a
    x = np.convolve(up, _rrc(beta, sps, 12), mode="same")
    x = x[200:-200]
    return x / np.sqrt(np.mean(np.abs(x) ** 2))


def papr_db(x, q=1e-4):
    p = np.abs(x) ** 2
    return db(np.quantile(p, 1 - q) / np.mean(p))


def rapp(x, A, p):
    r = np.abs(x)
    return x / (1 + (r / A) ** (2 * p)) ** (1 / (2 * p))


def eta_classab(xn, eta_max):
    """Instantaneous drain efficiency of an ideal class-B-like stage vs
    normalized output amplitude xn = |y|/sqrt(Psat)."""
    return eta_max * np.clip(xn, 1e-6, 1)


def eta_doherty(xn, eta_max):
    """Ideal symmetric two-way Doherty (peak efficiency at 6 dB back-off)."""
    xn = np.clip(xn, 1e-6, 1)
    rel = np.where(xn <= 0.5, 2 * xn, 2 * xn ** 2 / (3 * xn - 1))
    return eta_max * rel


@lru_cache(maxsize=64)
def pa_operating_point(ibo_db, p=2.0, pa="classab", eta_max=0.30, beta=ROLLOFF):
    """Return (obo_db, sdr_db, avg_efficiency) of a Rapp PA driven by the
    reference waveform at input back-off ibo_db (relative to the input
    amplitude that would produce saturated output in the linear model)."""
    x = reference_waveform(beta)
    A = 1.0
    xin = x * A * 10 ** (-ibo_db / 20)
    y = rapp(xin, A, p)
    alpha = np.vdot(xin, y) / np.vdot(xin, xin)
    e = y - alpha * xin
    sdr = db(np.mean(np.abs(alpha * xin) ** 2) / np.mean(np.abs(e) ** 2))
    pout = np.mean(np.abs(y) ** 2)
    obo = db(A ** 2 / pout)
    xn = np.abs(y) / A
    eta_fun = eta_doherty if pa == "doherty" else eta_classab
    pdc = np.mean(np.abs(y) ** 2 / eta_fun(xn, eta_max))
    return obo, sdr, pout / pdc


def pa_table(p=2.0, pa="classab", eta_max=0.30, ibo=np.arange(-2, 20.01, 0.5)):
    rows = [pa_operating_point(float(i), p, pa, eta_max) for i in ibo]
    return np.array(ibo), np.array(rows)


# --------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------
@dataclass
class HWParams:
    """Hardware power figures (W) and implementation-floor terms (dB).

    Default values represent radiation-tolerant, commercially derived parts
    available in 2025-2026 (see Appendix D for sources and ranges)."""
    # RF/analog per chain
    p_tx_rf: float = 0.6        # upconverter, driver, Tx IF/filters
    p_rx_rf: float = 0.5        # LNA, downconverter, Rx IF/AGC
    p_dac: float = 1.0          # dual (I/Q) DAC ~0.5-1 GS/s incl. interface
    p_adc: float = 1.0          # dual (I/Q) ADC ~0.5-1 GS/s incl. interface
    conv_ref_bw: float = 250e6  # bandwidth at which p_dac/p_adc are quoted
    conv_min_frac: float = 0.3  # converter power floor (fraction) at low rates
    p_synth: float = 2.15       # one PLL synthesizer at 27.9 GHz, doubler on, one output: 650 mA x 3.3 V (LMX2624-SP, SNAS849B)
    synth_per_chain: bool = False  # True: each chain has its own Tx and Rx LO
    # PA
    pa_class: str = "classab"
    pa_eta_max: float = 0.30
    pa_rapp_p: float = 2.0
    pa_psat_dbm: float = 33.0   # saturated output per PA (single GaN MMIC)
    pa_quiescent: float = 0.3   # bias/control overhead per PA
    # Baseband
    p_bb0: float = 4.0          # modem FPGA/ASIC static + controller
    p_bb_stream: float = 0.6    # per spatial/polarization stream (lanes, filters)
    e_bit_fec: float = 100e-12  # J/bit decoding+encoding (rad-hard FPGA class)
    e_cmac: float = 20e-12      # J per complex MAC (equalizer/MIMO detector)
    eq_taps: int = 11           # taps per equalizer branch (flat channel)
    eta_dcdc: float = 0.80       # two stages: isolated 28 V module (~87%) x rad-hard POL buck (~91%)
    # Implementation floor (per stream, dB)
    snr_pn_db: float = 40.0     # residual phase noise, shared LO, after CPR
    pn_penalty_indep_db: float = 2.0  # extra with independent LOs per chain
    snr_iq_db: float = 45.0     # residual IQ imbalance after compensation
    snr_adc_db: float = 45.0    # quantization + clipping + jitter
    xpd_db: float = 30.0        # antenna XPD (dual polarization; no XPIC in this work)
    mimo_residual_db: float = 40.0  # residual inter-stream (estimation/geometry)
    # Coding
    gap_db: float = 2.5         # gap to AWGN capacity of BICM-LDPC at target BER
    eta_max_stream: float = 11.0  # max bit/symbol per stream (4096-QAM, r~0.92)
    # Thermal
    p_min_enclosure: float = 4.0  # minimum dissipation per enclosure at night
    f_night: float = 0.25       # night (shadow) fraction at the site
    duty: float = 1.0           # fraction of time the link carries traffic
    p_keepalive: float = 1.0    # supervisory controller + wake-up receiver per enclosure when idle


@dataclass
class LinkParams:
    distance_m: float = 10e3
    f_hz: float = F_C
    bw_hz: float = BW
    rolloff: float = ROLLOFF
    g_ant_dbi: float = G_ANT_DBI  # per element (equal-element convention)
    nf_db: float = 5.0
    misc_loss_db: float = 3.0     # pointing, radome, waveguide, ageing
    fade_margin_db: float = 3.0   # static multipath (ground ray) margin
    max_array_m: float = 20.0     # largest feasible array span (crossbar/masts)
    aperture: str = "element"     # 'element' (equal per-element gain) or 'total'


# Architectures: streams, chains per terminal, enclosures, power split factor
ARCH = {
    "SISO":    dict(Ns=1, chains=1, enclosures=1, npol=1, nsp=1, label="SISO"),
    "DP":      dict(Ns=2, chains=2, enclosures=1, npol=2, nsp=1, label="Dual-pol"),
    "MIMO2":   dict(Ns=2, chains=2, enclosures=2, npol=1, nsp=2, label="LoS-MIMO 2x2"),
    "MIMO4":   dict(Ns=4, chains=4, enclosures=4, npol=1, nsp=4, label="LoS-MIMO 4x4"),
    "DPMIMO2": dict(Ns=4, chains=4, enclosures=2, npol=2, nsp=2, label="Dual-pol 2x2 LoS-MIMO"),
}


def fspl_db(d, f):
    return db((4 * np.pi * d * f / C0) ** 2)


def noise_w(bw, nf_db):
    return KB * T0 * bw * undb(nf_db)


def symbol_rate(link):
    return link.bw_hz / (1 + link.rolloff)


def los_mimo_geometry_loss_db(arch, link):
    """ZF loss of the spatial array when the optimal spacing exceeds the
    feasible span; 0 dB otherwise. Uses the exact spherical-wave channel."""
    a = ARCH[arch]
    nsp = a["nsp"]
    if nsp == 1:
        return 0.0, 0.0
    from .losmimo import ula, channel, zf_loss_db, optimal_spacing
    d_opt = optimal_spacing(link.distance_m, nsp, link.f_hz)
    span_opt = d_opt * (nsp - 1)
    d = d_opt if span_opt <= link.max_array_m else link.max_array_m / (nsp - 1)
    Pt = ula(nsp, d, 0.0, "h", 0.0)
    Pr = ula(nsp, d, 0.0, "h", link.distance_m)
    H = channel(Pt, Pr, link.f_hz)
    return zf_loss_db(H), d


def stream_snr_scale(arch, link):
    """Per-stream SNR relative to SISO with the same total radiated power,
    before geometric ZF loss.

    Dual polarization splits power over two streams with the same antennas:
    1/2. A spatial N x N array with equal per-element gain recovers the split
    through receive array gain: 1. With equal total aperture each element has
    1/N of the aperture at both ends: 1/N^2. Dual-pol spatial combines both.
    """
    a = ARCH[arch]
    s = 1.0 / a["npol"]
    if a["nsp"] > 1 and link.aperture == "total":
        s /= a["nsp"] ** 2
    return s


def floor_db(arch, hw, obo_sdr_db):
    a = ARCH[arch]
    pn = hw.snr_pn_db - (hw.pn_penalty_indep_db if (a["nsp"] > 1) else 0.0)
    terms = [pn, obo_sdr_db, hw.snr_iq_db, hw.snr_adc_db]
    if arch == "DP" or arch == "DPMIMO2":
        terms.append(hw.xpd_db)
    if a["nsp"] > 1:
        terms.append(hw.mimo_residual_db)
    return -db(np.sum(undb(-np.array(terms))))


def evaluate(arch, rate_bps, link=None, hw=None, return_all=False):
    """Minimum total link DC power (W, both terminals) for architecture arch
    at net rate rate_bps. Optimizes the PA back-off. Returns dict."""
    link = link or LinkParams()
    hw = hw or HWParams()
    a = ARCH[arch]
    Ns, nch = a["Ns"], a["chains"]
    Rs = symbol_rate(link)
    eta = rate_bps / (Ns * Rs)
    out = dict(arch=arch, rate=rate_bps, eta=eta, feasible=False, P=np.inf)
    if eta > hw.eta_max_stream:
        out["why"] = "spectral efficiency"
        return out
    g_req = undb(hw.gap_db) * (2 ** eta - 1)
    geo_loss, d_used = los_mimo_geometry_loss_db(arch, link)
    scale = stream_snr_scale(arch, link) / undb(geo_loss)
    N0B = noise_w(link.bw_hz, link.nf_db)
    pl = fspl_db(link.distance_m, link.f_hz) - 2 * link.g_ant_dbi + link.misc_loss_db + link.fade_margin_db
    best = None
    ibo_grid, tab = pa_table(hw.pa_rapp_p, hw.pa_class, hw.pa_eta_max)
    for ibo, (obo, sdr, eff) in zip(ibo_grid, tab):
        gfl = undb(floor_db(arch, hw, sdr))
        if g_req >= gfl:
            continue
        g_th = 1.0 / (1.0 / g_req - 1.0 / gfl)
        p_rad = g_th * N0B * undb(pl) / scale          # total per terminal
        p_pa_out = p_rad / nch
        p_pa_max = undb(hw.pa_psat_dbm - 30) / undb(obo)  # mean output allowed
        if p_pa_out > p_pa_max:
            continue
        p_pa_dc = p_pa_out / eff + hw.pa_quiescent
        if best is None or p_pa_dc < best[0]:
            best = (p_pa_dc, ibo, obo, sdr, eff, g_th, p_rad, gfl)
    if best is None:
        out["why"] = "floor or PA power"
        return out
    p_pa_dc, ibo, obo, sdr, eff, g_th, p_rad, gfl = best
    # terminal power budget
    n_synth = 2 * nch if hw.synth_per_chain or a["nsp"] > 1 else 2
    # independent heads in spatial MIMO need their own LOs; dual-pol shares
    if a["nsp"] > 1 and a["npol"] == 2:
        n_synth = 2 * a["nsp"]
    cs = max(hw.conv_min_frac, link.bw_hz / hw.conv_ref_bw)
    p_chain = nch * (p_pa_dc + hw.p_tx_rf + hw.p_rx_rf + cs * (hw.p_dac + hw.p_adc))
    p_syn = n_synth * hw.p_synth
    n_mac = Ns * Ns * hw.eq_taps * Rs * 2  # kappa = 2: one MAC for filtering and one for the LMS update per coefficient
    p_bb = hw.p_bb0 + Ns * hw.p_bb_stream + hw.e_bit_fec * rate_bps + hw.e_cmac * n_mac
    p_elec = (p_chain + p_syn + p_bb) / hw.eta_dcdc
    # thermal make-up: each enclosure must dissipate at least p_min at night
    ne = a["enclosures"]
    diss = np.full(ne, (p_elec - p_rad) / ne)
    if ne > 1:
        # baseband lives in enclosure 0; heads carry their chains and LOs
        head = (p_elec - p_bb / hw.eta_dcdc - p_rad) / ne
        diss = np.full(ne, head)
        diss[0] += p_bb / hw.eta_dcdc
    heater_active = hw.f_night * np.sum(np.maximum(0.0, hw.p_min_enclosure - diss))
    p_term_active = p_elec + heater_active
    # idle: keep-alive load per enclosure; its heat counts against P_min at night (heaters on the bus)
    p_term_idle = ne * (hw.f_night * max(hw.p_min_enclosure, hw.p_keepalive) + (1 - hw.f_night) * hw.p_keepalive)
    p_term = hw.duty * p_term_active + (1 - hw.duty) * p_term_idle
    out.update(feasible=True, P=2 * p_term, P_term=p_term, p_rad=p_rad,
               p_pa_dc=p_pa_dc * nch, p_chain=p_chain, p_synth=p_syn, p_bb=p_bb,
               p_heater=heater_active, ibo=ibo, obo=obo, sdr=sdr, pa_eff=eff,
               g_req_db=db(g_req), g_th_db=db(g_th), floor_db=db(gfl),
               geo_loss_db=geo_loss, spacing=d_used, n_synth=n_synth,
               ebit=2 * p_term / rate_bps)
    return out


def best_architecture(rate, link, hw, archs=("SISO", "DP", "MIMO2", "MIMO4", "DPMIMO2")):
    res = {a: evaluate(a, rate, link, hw) for a in archs}
    feas = {a: r for a, r in res.items() if r["feasible"]}
    if not feas:
        return None, res
    win = min(feas, key=lambda a: feas[a]["P"])
    return win, res
