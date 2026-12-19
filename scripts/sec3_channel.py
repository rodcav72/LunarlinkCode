"""Section III (channel) and Table 1 of the paper.

Outputs
  Fig. 2   output/figures/f5_flatness.pdf   two-ray ripple and post-equalizer SIR
  Fig. 3   output/figures/f5_depol.pdf      XPD of the reflected ray vs facet tilt
  Fig. 4   output/figures/f7_ground_col.pdf ground reflection and 2x2 array conditioning
  Table 1  output/tables/t8_linkbudget.tex  reference link budget
  results/channel.json                      numbers quoted in Sections II-III

Usage: python scripts/sec3_channel.py
"""
import numpy as np
import matplotlib.pyplot as plt

from style import C, LS, MK, INK2, W1, W2, WC, save, table, update_json
from lunarlink.constants import (F_C, BW, ROLLOFF, G_ANT_DBI, db, dish_diameter,
                                 beamwidth_deg)
from lunarlink import regolith as rg, channel as ch, losmimo as lm, energy as en

PAT = ch.dish_pattern(dish_diameter(G_ANT_DBI))
OUT = {}


def fig2_flatness():
    """In-band distortion of the static two-ray channel and its removal by a
    short fractionally spaced equalizer."""
    Rs = BW / (1 + ROLLOFF)
    fb = np.linspace(-BW / 2, BW / 2, 401)
    fig, ax = plt.subplots(1, 2, figsize=(W1, 2.6))
    d = np.linspace(1e3, 16e3, 3000)
    for i, h in enumerate((20, 35)):
        rip, gain = [], []
        for dd in d:
            H, _ = ch.two_ray_response(dd, h, h, F_C + fb, rho=1.6, S=6, sigma_h=0.02, ant_disc=PAT)
            if H is None:
                rip.append(np.nan); gain.append(np.nan); continue
            rip.append(20 * np.log10(np.abs(H).max() / np.abs(H).min()))
            gain.append(10 * np.log10(np.mean(np.abs(H) ** 2)))
        rip, gain = np.array(rip), np.array(gain)
        ok = gain >= -3
        ax[0].plot(d / 1e3, np.where(ok, rip, np.nan), color=C[i], ls=LS[i], lw=0.9, label=f"{h} m masts")
    ax[0].set_xlabel("Distance (km)"); ax[0].set_ylabel("Peak-to-peak ripple over 250 MHz (dB)")
    ax[0].set_ylim(0, 8); ax[0].legend(loc="upper right")
    ax[0].set_title("(a) without equalization (gain ≥ −3 dB)", loc="left", fontsize=8)
    taps = [1, 3, 5, 7, 9, 11]
    out = {}
    for i, hmax in enumerate((20, 35, 50)):
        cases = []
        for h in np.linspace(5, hmax, int((hmax - 5) / 0.5) + 1):
            for dd in np.linspace(1e3, 25e3, 97):
                H, _ = ch.two_ray_response(dd, h, h, F_C + fb, rho=1.6, S=6, sigma_h=0.02, ant_disc=PAT)
                if H is None or 10 * np.log10(np.mean(np.abs(H) ** 2)) < -3:
                    continue
                cases.append(H)
        worst = [min(ch.post_equalizer_sir(H, fb, L, Rs, ROLLOFF) for H in cases) for L in taps]
        out[str(hmax)] = worst
        ax[1].plot(taps, worst, color=C[i], ls=LS[i], marker=MK[i], ms=4, label=f"masts ≤ {hmax} m")
    ax[1].axhline(37, color=INK2, lw=0.7, ls=":")
    ax[1].text(1.2, 38.5, "SISO implementation floor", fontsize=6.5, color=INK2)
    ax[1].set_xlabel("T/2-spaced equalizer taps"); ax[1].set_ylabel("Worst residual SIR (dB)")
    ax[1].set_ylim(0, 60); ax[1].set_xticks(taps); ax[1].legend(loc="lower right")
    ax[1].set_title("(b) after a short equalizer", loc="left", fontsize=8)
    fig.tight_layout(); save(fig, "f5_flatness")
    OUT["flatness_worst_sir"] = dict(taps=taps, **out)
    OUT["two_ray_delay_ns"] = {f"{h}m_{dd/1e3:.0f}km": float(info["tau"] * 1e9)
                               for h in (20, 30, 50) for dd in (5e3, 10e3)
                               for H, info in [ch.two_ray_response(dd, h, h, [F_C])] if info}


def fig3_depol():
    psi = np.radians(np.array([0.1, 0.23, 0.5, 1, 2, 5]))
    chi = np.radians(np.linspace(0, 30, 200))
    eps, _, _ = rg.regolith_permittivity(F_C, 1.6, 6)
    fig, ax = plt.subplots(figsize=(W2 + 0.6, 2.5))
    for i, p in enumerate(psi):
        rvv, rhv = rg.tilted_facet_reflection(p, eps, chi)
        ax.plot(np.degrees(chi), 20 * np.log10(np.abs(rvv) / np.maximum(np.abs(rhv), 1e-9)),
                color=C[i], ls=LS[i], label=fr"$\psi$ = {np.degrees(p):.2g}°")
    ax.set_ylim(0, 80); ax.set_xlabel(r"Facet side tilt $\chi$ (deg)")
    ax.set_ylabel("XPD of reflected ray (dB)"); ax.legend(ncol=2, fontsize=6.5)
    fig.tight_layout(); save(fig, "f5_depol")


def fig4_ground():
    R0 = 10e3
    d = lm.optimal_spacing(R0, 2)
    hs = np.linspace(15, 30, 600)
    fig, ax = plt.subplots(2, 1, figsize=(WC, 3.9), sharex=True)
    for i, (orient, lab) in enumerate([("h", "horizontal arrays"), ("v", "vertical arrays")]):
        loss, gain = [], []
        for h in hs:
            hc = h if orient == "h" else h + d / 2
            Pt = lm.ula(2, d, hc, orient, 0); Pr = lm.ula(2, d, hc, orient, R0)
            H = lm.channel_sphere(Pt, Pr, S=6.0, sigma_h=0.02, ant_disc=PAT)
            Hf = lm.channel(Pt, Pr, ground=False)
            g_ = db(np.sum(np.abs(H) ** 2) / np.sum(np.abs(Hf) ** 2))
            zl = lm.zf_loss_db(H)
            loss.append(min(zl + g_, 30) if np.isfinite(zl) else 30)
            gain.append(g_)
        ax[0].plot(hs, gain, color=C[i], ls=LS[i], lw=1.0, label=lab, zorder=3 - i)
        ax[1].plot(hs, loss, color=C[i], ls=LS[i], lw=1.8 if orient == "h" else 0.8, label=lab, zorder=3 - i)
    ax[0].set_ylabel("Gain re. free space (dB)"); ax[0].set_ylim(-12, 7)
    ax[0].set_title("(a) mean power gain", loc="left", fontsize=8)
    ax[1].set_xlabel("Array centre height (m)"); ax[1].set_ylabel("Conditioning loss (dB)")
    ax[1].set_ylim(-0.5, 15)
    ax[1].set_title("(b) conditioning loss", loc="left", fontsize=8)
    h_, l_ = ax[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", ncol=2, fontsize=7, frameon=False, bbox_to_anchor=(0.55, 1.0))
    fig.tight_layout(h_pad=0.6, rect=(0, 0, 1, 0.95)); save(fig, "f7_ground_col")
    OUT["mimo2_spacing_10km_m"] = float(d)


def tab1_linkbudget():
    link = en.LinkParams()
    fspl = en.fspl_db(link.distance_m, link.f_hz)
    N = 10 * np.log10(en.noise_w(link.bw_hz, link.nf_db)) + 30
    net = -(fspl - 2 * link.g_ant_dbi + link.misc_loss_db + link.fade_margin_db)
    rows = [["Frequency", f"{link.f_hz/1e9:.3f} GHz"],
            ["Channel bandwidth / symbol rate", f"{link.bw_hz/1e6:.0f} MHz / {en.symbol_rate(link)/1e6:.1f} Mbaud"],
            ["Distance", f"{link.distance_m/1e3:.0f} km"],
            ["Free-space path loss", f"{fspl:.1f} dB"],
            ["Antenna gain (each end)", f"{link.g_ant_dbi:.1f} dBi"],
            ["Dish diameter", f"{dish_diameter(link.g_ant_dbi):.2f} m"],
            ["Half-power beamwidth", f"{beamwidth_deg(dish_diameter(link.g_ant_dbi)):.2f} deg"],
            ["Misc. losses (pointing, radome, ageing)", f"{link.misc_loss_db:.1f} dB"],
            ["Static fade margin (two-ray nulls)", f"{link.fade_margin_db:.1f} dB"],
            ["Noise figure / noise power", f"{link.nf_db:.0f} dB / {N:.1f} dBm"],
            ["Net path gain (incl. margins)", f"{net:.1f} dB"],
            ["SNR per mW radiated", f"{net - N:.1f} dB"]]
    table("t8_linkbudget", ["Item", "Value"], rows, colspec="ll")
    OUT["snr_per_mw_db"] = float(net - N)


if __name__ == "__main__":
    for fn in (tab1_linkbudget, fig3_depol, fig4_ground, fig2_flatness):
        print(fn.__name__, flush=True)
        fn()
    update_json("channel", OUT)
