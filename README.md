# LunarlinkCode

Analysis and simulation code for the paper

> F. R. P. Cavalcanti, "Energy Cost–Benefit Analysis of Radio Architectures for
> Fixed Point-to-Point Links on the Lunar Surface," submitted to the IEEE Open
> Journal of the Communications Society.

**Version: paper-v1.12 (2026-12-09).** The top level of this repository holds only the code
that produces the results of this version of the paper. Earlier code states are kept,
clearly labelled, under [`archive/`](archive/README.md); they are **not** needed to
reproduce the paper and should not be used for it.

## Layout

| Path | Content |
|---|---|
| `lunarlink/` | Analysis package: regolith reflection (ITU-R P.2170), two-ray and LoS-MIMO channels, energy model, terrain diffraction (Deygout with ITU-R P.526), LOLA elevation model access, decision maps |
| `xpic_sim/` | Symbol-by-symbol dual-polarization / two-stream link simulator (v0.2), used for the phase-noise study of Section V |
| `scripts/` | One script per section of the paper; each writes the figures, tables and numbers of that section |
| `verification/` | Independent re-implementations used to check the main results (not needed to reproduce them) |
| `results/` | Numerical results written by the scripts (JSON) |
| `output/figures`, `output/tables` | Figures (PDF) and tables (LaTeX) exactly as included in the paper |
| `data/` | Place for the LOLA elevation model (not distributed; see `data/README.md`) |
| `archive/` | Superseded code states, for the record only |

## Where each result of the paper comes from

| Paper item | Script | Output |
|---|---|---|
| Table 1 (link budget) | `scripts/sec3_channel.py` | `output/tables/t8_linkbudget.tex` |
| Fig. 2 (two-ray ripple, equalizer) | `scripts/sec3_channel.py` | `output/figures/f5_flatness.pdf` |
| Fig. 3 (XPD of reflected ray) | `scripts/sec3_channel.py` | `output/figures/f5_depol.pdf` |
| Fig. 4 (ground reflection, 2×2 conditioning) | `scripts/sec3_channel.py` | `output/figures/f7_ground_col.pdf` |
| Fig. 6 (power breakdown), Section IV powers | `scripts/sec4_energy.py` | `output/figures/f6_breakdown_col.pdf`, `results/energy.json` |
| Table 4 / Appendix A (parameter defaults) | `scripts/sec4_energy.py` | `output/tables/tA_params.tex` (sources and ranges are added by hand in the paper) |
| Phase-noise floor of the LMX2624-SP (Sections IV-A, V-A) | `scripts/sec5_pn_floor_lmx2624.py` | printed |
| Fig. 7 (MER vs oscillator linewidth) | `scripts/sec5_sim_mimo_pn.py` (simulation, ~1 h) → `scripts/sec5_fig_mimo_pn.py` | `results/mimo_pn.json`, `output/figures/f9_mimo_pn_col.pdf` |
| Fig. 8 (energy per bit, 10 km and 40 km) | `scripts/sec6_decision.py` | `output/figures/f13_ebit.pdf` |
| Figs. 9–10 (decision maps; Fig. 9(b): dish diameter 0.59–2.4 m on a 40 km hop) | `scripts/sec6_decision.py` | `output/figures/f13_map_dist_gain.pdf`, `f13_map_bw.pdf` |
| Equal-total-aperture remark (Section VI-A) | `scripts/sec6_decision.py` | `output/figures/f13_map_aperture.pdf` (supplementary, not in the paper) |
| Fig. 11 (sensitivity) | `scripts/sec6_decision.py` | `output/figures/f13_sens.pdf`, `results/decision.json` |
| Boundaries, energy per bit, power steps (Section VI-A); Table 3; duty-cycle power ratio (Sections VI-B and VII-A, Step 5) | `scripts/sec6_numbers.py` | `results/table3.json` |
| Section VII numbers (SISO limit vs phase noise, extra-loss effect, worked example, masses) | `scripts/sec7_numbers.py` | `results/sec7.json` |
| Robustness to parameter ranges (Section VI-B, Appendix A) | `scripts/sec6_param_ranges.py` | printed |
| Section VI-C, Fig. 12(a) (south-pole sites and links) | `scripts/sec6_southpole.py` | `output/figures/f12_dem.pdf`, `results/southpole.json`, `output/tables/t12_*.tex` |
| Fig. 12(b) (terrain vs smooth sphere, 145 of 147) | `scripts/sec6_fig_terrain_map.py` | `output/figures/f12_terrain_map.pdf`, `results/southpole_match.json` |

Figure file names are those used by the paper's LaTeX source.

## Reproducing

```sh
pip install -r requirements.txt
python scripts/prepare_dem.py LDEM_85S_20M.JP2      # once; see data/README.md
./run_all.sh                                        # RUN_SIM=1 ./run_all.sh to rerun the 1-h simulation
```

All paths are relative to the repository root. The elevation model is read from
`data/ldem_20m_raw.npy` or from the path in the environment variable `LUNARLINK_DEM`.
Run times on one core: Section VI-C about 15 min, `sec6_numbers.py` about 10 min,
the phase-noise simulation about 1 h, everything else a few minutes.

The release was checked by regenerating every figure from a clean copy: all eleven
paper figures are pixel-identical to those in the paper, and Table 1 is identical.

## Verification

`verification/` contains independent checks written without the `lunarlink` channel,
geometry and terrain modules:

- `check_fig2.py`, `check_fig4.py`: two-ray channel, equalizer and 2×2 conditioning
  (Figs. 2 and 4), including a time-domain symbol simulation; outputs in `results/verification/`.
- `check_sec4.py`: PA model and energy terms of Section IV.
- `check_terrain.py`: south-pole sites and links with 3-D geometry on the sphere, own DEM
  sampling, own Fresnel clearance and Deygout; it agrees with the main analysis on all
  160 site-pair classifications (95% of losses within 0.9 dB).

## License and citation

MIT License (see `LICENSE`). Please cite the paper and the archived release of this code
(see `CITATION.cff`).

## Version history

See [`CHANGELOG.md`](CHANGELOG.md).
