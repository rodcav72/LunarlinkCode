# Changelog

Each entry names the document version whose results the code produces.

## paper-v1.12 — 2026-12-09 (current top level)

Antenna sizes: the reference 0.59 m dish is now the smallest considered. Fig. 8(b) shows a 40 km hop
instead of 0.15 m dishes; Fig. 9(b) varies the dish diameter from 0.59 to 2.4 m on a 40 km hop instead of
0.08-1.2 m at 10 km. `sec6_numbers.py` reports the 40 km limits per dish size. No model change.

## paper-v1.11 — 2026-12-08

First public release (GitHub and Zenodo). No code or result change from paper-v1.10; added
`LICENSE` (MIT), `CITATION.cff` and `.zenodo.json`.

## paper-v1.10 — 2026-12-08

No model change. Added `scripts/sec7_numbers.py` (Section VII numbers); Fig. 12(b) redrawn at its printed
size; independent terrain check updated with the 200 m Deygout rule. Figures and results are those of paper v1.10.

## paper-v1.9 — 2026-12-08

Consolidated release for the paper. Code that served only the monograph was moved to
`archive/`; the top level now contains only what the paper uses.

Model and method changes since the monograph v1.0 code (2026-12-02):

- `lunarlink/energy.py`
  - synthesizer power 2.15 W (LMX2624-SP data sheet, 650 mA with the doubler);
  - DC-DC efficiency 0.80;
  - combiner cost with κ = 2 (one multiply–accumulate for filtering and one for the LMS update);
  - idle power `P_idle = N_e [f_n max(P_min, P_ka) + (1 - f_n) P_ka]` with keep-alive `P_ka = 1 W`.
- `lunarlink/terrain.py`: Deygout secondary edges closer than 200 m to an edge already chosen
  are ignored (`min_sep=200.0`), so that adjacent samples of one ridge are not counted as
  separate obstacles. Changed four south-pole link losses (e.g. S8–S14 from 6.6 to 2.1 dB);
  the counts (44/5/51) and the 145-of-147 agreement were unchanged.
- `lunarlink/losmimo.py`: updates for the ground-reflection analysis of Fig. 4.
- South-pole site labels now use the distance from the crater rim (fixes the labels of S12 and S13).
- Fig. 12(a): colour bar labelled "Elevation (m)"; figure drawn at its printed size.
- New: Fig. 12(b) (`sec6_fig_terrain_map.py`), `sec6_numbers.py` (Section VI-A and Table 3),
  `sec6_param_ranges.py`, `sec7_numbers.py`, `sec5_pn_floor_lmx2624.py`, `verification/`.
- All absolute paths removed; outputs go to `output/` and `results/`.
- Removed from the paper and moved to the archive: blind acquisition (`exp_blind.py`), viewshed and
  synthetic-terrain studies, monograph-only figures and tables.

## monograph-v1.0.8 — 2026-12-07

The monograph is frozen at v1.0.8. No separate code snapshot was taken at that version.
Its code was the working state shared with the paper drafts on that date. That state is
close to `archive/workspace_2026-12-08_monograph_scripts/` together with the packages of
paper-v1.9. The exceptions are the Deygout 200 m rule, the site-label fix and the figure
layout changes listed above, which came later and are not in the monograph.

## monograph-v1.0 — 2026-12-02

Authentic snapshot, extracted from the monograph v1.0 source archive:
`archive/monograph_v1.0_2026-12-02/`.

## xpic_sim v0.1 / v0.2 — 2026-11-28

Dual-polarization link simulator with XPIC. The package in `xpic_sim/` is v0.2 unchanged.
The XPIC experiments of v0.2 are in `archive/xpic_sim_v0.2_xpic_study/`, and v0.1 is kept as a zip.
