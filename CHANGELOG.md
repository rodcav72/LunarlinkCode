# Changelog

Each entry names the document version whose results the code produces.

## paper-v1.12 — 2026-12-09 (first public release, GitHub and Zenodo)

Antenna sizes: the reference 0.59 m dish is now the smallest considered. Fig. 8(b) shows a 40 km hop
instead of 0.15 m dishes; Fig. 9(b) varies the dish diameter from 0.59 to 2.4 m on a 40 km hop instead of
0.08-1.2 m at 10 km. `sec6_numbers.py` reports the 40 km limits per dish size and the 4x4/SISO
power ratio at 2 Gbit/s over a full night (Sections VI-B and VII-A). No model change.

## paper-v1.11 — 2026-12-08

No code or result change from paper-v1.10; added `LICENSE` (MIT), `CITATION.cff` and `.zenodo.json`.

## paper-v1.10 — 2026-12-08

No model change. Added `scripts/sec7_numbers.py` (Section VII numbers); Fig. 12(b) redrawn at its printed
size; independent terrain check updated with the 200 m Deygout rule. Figures and results are those of paper v1.10.

## paper-v1.9 — 2026-12-08

Consolidated code for the paper; earlier development states (shared with a longer monograph)
are not distributed. Model and method changes since that earlier code (2026-12-02):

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
- South-pole site labels now use the distance from the crater rim.
- New: Fig. 12(b) (`sec6_fig_terrain_map.py`), `sec6_numbers.py` (Section VI-A and Table 3),
  `sec6_param_ranges.py`, `sec7_numbers.py`, `sec5_pn_floor_lmx2624.py`, `verification/`.
- All absolute paths removed; outputs go to `output/` and `results/`.

`xpic_sim/` is version 0.2 of the dual-polarization link simulator, unchanged; only its
link-level functions are used (Section V).
