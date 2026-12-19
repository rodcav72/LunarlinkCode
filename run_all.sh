#!/bin/sh
# Regenerate every figure, table and number of the paper (v1.12).
# The south-pole step needs data/ldem_20m_raw.npy (see data/README.md) or LUNARLINK_DEM.
# The phase-noise simulation (about an hour) is skipped unless RUN_SIM=1;
# its stored result results/mimo_pn.json is then used for Fig. 7.
set -e
cd "$(dirname "$0")"
python scripts/sec3_channel.py
python scripts/sec4_energy.py
[ "${RUN_SIM:-0}" = 1 ] && python scripts/sec5_sim_mimo_pn.py
python scripts/sec5_fig_mimo_pn.py
python scripts/sec5_pn_floor_lmx2624.py
python scripts/sec6_decision.py
python scripts/sec6_numbers.py
python scripts/sec6_param_ranges.py
python scripts/sec7_numbers.py
python scripts/sec6_southpole.py
python scripts/sec6_fig_terrain_map.py
