# Elevation data (not included)

The south-pole analysis uses the LRO LOLA gridded elevation model
`LDEM_85S_20M` (85–90° S, 20 m per pixel, polar stereographic, heights in
0.5 m units relative to the 1737.4 km reference sphere), distributed by the
NASA PDS Geosciences Node (LOLA gridded data records).

1. Download `LDEM_85S_20M.JP2` (about 80 MB) from the PDS LOLA GDR archive.
2. Convert it once: `python scripts/prepare_dem.py LDEM_85S_20M.JP2`
   (writes `data/ldem_20m_raw.npy`, about 460 MB).

Alternatively, set `LUNARLINK_DEM` to the path of an existing `.npy` copy.
