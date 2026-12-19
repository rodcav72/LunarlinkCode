"""Convert the LOLA polar elevation model LDEM_85S_20M.JP2 (PDS Geosciences
Node, LRO LOLA gridded data records) to the raw NumPy array used by
sec6_southpole.py. Needs Pillow with OpenJPEG; about 20 s and 0.5 GB.

Usage: python scripts/prepare_dem.py path/to/LDEM_85S_20M.JP2 [data/ldem_20m_raw.npy]
"""
import sys
from style import ROOT
from lunarlink.lola import jp2_to_npy

if __name__ == "__main__":
    src = sys.argv[1]
    dst = sys.argv[2] if len(sys.argv) > 2 else str(ROOT / "data" / "ldem_20m_raw.npy")
    jp2_to_npy(src, dst)
    print("wrote", dst)
