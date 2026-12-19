"""Section VI-B / Appendix A: vary each hardware parameter, one at a time, to the
ends of its plausible range in the Appendix table and report any change of the
architecture boundaries at the reference scenario (0.05 Gbit/s grid).

Usage: python scripts/sec6_param_ranges.py
"""
import style  # noqa: F401  (puts the repository on sys.path)
import dataclasses, numpy as np
from lunarlink import energy as E
L=E.LinkParams(); H0=E.HWParams()
g=np.arange(0.5,8.01,0.05)*1e9
def bounds(h):
    w=[E.best_architecture(R,L,h)[0] for R in g]
    return [(round(g[i]/1e9,2),w[i]) for i in range(len(g)) if i==0 or w[i]!=w[i-1]]
base=bounds(H0); print('base',base)
tests={'p_adc':(0.5,3.0),'p_dac':(0.5,3.0),'p_synth':(1.5,2.7),'p_tx_rf':(0.3,1.5),'p_rx_rf':(0.2,1.0),'pa_eta_max':(0.15,0.40),
'pa_psat_dbm':(30.0,38.0),'p_bb0':(2.0,10.0),'p_bb_stream':(0.3,1.2),'e_bit_fec':(1e-12,1.7e-9),'e_cmac':(10e-12,40e-12),'eta_dcdc':(0.65,0.85),
'p_min_enclosure':(1.0,10.0),'p_keepalive':(0.5,2.0),'f_night':(0.17,0.30)}
for k,(lo,hi) in tests.items():
    for v in (lo,hi):
        b=bounds(dataclasses.replace(H0,**{k:v}))
        if b!=base: print('CHANGE',k,v,b)
print('done')
