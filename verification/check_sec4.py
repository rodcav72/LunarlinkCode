import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, sys

from check_fig2 import rrc as rrc8, SPS
rng=np.random.default_rng(7)
def wave(M, n=60000):
    m=int(np.sqrt(M)); lv=2*np.arange(m)-(m-1)
    a=rng.choice(lv,n)+1j*rng.choice(lv,n); a/=np.sqrt(np.mean(abs(a)**2))
    up=np.zeros(n*SPS,complex); up[::SPS]=a; x=np.convolve(up,rrc8(20))[400:-400]
    return x/np.sqrt(np.mean(abs(x)**2))
def rapp(x,p=2.0): r=abs(x); return x/(1+r**(2*p))**(1/(2*p))
for M in (64,4096):
    x=wave(M); p=abs(x)**2
    print('M',M,'PAPR(1e-4)',10*np.log10(np.quantile(p,1-1e-4)), 'PAPR(max)',10*np.log10(p.max()))
    res=[]
    for ibo in np.arange(0,16,0.05):
        xin=x*10**(-ibo/20); y=rapp(xin)
        al=np.vdot(xin,y)/np.vdot(xin,xin); e=y-al*xin
        sdr=10*np.log10(np.mean(abs(al*xin)**2)/np.mean(abs(e)**2)); pout=np.mean(abs(y)**2); obo=-10*np.log10(pout)
        eff=pout/np.mean(abs(y)**2/(0.3*np.clip(abs(y),1e-6,1)))
        res.append((obo,sdr,eff))
    res=np.array(res)
    for o in (6.0,6.3,10,12): i=np.argmin(abs(res[:,0]-o)); print('  OBO %.1f SDR %.1f eff %.1f%%'%(res[i,0],res[i,1],100*res[i,2]))
# hand recomputation of P_term breakdown
from lunarlink import energy as E
L=E.LinkParams(); hw=E.HWParams()
for a,R in [('SISO',1e9),('SISO',2e9),('DP',2e9),('MIMO2',2e9),('DPMIMO2',4e9),('MIMO4',4e9)]:
    r=E.evaluate(a,R,L,hw); A=E.ARCH[a]; nch=A['chains']
    rs=L.bw_hz/(1+0.35)
    pchain_nopa=nch*(hw.p_tx_rf+hw.p_rx_rf+hw.p_dac+hw.p_adc)
    nmac=A['Ns']**2*hw.eq_taps*rs*(2 if A['npol']==2 or A['nsp']>1 else 1)
    pbb=hw.p_bb0+A['Ns']*hw.p_bb_stream+hw.e_bit_fec*R+hw.e_cmac*nmac
    tot=(pchain_nopa+r['p_pa_dc']+r['n_synth']*hw.p_synth+pbb)/hw.eta_dcdc+r['p_heater']
    print(a,R/1e9,'code %.2f hand %.2f  prad %.3g W  pa_dc %.2f  obo %.1f sdr %.1f eff %.1f%% gth %.1f floor %.1f'%(r['P_term'],tot,r['p_rad'],r['p_pa_dc'],r['obo'],r['sdr'],100*r['pa_eff'],r['g_th_db'],r['floor_db']))
