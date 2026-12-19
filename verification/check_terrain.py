"""Independent check of south-pole sites and links: 3-D geometry on the sphere,
own bilinear sampling of the raw LOLA array, own Fresnel clearance and Deygout."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, numpy as np
R=1737.4e3; LAM=3e8/27.925e9; PX=20.0
raw=np.load(os.environ.get('LUNARLINK_DEM', os.path.join(ROOT,'data','ldem_20m_raw.npy')),mmap_mode='r'); n=raw.shape[0]; c=(n-1)/2
def H(x,y):
    r=c-np.asarray(y)/PX; q=c+np.asarray(x)/PX; i=np.floor(r).astype(int); j=np.floor(q).astype(int); a=r-i; b=q-j
    z=lambda ii,jj:(raw[ii,jj].astype(np.float64)-32768)*0.5
    return (1-a)*(1-b)*z(i,j)+(1-a)*b*z(i,j+1)+a*(1-b)*z(i+1,j)+a*b*z(i+1,j+1)
def to3d(x,y,h):  # inverse polar stereographic (south) -> 3-D point at radius R+h
    rho=np.hypot(x,y); colat=2*np.arctan(rho/(2*R)); lon=np.arctan2(x,y)
    rr=R+h; return np.stack([rr*np.sin(colat)*np.sin(lon), rr*np.sin(colat)*np.cos(lon), -rr*np.cos(colat)],-1)
def J(v): return np.where(v>-0.78, 6.9+20*np.log10(np.sqrt((v-0.1)**2+1)+v-0.1), 0.0)
MIN_SEP=200.0   # m; secondary edges closer than this to a chosen edge are ignored (as in the paper)
def link(p,q,mast,min_sep=MIN_SEP):
    d2=np.hypot(q[0]-p[0],q[1]-p[1]); m=int(d2/10)+1; s=np.linspace(0,1,m+1)
    x=p[0]+s*(q[0]-p[0]); y=p[1]+s*(q[1]-p[1]); g=H(x,y)
    P=to3d(x,y,g); A=to3d(p[0],p[1],g[0]+mast); B=to3d(q[0],q[1],g[-1]+mast)
    def nu_seg(Aa,Bb,idx):
        u=Bb-Aa; L=np.linalg.norm(u); u/=L; w=P[idx]-Aa; t=w@u; foot=Aa+np.outer(t,u)
        up=foot/np.linalg.norm(foot,axis=1)[:,None]                        # local vertical
        h=np.einsum('ij,ij->i',P[idx]-foot,up)                              # terrain above ray (signed)
        d1=t; dd2=L-t; ok=(d1>0)&(dd2>0)
        v=np.full(len(idx),-np.inf); v[ok]=h[ok]*np.sqrt(2*L/(LAM*d1[ok]*dd2[ok])); return v
    def deyg(ia,ib,Aa,Bb,lev):
        idx=np.arange(ia+1,ib); ds=d2/m
        if ia>0: idx=idx[(idx-ia)*ds>=min_sep]
        if ib<m: idx=idx[(ib-idx)*ds>=min_sep]
        if idx.size==0: return 0.0,-np.inf
        v=nu_seg(Aa,Bb,idx); k=np.argmax(v); Lk=float(J(v[k]))
        if lev<3 and Lk>0:
            Pk=P[idx[k]]; Lk+=deyg(ia,idx[k],Aa,Pk,lev+1)[0]+deyg(idx[k],ib,Pk,Bb,lev+1)[0]
        return Lk,v[k]
    L,vmax=deyg(0,m,A,B,1)
    return np.linalg.norm(B-A), L, vmax<-0.6*np.sqrt(2)
sp=json.load(open(os.path.join(ROOT,'results','southpole.json'))); S=sp['sites']
# site heights
dh=[abs(H(s['x'],s['y'])-s['h']) for s in S]; print('max site-height diff (m): %.2f'%max(dh))
mism=[]; dl=[]
for l in sp['links']:
    a,b=S[l['a']],S[l['b']]
    for mast,kL,kC in ((20,'loss20','clear20'),(50,'loss50','clear50')):
        d,L,cl=link((a['x'],a['y']),(b['x'],b['y']),mast)
        dl.append(L-l[kL])
        cls_new = 'clear' if cl else ('le10' if L<=10 else 'blocked'); cls_old='clear' if l[kC] else ('le10' if l[kL]<=10 else 'blocked')
        if cls_new!=cls_old: mism.append((a['id'],b['id'],mast,round(d/1e3,1),round(l[kL],1),round(L,1),cls_old,cls_new))
dl=np.array(dl); print('links checked',len(sp['links']),'loss diff median %.2f dB, 95%% %.1f dB'%(np.median(np.abs(dl)),np.percentile(np.abs(dl),95)))
print('classification mismatches:',len(mism)); [print(m) for m in mism]
# DEM georeferencing: Shackleton
cx,cy=(lambda la,lo:(abs(2*R*np.tan(np.pi/4+np.radians(la)/2))*np.sin(np.radians(lo)),abs(2*R*np.tan(np.pi/4+np.radians(la)/2))*np.cos(np.radians(lo))))(-89.67,129.78)
rim=[H(cx+10.5e3*np.cos(t),cy+10.5e3*np.sin(t)) for t in np.linspace(0,2*np.pi,90)]
print('Shackleton: floor %.0f m, mean rim %.0f m, depth %.1f km (literature 4.2 km)'%(H(cx,cy),np.mean(rim),(np.mean(rim)-H(cx,cy))/1e3))
