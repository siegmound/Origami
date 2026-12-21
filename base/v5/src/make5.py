"""Permutation and rank correction for the frozen v5 D plan."""
from make4 import *
import calib
def permute(w,p):
    return w if p is None else np.ascontiguousarray(w.T[p].T)
def orders(w,x):
    sample=w[::max(1,len(w)//512)]
    sw=np.sqrt(np.mean(sample*sample,axis=0))
    sx=np.sqrt(np.mean(x*x,axis=0))
    b=np.argsort(sw,kind='stable')
    c=np.argsort(sw*sx,kind='stable')
    return {'native':None,'weight':b,'joint':c}
def project(x):
    # Sottospazio delle attivazioni di maggiore energia, senza centrare.
    sample=x[::8].copy()
    a,v=np.linalg.eigh(sample@sample.T)
    u=sample.T@v[:,-4:]
    u/=np.maximum(np.sqrt((u*u).sum(0)),1.e-12)
    return np.ascontiguousarray(u.astype('e').T)
def one(w,x,bits,p,feedback,sweeps=0,rank=False):
    wp=permute(w,p);xp=permute(x,p)
    data=enc(wp,bits,prepare(xp,wp,feedback))
    if sweeps: raise ValueError("This baseline only supports the D recipe")
    result=dict(zip(('q','s','lut','gain'),data))
    if p is not None:result['perm']=p.astype('uint16')
    if rank:
        right=project(xp)
        rr=right.T.astype('f')
        matrix=table(*data)
        left=np.empty((len(w),4),np.float16)
        for start in range(0,len(w),1024):
            sl=slice(start,start+1024)
            left[sl]=(wp[sl]-matrix.dense(sl))@rr
        assert np.isfinite(left).all()
        result.update(left=left,right=right)
    return result
