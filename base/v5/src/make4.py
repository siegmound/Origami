"""Quantizzazione a gruppi e tabelle di scala usate dall’encoder di v5."""
from archive4 import *
import csv
fn=ct.CDLL(str(BASE/'src'/'encode4.so')).encode
fn.argtypes=[I]*3+[P]*6+[I];fn.restype=I
specs=['qkv']*3+['o']+['mlp']*2+['down']
def keys(i):return [f'model.layers.{i}.{n}.weight' for n in NAMES]
def getlut(sample,bits,peak):
    cap=1<<(bits-1)
    med=np.median(np.max(abs(sample.reshape(-1,64)),axis=1))/cap
    vals=max(med,1e-8)*np.exp2((np.arange(128,dtype=np.float32)-64)/24)
    if peak/cap>vals[-1]:vals[111:]=np.geomspace(vals[111],peak/cap,17)
    return np.ascontiguousarray(np.r_[vals,-vals],np.float32)
def codes(w,bits,lut,dg,U=None,nt=THREADS):
    m,n=w.shape
    assert w.dtype==dg.dtype==lut.dtype==np.float32 and all(a.flags.c_contiguous for a in (w,dg,lut))
    assert dg.shape==(n,) and lut.shape==(256,)
    assert U is None or U.shape==(n//64,64,64) and U.dtype==np.float32 and U.flags.c_contiguous
    q=np.empty((m,n*bits//8),np.uint8);s=np.empty((m,n//64),np.uint8)
    assert fn(m,n,bits,ptr(w),ptr(lut),ptr(dg),ptr(U),ptr(q),ptr(s),nt)==0
    return q,s
def vocab(out,key,w,bits):
    m,n=w.shape
    diag=np.ones(n,np.float32)
    peak=max(float(np.max(abs(fp(w[j:j+1024])))) for j in range(0,m,1024))
    lut=getlut(fp(w[::97]),bits,peak)
    q=np.empty((m,n*bits//8),np.uint8);s=np.empty((m,n//64),np.uint8)
    for start in range(0,m,4096):
        sl=slice(start,start+4096)
        q[sl],s[sl]=codes(fp(w[sl]),bits,lut,diag)
    emit(out,key,(q,s,lut,diag.astype('e')))
def emit(out,key,data):
    for suffix,t in zip(('q','s','lut','gain'),data):out.add(key+'/'+suffix,t)
def prepare(x,w,useU=False):
    n=w.shape[1]
    if x is None:return np.ones(n,np.float16),np.ones(n,np.float32),None
    sample=w[::max(1,len(w)//512)]
    scale=np.sqrt(np.mean(sample*sample,axis=0)/np.maximum(np.mean(x*x,axis=0),1e-10))
    gain=np.clip((scale/np.median(scale))**.35,.35,2.85).astype(np.float16)
    z=x*gain.astype('f')
    diag=np.mean(z*z,axis=0)
    diag+=np.float32(.025)*diag.mean()
    U=None
    if useU:
        a=np.ascontiguousarray(z.reshape(len(z),-1,64).transpose(1,0,2))
        h=a.transpose(0,2,1)@a/np.float32(len(x))
        h=h.astype('d')
        h+=np.eye(64)[None]*(.15*diag.reshape(-1,64,1)+.01*diag.mean())
        U=np.linalg.cholesky(np.linalg.inv(h)).transpose(0,2,1)
        U=np.ascontiguousarray(U/np.diagonal(U,axis1=-2,axis2=-1)[:,:,None],np.float32)
    return gain,diag,U
def enc(w,bits,prep,nt=THREADS):
    gain,dg,U=prep
    z=np.ascontiguousarray(w/gain.astype('f'))
    lut=getlut(z[::max(1,len(z)//512)],bits,max(abs(z.max()),abs(z.min())))
    q,s=codes(z,bits,lut,dg,U,nt)
    return q,s,lut,gain
