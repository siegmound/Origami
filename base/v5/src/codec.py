"""Origami v3. INT5 con tabella di scale e correzione di arrotondamento in fase di codifica."""
from qwen import *
import csv
I,P=ct.c_int,ct.c_void_p
mv=lib.linear5table
mv.argtypes=[I,I,P,P,P,P,P,I]
mv.restype=None
unpack=lib.dense5table
unpack.argtypes=[I,I,P,P,P,P,I]
unpack.restype=None
class TableW:
    def __init__(self,q,s,lut,gain):
        self.q,self.s,self.lut,self.gain=q,s,lut,gain
        self.m,self.n=q.shape[0],s.shape[1]*64
        assert q.shape==(self.m,self.n*5//8) and s.shape==(self.m,self.n//64)
        assert lut.shape==(256,) and gain.shape==(self.n,)
        assert all(w.flags.c_contiguous for w in [q,s,lut,gain])
        assert q.dtype==s.dtype==np.uint8 and lut.dtype==np.float32 and gain.dtype==np.float16
        self.cost=sum(a.nbytes for a in (q,s,lut,gain))
        self.factor=gain.astype(np.float32)
    def dense(self,indices=slice(None)):
        q=np.ascontiguousarray(self.q[indices])
        s=np.ascontiguousarray(self.s[indices])
        z=np.empty((q.shape[0],self.n),np.float32)
        unpack(len(q),self.n,ptr(q),ptr(s),ptr(self.lut),ptr(z),THREADS if len(q)>32 else 1)
        z*=self.factor
        return z
    def mv(self,x):
        z=self.factor*x
        y=np.empty(self.m,np.float32)
        assert z.shape==(self.n,) and z.dtype==np.float32 and z.flags.c_contiguous
        mv(self.m,self.n,ptr(self.q),ptr(self.s),ptr(self.lut),ptr(z),ptr(y),THREADS)
        return y
