"""Motore di prova minimale Qwen2.5-1.5B, 3B e 7B base. Attivazioni e accumuli FP32."""
import os, json, struct, ctypes as ct, time, sys, math
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
BASE=Path(__file__).resolve().parents[1]
SIZE=os.environ.get('SIZE','big')
MODEL=BASE/({'big':'model','large':'model3','xl':'model7'}[SIZE])
CACHE=BASE/'cache'/SIZE
OUT=Path(os.environ.get('OQ_RESULTS',BASE/'results'))/SIZE
PACKED_ONLY=os.getenv('QWEN_PACKED_ONLY')=='1'
if not PACKED_ONLY: OUT.mkdir(exist_ok=True,parents=True)
TOKEN=Tokenizer.from_file(str(MODEL/'tokenizer.json')) if not PACKED_ONLY and (MODEL/'tokenizer.json').is_file() else None
SRC=MODEL/'model.safetensors'
meta={};mapping={}
if not PACKED_ONLY and os.getenv('OQ_ARCHIVE_ONLY')!='1':
    parts=[SRC] if SRC.is_file() else sorted(MODEL.glob('model-*.safetensors'))
    assert len(parts)==dict(big=1,large=2,xl=4)[SIZE] or os.getenv('OQ_SUBSET')=='1'
    for part in parts:
        with open(part,'rb') as f:
            s=struct.unpack('<Q',f.read(8))[0]; group=json.loads(f.read(s));group.pop('__metadata__',None)
        buf=np.memmap(part,mode='r',dtype=np.uint16,offset=8+s)
        for k,t in group.items():
            assert k not in meta
            meta[k]=t;mapping[k]=buf
def raw(name):
    t=meta[name]
    a,b=t['data_offsets'];assert t['dtype']=='BF16'
    return np.asarray(mapping[name][a//2:b//2].reshape(t['shape']))
def fp(w):
    return np.left_shift(w.astype(np.uint32),16).view(np.float32)
def bf(x):
    v=np.ascontiguousarray(x,dtype=np.float32).view(np.uint32)
    return ((v+0x7fff+((v>>16)&1))>>16).astype(np.uint16)
def load(p):
    return np.asarray(np.load(p,mmap_mode='r',allow_pickle=False))
def ptr(w):return w.ctypes.data if w is not None else None
THREADS=int(os.getenv('QTHREADS',4))
lib=ct.CDLL(str(BASE/'src'/'lut.so'))
linear=lib.linear
linear.argtypes=[ct.c_int]*3+[ct.c_void_p]*4+[ct.c_int]
linear.restype=None
class W:
    def __init__(self,w,sc=None,bits=16):
        self.w,self.sc,self.bits=w,sc,bits
        self.kind={16:0,8:1,4:2,6:4,5:5,7:6}[bits]
        self.m,self.n=w.shape[0],w.shape[1]*(8 if bits!=16 else 16)//bits
        assert w.flags.c_contiguous and self.n%64==0
        self.cost=w.nbytes+(sc.nbytes if sc is not None else 0)
        self.head=(self.kind,self.m,self.n,ptr(w),ptr(sc))
    def dense(self,indices=slice(None)):
        if self.bits==16:return fp(self.w[indices])
        raise ValueError(self.bits)
    def mv(self,x):
        y=np.empty(self.m,np.float32)
        assert x.size==self.n and x.dtype==np.float32 and x.flags.c_contiguous
        linear(*self.head,ptr(x),ptr(y),THREADS)
        return y
def weight(variant,name):
    if variant=='bf16':return W(raw(name))
    raise ValueError(variant)
def norm(x,g):
    return (x*(np.mean(x*x,axis=-1,keepdims=True)+np.float32(1e-6))**np.float32(-.5))*g
def silu(x):
    return x/(1+np.exp(np.clip(-x,-80,80)))
def soft(x):
    x-=x.max(axis=-1,keepdims=True)
    np.exp(x,out=x);x/=x.sum(axis=-1,keepdims=True)
    return x
def rope(t):
    freq=np.power(np.float32(1e6),-np.arange(F,dtype=np.float32)/F)
    phase=np.arange(t,dtype=np.float32)[:,None]*freq
    return np.cos(phase),np.sin(phase)
def rot(x,c,s):
    a=x[...,:F];b=x[...,F:]
    return np.concatenate((a*c-b*s,b*c+a*s),axis=-1)
cfg=json.loads(os.environ['QWEN_PACKED_CONFIG']) if PACKED_ONLY else json.loads((MODEL/'config.json').read_text())
D=cfg['hidden_size']; VOC=cfg['vocab_size']; NL=cfg['num_hidden_layers']
H=D//cfg['num_attention_heads']; F=H//2; NK=cfg['num_key_value_heads']; G=cfg['num_attention_heads']//NK; SCALE=H**-0.5
assert NK in (2,4) and H in [64,128]
def mul(x,w):return w.mm(x) if hasattr(w,'mm') else x@w.dense().T
NAMES=['self_attn.'+x+'_proj' for x in ('q','k','v','o')]+['mlp.'+x+'_proj' for x in ('gate','up','down')]
class Net:
    def __init__(self,variant):
        if variant in ('A','B','C','D','E'):
            from archive4 import init4
            init4(self,variant)
            return
        self.variant=variant
        self.embed=weight(variant,'model.embed_tokens.weight')
        self.head=self.embed if cfg["tie_word_embeddings"] else weight(variant,"lm_head.weight")
        self.final=fp(raw('model.norm.weight'))
        self.layers=[]
        self.size=self.embed.cost+(0 if self.head is self.embed else self.head.cost)+sum(int(np.prod(t['shape']))*2 for t in meta.values() if len(t['shape'])==1)
        for i in range(NL):
            pref=f'model.layers.{i}.'
            mats=[weight(variant,pref+k+'.weight') for k in NAMES]
            self.size+=sum(w.cost for w in mats)
            biases=[fp(raw(pref+k+'.bias')) for k in NAMES[:3]]
            norms=[fp(raw(pref+k+'.weight')) for k in ['input_layernorm','post_attention_layernorm']]
            self.layers.append((*mats,*biases,*norms))
        self.cs=rope(1024)
    def hidden(self,ids,log=False,hook=None):
        nb,t=ids.shape
        x=self.embed.dense(ids.ravel()).reshape(nb*t,D)
        return norm(self.body(x,nb,t,log,hook),self.final)
    def body(self,x,nb,t,log=False,hook=None):
        c,sn=[v[:t][None,None,None,:,:] for v in self.cs]
        mask=np.triu(np.full((t,t),-np.inf,dtype=np.float32),1)
        for l,(q,k,v,o,g,u,down,bq,bk,bv,n1,n2) in enumerate(self.layers):
            z=norm(x,n1)
            if hook is not None:hook(l,'qkv',z)
            Q=(mul(z,q)+bq).reshape(nb,t,NK,G,H).transpose(0,2,3,1,4)
            K=(mul(z,k)+bk).reshape(nb,t,NK,1,H).transpose(0,2,3,1,4)
            V=(mul(z,v)+bv).reshape(nb,t,NK,1,H).transpose(0,2,3,1,4)
            Q,K=rot(Q,c,sn),rot(K,c,sn)
            a=soft((Q@K.swapaxes(-1,-2))*SCALE+mask)
            z=(a@V).transpose(0,3,1,2,4).reshape(nb*t,D)
            if hook is not None:hook(l,'o',z)
            x+=mul(z,o)
            z=norm(x,n2)
            gu=silu(mul(z,g))*(mul(z,u))
            if hook is not None:hook(l,'mlp',z);hook(l,'down',gu)
            x+=mul(gu,down)
            del a,gu,Q,K,V,z
            if log and l%6==5: print(self.variant,'layer',l+1,flush=True)
        return x
    def new_kv(self,length=256):
        return np.empty((NL,2,NK,length,H),np.float32)
    def step(self,token,pos,kv):
        x=self.embed.dense(slice(token,token+1)).reshape(-1)
        c=self.cs[0][pos];sn=self.cs[1][pos]
        for l,(q,k,v,o,g,u,down,bq,bk,bv,n1,n2) in enumerate(self.layers):
            z=norm(x,n1)
            Q=rot((q.mv(z)+bq).reshape(NK,G,H),c,sn)
            kv[l,0,:,pos,:]=rot((k.mv(z)+bk).reshape(NK,H),c,sn)
            kv[l,1,:,pos,:]=(v.mv(z)+bv).reshape(NK,H)
            a=soft((Q@kv[l,0,:,:pos+1,:].swapaxes(-1,-2))*SCALE)
            x+=o.mv((a@kv[l,1,:,:pos+1,:]).reshape(-1))
            z=norm(x,n2)
            x+=down.mv(silu(g.mv(z))*u.mv(z))
        return self.head.mv(norm(x,self.final))
