"""Archivio con indice JSON finale, tokenizer e matrici compatte."""
from qwen import *
import hashlib
from codec import TableW,mv,unpack,I,P
lib4=ct.CDLL(str(BASE/'src'/'lookup4.so'))
mv4=lib4.linear4table; mv4.argtypes=mv.argtypes;mv4.restype=None
un4=lib4.dense4table; un4.argtypes=unpack.argtypes;un4.restype=None
class Table4(TableW):
    def __init__(self,q,s,lut,gain):
        self.q,self.s,self.lut,self.gain=q,s,lut,gain
        self.m,self.n=q.shape[0],s.shape[1]*64
        assert q.shape==(self.m,self.n//2) and s.shape==(self.m,self.n//64)
        assert lut.shape==(256,) and gain.shape==(self.n,)
        assert q.dtype==s.dtype==np.uint8 and gain.dtype==np.float16 and lut.dtype==np.float32
        self.factor=gain.astype(np.float32)
    def dense(self,indices=slice(None)):
        q=np.ascontiguousarray(self.q[indices]);s=np.ascontiguousarray(self.s[indices])
        z=np.empty((q.shape[0],self.n),np.float32)
        un4(len(q),self.n,ptr(q),ptr(s),ptr(self.lut),ptr(z),THREADS if len(q)>32 else 1)
        z*=self.factor
        return z
    def mv(self,x):
        z=self.factor*x
        assert z.shape==(self.n,) and z.dtype==np.float32 and z.flags.c_contiguous
        y=np.empty(self.m,np.float32)
        mv4(self.m,self.n,ptr(self.q),ptr(self.s),ptr(self.lut),ptr(z),ptr(y),THREADS)
        return y
def table(q,s,lut,gain):
    return {4:Table4,5:TableW}[q.shape[1]//s.shape[1]//8](q,s,lut,gain)
class Permuted:
    def __init__(self,base,order,left=None,right=None):
        self.base=base
        self.order=None if order is None else order.astype(np.intp)
        self.left=None if left is None else left.astype('f')
        self.right=None if right is None else right.astype('f')
        if self.order is not None:assert np.array_equal(np.sort(self.order),np.arange(base.n))
        if self.left is not None:
            assert self.left.shape==(base.m,4) and self.right.shape==(4,base.n)
    def mv(self,x):
        z=x if self.order is None else x[self.order]
        y=self.base.mv(z)
        if self.left is not None:y+=self.left@(self.right@z)
        return y
    def dense(self):
        w=self.base.dense()
        if self.left is not None:w+=self.left@self.right
        if self.order is None:return w
        return np.ascontiguousarray(w.T[np.argsort(self.order)].T)
    def mm(self,x):
        z=x if self.order is None else np.ascontiguousarray(x.T[self.order].T)
        y=z@self.base.dense().T
        if self.left is not None:y+=(z@self.right.T)@self.left.T
        return y
def archive_path(variant):return CACHE/(variant+'.oq5')
class Writer:
    def __init__(self,v,recipe):
        self.file=archive_path(v)
        self.file.parent.mkdir(exist_ok=True,parents=True)
        self.f=self.file.with_suffix('.partial').open('wb')
        self.rows={}
        self.v=v
        self.recipe=recipe
        self.add('_tokenizer',np.frombuffer((MODEL/'tokenizer.json').read_bytes(),dtype=np.uint8))
        for name,t in meta.items():
            if len(t['shape'])==1:self.add(name,raw(name))
    def add(self,k,a):
        assert k not in self.rows
        f=self.f
        f.write(b'\0'*(-f.tell()%64))
        a=np.ascontiguousarray(a)
        self.rows[k]=[f.tell(),a.dtype.str,list(a.shape),a.nbytes]
        if a.nbytes:f.write(memoryview(a).cast('B'))
    def finish(self):
        data=json.dumps(dict(size=SIZE,variant=self.v,config=cfg,plan=self.recipe,arrays=self.rows),separators=(',',':')).encode()
        self.f.write(data);self.f.write(struct.pack('<Q8s',len(data),b'ORIGAMI5'));self.f.close()
        Path(self.f.name).replace(self.file)
        with self.file.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
        cost=sum(x[3] for k,x in self.rows.items() if not k.startswith('_'))
        fact=sum(x[3] for k,x in self.rows.items() if k.endswith(('/left','/right')))
        out=dict(variant=self.v,sha256=sha,weight_bytes=cost,factor_bytes=fact,bytes=self.file.stat().st_size,tokenizer=self.rows['_tokenizer'][3])
        (OUT/f'{self.v}_size.json').write_text(json.dumps(out,indent=2))
        print(out,flush=True)
def header(path):
    with open(path,'rb') as f:
        f.seek(-16,2)
        n,sig=struct.unpack('<Q8s',f.read(16))
        if sig!=b'ORIGAMI5' or n>2*1024**2:raise ValueError('Archivio non valido')
        f.seek(-16-n,2)
        return json.loads(f.read(n)),f.tell()-n
def init4(net,v):
    path=Path(os.environ['ORIGAMI_PATH']) if os.environ.get('ORIGAMI_PATH') else archive_path(v)
    info,end=header(path)
    assert info['size']==SIZE and info['config']==cfg and info['variant']==v
    buf=np.memmap(path,mode='r',dtype='u1')
    net.file=buf
    rows=info['arrays']
    def fetch(k):
        offset,dt,shape,num=rows[k]
        if dt not in ('<f4','<f2','<u2','|u1') or offset<0 or offset+num>end or num!=math.prod(shape)*np.dtype(dt).itemsize:
            raise ValueError(k)
        return np.ndarray(shape,dtype=dt,buffer=buf,offset=offset)
    net.size=sum(r[3] for k,r in rows.items() if not k.startswith('_'))
    net.tokenizer=Tokenizer.from_str(fetch('_tokenizer').tobytes().decode())
    net.variant=v
    def read(q):return table(*(fetch(q+'/'+k) for k in ('q','s','lut','gain')))
    net.embed=read('model.embed_tokens.weight')
    net.head=net.embed if cfg['tie_word_embeddings'] else read('lm_head.weight')
    net.final=fp(fetch('model.norm.weight'));net.layers=[]
    for i in range(NL):
        pre=f'model.layers.{i}.'
        mats=[]
        for name in NAMES:
            key=pre+name+'.weight';bits,r=info['plan'][key][:2]
            w=read(key)
            assert w.q.shape[1]*8==bits*w.n
            order=fetch(key+'/perm') if key+'/perm' in rows else None
            if r:
                assert r==4
                w=Permuted(w,order,fetch(key+'/left'),fetch(key+'/right'))
            elif order is not None:w=Permuted(w,order)
            mats.append(w)
        biases=[fp(fetch(pre+k+'.bias')) for k in NAMES[:3]]
        norms=[fp(fetch(pre+k+'.weight')) for k in ['input_layernorm','post_attention_layernorm']]
        net.layers.append((*mats,*biases,*norms))
    net.cs=rope(1024)
