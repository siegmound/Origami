"""Trasformazioni reversibili di una sequenza di byte, senza interpretare il formato."""
from pathlib import Path
import tempfile,ctypes as ct,os,shutil,subprocess,struct
import numpy as np
import pydivsufsort as div
from streams8 import check,KEYS,head,frame,unframe,sha,take
import zstandard as zs
import io,time,json
def native():
    cc=shutil.which(os.getenv('CC','gcc')) or shutil.which('clang')
    if not cc:return None,None
    d=tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    lib=Path(d.name)/('mtf.dll' if os.name=='nt' else 'mtf.so')
    try:
        subprocess.run([cc,'-O3','-shared','-std=c99',*(['-fPIC'] if os.name!='nt' else []),str(Path(__file__).with_suffix('.c').resolve()),'-o',str(lib)],check=True,capture_output=True)
        d.module=ct.CDLL(str(lib));fn=d.module.runmtf
        fn.argtypes=[ct.c_char_p,ct.c_size_t,ct.c_void_p,ct.c_size_t,ct.c_int];fn.restype=ct.c_size_t
        return d,fn
    except (OSError,subprocess.CalledProcessError):return None,None
_cache,_fn=native()
def mtf(data,size=None):
    if _fn:
        n=size if size!=None else 2*len(data)
        out=ct.create_string_buffer(max(1,n))
        used=_fn(data,len(data),out,n,int(size!=None))
        check((not data or used>0) and (size==None or used==size))
        return out[:used]
    table=bytearray(range(256));out=bytearray();run=0;mul=1
    it=iter(data)
    if size==None:
        for x in it:
            if x==table[0]:run+=1;continue
            while run:run-=1;out.append(run&1);run>>=1
            r=table.index(x)
            if r>=254:out.extend((255,r-254))
            else:out.append(r+1)
            table.insert(0,table.pop(r))
        while run:run-=1;out.append(run&1);run>>=1
    else:
        for c in it:
            if c<=1:
                count=mul*(c+1);check(len(out)+count<=size)
                out.extend(bytes([table[0]])*count);mul*=2
            else:
                mul=1;r=(254+next(it,2)) if c==255 else c-1
                check(r<256 and len(out)<size)
                table.insert(0,table.pop(r));out.append(table[0])
        check(len(out)==size)
    return bytes(out)
def delta(data,s):
    a=np.frombuffer(data,'u1')
    b=a.copy();b[s:]-=a[:-s]
    return b.tobytes()
def transformed(data,key):
    if key=='direct':return b'I',data
    if key=='bwt':
        if not data:return b'B'+bytes(4),b''
        idx,z=div.bw_transform(data)
        return b'B'+struct.pack('<I',idx),mtf(z.tobytes())
    check(key=='delta')
    sample=data[:262144]
    c=zs.ZstdCompressor(level=3)
    s=min([1,2,3,4,8,16,32,64,128,256,512,1024,2048,4096],key=lambda s:len(c.compress(delta(sample,s))))
    return b'D'+struct.pack('<I',s),delta(data,s)
def inverse(mode,f,n):
    if mode==b'I':return unframe(f)
    par,=struct.unpack('<I',take(f,4))
    a=unframe(f)
    if mode==b'D':
        check(1<=par<=4096 and len(a)==n)
        x=np.frombuffer(a+bytes(-n%par),'u1').reshape(-1,par)
        return np.cumsum(x,axis=0,dtype='u1').tobytes()[:n]
    check(mode==b'B')
    if not n:check(not par and not a);return b''
    if n==1:check(par==1);return mtf(a,n)
    return div.inverse_bw_transform(par,mtf(a,n)).tobytes()
def prepare(task):
    p,key,out=task
    start=time.monotonic();raw=p.read_bytes()
    prefix,data=transformed(raw,key)
    dest=out/p.name/key;dest.mkdir(exist_ok=True,parents=True)
    result=dict(transform=key,param=int.from_bytes(prefix[1:],'little'),bytes=len(data),sha256=sha(data).hex(),sizes={},secs={})
    for k in KEYS:
        t=time.monotonic()
        b=frame(k,data)
        result['secs'][k]=time.monotonic()-t
        check(unframe(io.BytesIO(b))==data)
        fp=dest/k
        with fp.open('wb') as f:f.write(head(raw)+prefix);f.write(b)
        result['sizes'][k]=fp.stat().st_size
    with fp.open('rb') as f:
        check(take(f,48)==head(raw) and inverse(take(f,1),f,len(raw))==raw and not f.read(1))
    result['verified']=True
    result['elapsed']=time.monotonic()-start
    (dest/'result.json').write_text(json.dumps(result,indent=2))
    print(p.name,key,result['sizes'],round(result['elapsed'],2),flush=True)
def run(inputs,out,jobs):
    from concurrent.futures import ProcessPoolExecutor
    ps=sorted(inputs.iterdir(),key=lambda p:-p.stat().st_size)
    tasks=[(p,k,out) for p in ps for k in ('direct','bwt','delta') if not (out/p.name/k/'result.json').exists()]
    with ProcessPoolExecutor(jobs) as ex:list(ex.map(prepare,tasks))
if __name__=='__main__':
    import sys
    run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
