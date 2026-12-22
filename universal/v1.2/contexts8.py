"""Riordino in 8 flussi per contesto causale dei ranghi MTF, senza trasmettere la permutazione."""
import ctypes as ct,io,struct,json,time,sys
from pathlib import Path
import numpy as np
from streams8 import *
import byte8 as byte
from concurrent.futures import ProcessPoolExecutor
LIMITS=(0,2,5,10,15,20,28,40)
BITS=np.array([i.bit_length() for i in range(256)],'u1')
def split(data):
    a=np.frombuffer(data,'u1')
    b=BITS[a]
    ctx=np.zeros(len(a),'u1')
    for j in range(1,8):ctx[j:]+=b[:-j]
    bins=np.searchsorted(np.array(LIMITS,'u1'),ctx,side='right').astype('u1')
    return [a[bins==i].tobytes() for i in range(1,9)]
def undo(parts):
    size=sum(map(len,parts))
    if byte._fn:
        fn=byte._cache.module.ctxdecode
        fn.argtypes=[ct.c_char_p,ct.c_size_t,ct.POINTER(ct.c_uint32),ct.c_void_p]
        fn.restype=ct.c_int
        out=ct.create_string_buffer(max(1,size))
        check(fn(b''.join(parts),size,(ct.c_uint32*8)(*map(len,parts)),out)==1)
        return out[:size]
    import bisect
    out=bytearray();its=list(map(iter,parts));s=0
    for j in range(size):
        k=bisect.bisect_right(LIMITS,s)-1
        b=next(its[k],None);check(b!=None);out.append(b)
        s+=b.bit_length()
        if j>=7:s-=out[j-7].bit_length()
    return bytes(out)
def inverse(f,n):
    idx,=struct.unpack('<I',take(f,4))
    data=undo([unframe(f) for _ in range(8)])
    if not n:check(not idx and not data);return b''
    if n==1:check(idx==1);return byte.mtf(data,n)
    return byte.div.inverse_bw_transform(idx,byte.mtf(data,n)).tobytes()
def encode(prefix,data):
    streams=split(data)
    opts={k:bytearray(prefix) for k in (*KEYS,'mix')}
    records=[]
    for part in streams:
        coded={k:frame(k,part) for k in (*KEYS,'raw')}
        for c in coded.values():check(unframe(io.BytesIO(c))==part)
        which=best(coded)
        records.append(dict(n=len(part),sha256=sha(part).hex(),winner=which,sizes={k:len(b) for k,b in coded.items()}))
        for k,r in opts.items():r.extend(coded[which if k=='mix' else k])
    return opts,records
def task(inputs):
    p,base=inputs;start=time.monotonic();raw=p.read_bytes()
    with (base/p.name/'bwt'/'z9').open('rb') as f:
        check(take(f,49)==head(raw)+b'B')
        index=take(f,4)
        data=unframe(f)
    opts,records=encode(head(raw)+b'C'+index,data)
    dest=base/p.name/'ctx';dest.mkdir(exist_ok=True,parents=True)
    for k,b in opts.items():(dest/k).write_bytes(b)
    with (dest/'mix').open('rb') as f:
        check(take(f,49)==head(raw)+b'C' and inverse(f,len(raw))==raw and not f.read(1))
    row=dict(sizes={k:len(b) for k,b in opts.items()},streams=records,verified=True,elapsed=time.monotonic()-start)
    (dest/'result.json').write_text(json.dumps(row,indent=2))
    print(p.name,row['sizes'],round(row['elapsed'],2),flush=True)
def run(corp,base,jobs):
    tasks=[(p,base) for p in sorted(corp.iterdir(),key=lambda p:-p.stat().st_size) if not (base/p.name/'ctx'/'result.json').exists()]
    with ProcessPoolExecutor(jobs) as ex:list(ex.map(task,tasks))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
