"""Origami Universal 1.1. Compressione a blocchi indipendente dal formato dei dati."""
from __future__ import annotations
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[var]='1'
import hashlib,struct,lzma,bz2,zlib,time,argparse,json
from collections import Counter,deque
from pathlib import Path
from contextlib import contextmanager
import zstandard as zs
import folds11,tiles11
MAGIC=b'ORIGU011'
HEAD=struct.Struct('<8sI')
REC=struct.Struct('<BBIII')
END=struct.Struct('<Q32s')
MAX=8*1024*1024
MIN=4096
WINDOW=4
PLAIN,FOLD,TILES,BWT,BACK=range(5)
STORED,Z9,Z19,LZ,BZ=range(5)
KEYS=('store','z9','z19','lzma2','bz2')
FILTER=[{'id':lzma.FILTER_LZMA2,'dict_size':8<<20,'preset':6}]
def require(x,msg='Archivio danneggiato o incompatibile'):
    if not x:raise ValueError(msg)
def write_all(f,data):
    view=memoryview(data)
    while view:
        used=f.write(view)
        if used is None or not 0<used<=len(view):
            raise OSError('Scrittura incompleta')
        view=view[used:]
def get(f,n,allow_short=False):
    first=f.read(n)
    if len(first)==n:return first
    parts=[first]
    left=n-len(first)
    while parts[-1] and left:
        parts.append(f.read(left))
        left-=len(parts[-1])
    require(not left or allow_short,'File troncato')
    return b''.join(parts)
def deflate(codec,data):
    if codec==STORED:return data
    if codec==Z9:return zs.ZstdCompressor(level=9).compress(data)
    if codec==Z19:return zs.ZstdCompressor(level=19).compress(data)
    if codec==LZ:return lzma.compress(data,format=lzma.FORMAT_RAW,filters=FILTER)
    if codec==BZ:return bz2.compress(data,compresslevel=9)
    raise ValueError('Codec sconosciuto')
def inflate(codec,b,limit):
    if codec==STORED:out=b
    elif codec in (Z9,Z19):
        require(0<=zs.frame_content_size(b)<=limit)
        require(zs.get_frame_parameters(b).window_size<=MAX*2)
        out=zs.ZstdDecompressor().decompress(b,max_output_size=limit+1,allow_extra_data=False)
    elif codec in (LZ,BZ):
        dec=(lzma.LZMADecompressor(format=lzma.FORMAT_RAW,filters=FILTER) if codec==LZ else bz2.BZ2Decompressor())
        out=dec.decompress(b,max_length=limit+1)
        require(dec.eof and not dec.unused_data)
    else:raise ValueError('Codec sconosciuto')
    require(len(out)<=limit)
    return out
def invert(mode,codec,b,n,history):
    if mode==BACK:
        require(codec==STORED and len(b)==1 and 1<=b[0]<=len(history))
        out=history[-b[0]]
    elif mode==BWT:
        import bwt11
        require(codec==STORED)
        out=bwt11.decode(b,n)
    elif mode in (PLAIN,FOLD,TILES):
        m=inflate(codec,b,n+(folds11.HEADER.size if mode==FOLD else 0))
        out=(folds11.restore(m,n) if mode==FOLD else tiles11.restore(m,n) if mode==TILES else m)
    else:raise ValueError('Trasformazione sconosciuta')
    require(len(out)==n)
    return out
def choose(data,history,profile):
    n=len(data)
    costs={}
    best=None
    def add(mode,codec,b,name):
        nonlocal best
        if b is None:return
        costs[name]=len(b)
        if best is None or len(b)<len(best[2]):best=(mode,codec,b,name)
    add(PLAIN,STORED,data,'direct/store')
    for dist,prev in enumerate(reversed(history),1):
        if prev==data:
            add(BACK,STORED,bytes([dist]),'repeat')
            return (*best,costs)
    def attempt(mode,label,content,codecs):
        for codec in codecs:add(mode,codec,deflate(codec,content),label+'/'+KEYS[codec])
    if n>=16:
        attempt(PLAIN,'direct',data,(Z9,Z19,LZ,BZ) if profile=='max' else (Z9,))
    if n>=64:
        # Stesse prove per qualsiasi sequenza, senza consultare nome, percorso o tipo.
        if profile=='max':
            import bwt11
            add(BWT,STORED,bwt11.encode(data),'bwt/rank')
        for label,x in folds11.candidates(data):
            attempt(FOLD,'fold/'+label,x,(Z9,Z19,LZ) if profile=='max' else (Z9,))
        for label,x in tiles11.candidates(data):
            attempt(TILES,'tiles/'+label,x,(STORED,Z9,Z19,LZ) if profile=='max' else (STORED,Z9))
    return (*best,costs)

def checksum(mode,codec,n,b):
    return zlib.crc32(b,zlib.crc32(struct.pack('<BBII',mode,codec,n,len(b))))
def pack_stream(src,dst,block=MAX,profile='max',trace=None):
    require(MIN<=block<=MAX,'Dimensione dei blocchi non supportata')
    require(profile in ('fast','max'),'Profilo assente')
    write_all(dst,HEAD.pack(MAGIC,block))
    size=0;stored=HEAD.size;digest=hashlib.sha256()
    history=deque(maxlen=WINDOW)
    wins=Counter()
    while data:=get(src,block,allow_short=True):
        n=len(data)
        mode,codec,b,label,costs=choose(data,history,profile)
        require(0<len(b)<=n)
        require(invert(mode,codec,b,n,history)==data,'Verifica del blocco fallita')
        rec=REC.pack(mode,codec,n,len(b),checksum(mode,codec,n,b))
        write_all(dst,rec);write_all(dst,b)
        if trace is not None:trace(dict(start=size,raw=n,chosen=label,payload=len(b),costs=costs))
        wins[label.split('/')[0]+'/'+KEYS[codec] if mode in (FOLD,TILES) else label]+=1
        size+=n;stored+=REC.size+len(b)
        digest.update(data)
        history.append(data)
    end=END.pack(size,digest.digest())
    write_all(dst,REC.pack(255,0,0,len(end),checksum(255,0,0,end)))
    write_all(dst,end)
    return dict(raw=size,stored=stored+REC.size+len(end),sha256=digest.hexdigest(),blocks=sum(wins.values()),selected=dict(wins))
def unpack_stream(src,dst=None,limit=None):
    magic,block=HEAD.unpack(get(src,HEAD.size))
    require(magic==MAGIC and MIN<=block<=MAX)
    history=deque(maxlen=WINDOW)
    size=0;digest=hashlib.sha256();count=0;short=False
    while True:
        mode,codec,n,k,crc=REC.unpack(get(src,REC.size))
        if mode==255:
            require((codec,n,k)==(0,0,END.size))
            end=get(src,k)
            require(checksum(mode,codec,n,end)==crc)
            total,expected=END.unpack(end)
            require(size==total and digest.digest()==expected and not src.read(1),'Controllo finale fallito')
            return dict(raw=size,sha256=digest.hexdigest(),blocks=count)
        require(not short and 0<k<=n<=block)
        require(limit is None or size+n<=limit,'Limite di uscita superato')
        b=get(src,k)
        require(checksum(mode,codec,n,b)==crc,'Controllo del blocco fallito')
        out=invert(mode,codec,b,n,history)
        if dst is not None:write_all(dst,out)
        digest.update(out)
        size+=n;count+=1;short=n<block
        history.append(out)
@contextmanager
def fresh(dest):
    f=Path(dest).open('xb')
    try:
        with f:yield f
    except BaseException:
        Path(dest).unlink(missing_ok=True)
        raise
def pack(src,dst,**opts):
    with Path(src).open('rb') as f, fresh(dst) as g:return pack_stream(f,g,**opts)
def unpack(src,dst,limit=None):
    with Path(src).open('rb') as f, fresh(dst) as g:return unpack_stream(f,g,limit)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest='action',required=True)
    for act in ('pack','unpack','verify'):
        p=subs.add_parser(act)
        p.add_argument('source',type=Path)
        if act!='verify':p.add_argument('dest',type=Path)
        if act=='pack':
            p.add_argument('--profile',choices=['fast','max'],default='max')
            p.add_argument('--block-kib',type=int,default=8192)
        else:p.add_argument('--limit',type=int,help='Numero massimo di byte da ricostruire')
    a=parser.parse_args()
    start=time.monotonic()
    if a.action=='pack':result=pack(a.source,a.dest,block=a.block_kib*1024,profile=a.profile)
    elif a.action=='unpack':result=unpack(a.source,a.dest,a.limit)
    else:
        with a.source.open('rb') as f:result=unpack_stream(f,limit=a.limit)
    result['seconds']=round(time.monotonic()-start,4)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
