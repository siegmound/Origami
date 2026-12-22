"""Origami 1.2 experimental, 8 MiB blocks, optional whole-file candidates."""
import origami11 as o
from origami11 import *
import bwt11,contexts8 as ctx,io,tempfile
CTX=5
WHOLE=128<<20
def inverse(mode,codec,b,n,history):
    if mode!=CTX:return o.invert(mode,codec,b,n,history)
    require(codec==0 and 1<=int.from_bytes(b[:4],'little')<=n)
    f=io.BytesIO(b);f.seek(4);left=2*n
    for _ in range(8):
        k,s,t=ctx.FRAME.unpack(get(f,9))
        require(k in (3,4) and s<=left and t<=len(b)-f.tell())
        left-=s;f.seek(t,1)
    require(left<2*n and f.tell()==len(b))
    f.seek(0)
    return ctx.inverse(f,n)
def context(data):
    h,d=ctx.byte.transformed(data,'bwt')
    return h[1:]+b''.join(min(ctx.frame('ans',p),ctx.frame('raw',p),key=len) for p in ctx.split(d))
def probe(x):
    s=x[:65536]
    return len(zs.ZstdCompressor(level=1).compress(s))/len(s)
def select(data,h,p):
    if p=='A':return o.choose(data,h,'max')
    n=len(data)
    for i,x in enumerate(reversed(h),1):
        if data==x:return BACK,0,bytes([i]),'repeat',{}
    best=(PLAIN,0,data,'store')
    def add(m,c,b,label):
        nonlocal best
        if b and len(b)<len(best[2]):best=m,c,b,label
    ratio=probe(data) if p=='H' else 0
    codecs=(Z19,LZ) if p>='D' else (LZ,)
    if n>=16:
        for c in codecs:add(PLAIN,c,deflate(c,data),KEYS[c])
    if n>=64:
        if ratio<.98:add(BWT,0,bwt11.encode(data),'rank')
        if p!='B':
            for label,x in folds11.candidates(data):
                for c in codecs:add(FOLD,c,deflate(c,x),'fold/'+KEYS[c])
        if p in 'FGH' and ratio<.90:add(CTX,0,context(data),'ctx')
    return *best,{}
def pack_stream(src,dst,block=MAX,profile='G',trace=None):
    require(MIN<=block<=MAX,'Dimensione dei blocchi non supportata')
    require(profile in tuple('ABCDEFGH'),'Profilo assente')
    write_all(dst,HEAD.pack(MAGIC if profile=="A" else b"ORIGU012",block))
    size=0;stored=HEAD.size;digest=hashlib.sha256()
    history=deque(maxlen=WINDOW)
    wins=Counter()
    while data:=get(src,block,allow_short=True):
        n=len(data)
        mode,codec,b,label,costs=select(data,history,profile)
        require(0<len(b)<=n)
        require(inverse(mode,codec,b,n,history)==data,'Verifica del blocco fallita')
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
    require(magic in (MAGIC,b"ORIGU012") and MIN<=block<=(WHOLE if magic!=MAGIC else MAX))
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
        out=inverse(mode,codec,b,n,history)
        if dst is not None:write_all(dst,out)
        digest.update(out)
        size+=n;count+=1;short=n<block
        history.append(out)
def pack(src,dst,profile='G',block=MAX):
    with open(src,'rb') as f,fresh(dst) as g:
        r=pack_stream(f,g,block,profile)
        n=r['raw']
        if profile in 'EFGH' and block<n<=WHOLE:
            f.seek(0);x=f.read()
            require(len(x)==n and hashlib.sha256(x).hexdigest()==r['sha256'])
            def compete(mode,c,b,label):
                r.setdefault('whole',{})[label]=len(b)+80
                if len(b)+80>=r['stored']:return
                require(inverse(mode,c,b,n,[])==x)
                g.seek(0);g.truncate()
                write_all(g,HEAD.pack(b'ORIGU012',n))
                write_all(g,REC.pack(mode,c,n,len(b),checksum(mode,c,n,b)))
                write_all(g,b)
                end=END.pack(n,bytes.fromhex(r['sha256']))
                write_all(g,REC.pack(255,0,0,len(end),checksum(255,0,0,end)))
                write_all(g,end)
                r.update(stored=g.tell(),blocks=1,selected={label:1})
            ratio=probe(x) if profile=='H' else 0
            if profile in 'EGH' and ratio<.98:compete(PLAIN,LZ,deflate(LZ,x),'whole_lz')
            if profile in 'FGH' and ratio<.9:compete(CTX,0,context(x),'whole_ctx')
    return r
def unpack(src,dst,limit=None):
    with open(src,'rb') as f,fresh(dst) as g:return unpack_stream(f,g,limit)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['pack','unpack'])
    parser.add_argument('source');parser.add_argument('dest')
    parser.add_argument('--profile',choices=list('ABCDEFGH'),default='G')
    a=parser.parse_args()
    print(pack(a.source,a.dest,a.profile) if a.action=='pack' else unpack(a.source,a.dest))
