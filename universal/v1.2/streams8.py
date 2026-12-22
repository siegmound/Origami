"""Frame a formato comune. I quattro codec ricevono gli stessi byte."""
import struct,lzma,hashlib,time
import zstandard as zs
import rans8
from pathlib import Path
KEYS=('z9','z19','lz','ans')
F=[{'id':lzma.FILTER_LZMA2,'preset':6}]
FRAME=struct.Struct('<BII')
HEAD=struct.Struct('<8sQ32s')
MAGIC=b'ORIGAMI8'
def check(b,err='Archivio danneggiato o incompatibile'):
    if not b:raise ValueError(err)
def sha(b):return hashlib.sha256(b).digest()
def head(raw):return HEAD.pack(MAGIC,len(raw),sha(raw))
def take(f,n):
    b=f.read(n); check(len(b)==n);return b
def compress(k,data):
    if k=='lz':return lzma.compress(data,format=lzma.FORMAT_RAW,filters=F)
    if k=='ans':return rans8.encode(data)
    if k=='raw':return data
    return zs.ZstdCompressor(level=int(k[1:])).compress(data)
def unframe(f):
    code,n,size=FRAME.unpack(take(f,FRAME.size))
    check(code<=4)
    b=take(f,size)
    if code==4:x=b
    elif code==3:x=rans8.decode(b,n)
    elif code==2:
        obj=lzma.LZMADecompressor(format=lzma.FORMAT_RAW,filters=F)
        x=obj.decompress(b,max_length=n+1)
        check(obj.eof and not obj.unused_data)
    else:
        check(zs.frame_content_size(b)==n)
        x=zs.ZstdDecompressor().decompress(b,allow_extra_data=False)
    check(len(x)==n)
    return x
def frame(k,data):
    b=compress(k,data)
    return FRAME.pack((KEYS+('raw',)).index(k),len(data),len(b))+b
def best(opts):return min(opts,key=lambda k:len(opts[k]))
