"""Origami rANS8. Byte, precisione 12 bit, ordini zero e uno."""
import ctypes as ct
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import zlib

_R = 4096
_L = 1 << 23
_MAX = 2**32-1
_CRC = struct.Struct('<I')


def _native():
    if os.getenv("ORIGAMI_RANS_PYTHON") == '1':
        return None, None
    cc = shutil.which(os.getenv('CC','gcc')) or shutil.which('clang')
    if not cc:
        return None, None
    folder=tempfile.TemporaryDirectory(prefix='origami8_',ignore_cleanup_errors=True)
    libfile=Path(folder.name)/('rans8.dll' if os.name=='nt' else 'rans8.so')
    flags=['-O3','-std=c99','-shared']
    if os.name!='nt':flags.append('-fPIC')
    try:
        subprocess.run([cc,*flags,str(Path(__file__).with_suffix('.c').resolve()),'-o',str(libfile)],
                       stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True)
        lib=ct.CDLL(str(libfile))
    except (OSError,subprocess.CalledProcessError):
        folder.cleanup()
        return None,None
    lib.rg_encode.argtypes=[ct.c_char_p,ct.c_size_t,ct.c_uint,ct.c_void_p,ct.c_size_t]
    lib.rg_encode.restype=ct.c_size_t
    lib.rg_decode.argtypes=[ct.c_char_p,ct.c_size_t,ct.c_void_p,ct.c_size_t]
    lib.rg_decode.restype=ct.c_int
    return folder,lib


_folder,_lib=_native()
BACKEND='C' if _lib else 'Python'


def _check(cond):
    if not cond: raise ValueError('Flusso rANS8 non valido')


def _crc(data,n):
    return _CRC.pack(zlib.crc32(data,zlib.crc32(n.to_bytes(4,'little'))))


def encode(data: bytes)->bytes:
    data=bytes(data)
    n=len(data)
    _check(n<=_MAX)
    if _lib:
        buf=ct.create_string_buffer(2*n+150000)
        def run(order):
            size=_lib.rg_encode(data,n,order,buf,len(buf))
            if not size:raise MemoryError('Codifica rANS8 fallita')
            return buf[:size]
    else:
        def run(order):
            return _encode_py(data,order)
    a=run(0)
    b=run(1)
    frame=b if len(b)<len(a) else a
    return frame+_crc(frame,n)


def decode(blob: bytes,expected:int)->bytes:
    _check(isinstance(expected,int) and 0<=expected<=_MAX and len(blob)>=11)
    frame=bytes(blob[:-4])
    _check(frame[0] in (0xa0,0xa1) and blob[-4:]==_crc(frame,expected))
    if _lib:
        buf=ct.create_string_buffer(max(1,expected))
        _check(_lib.rg_decode(frame,len(frame),buf,expected)==1)
        return buf[:expected]
    return _decode_py(frame,expected)


def _model_py(hist):
    total=sum(hist.values())
    symbols=sorted(hist)
    freqs={k:max(1,(hist[k]*_R+total//2)//total) for k in symbols}
    err={k:hist[k]*_R-freqs[k]*total for k in symbols}
    remaining=_R-sum(freqs.values())
    while remaining:
        sign=1 if remaining>0 else -1
        k=max((k for k in symbols if freqs[k]+sign>0),key=lambda k:sign*err[k])
        freqs[k]+=sign
        err[k]-=sign*total
        remaining-=sign
    model=bytearray([len(symbols)-1])
    if len(symbols)<=32:model.extend(symbols)
    else:model.extend(sum(1<<k for k in symbols).to_bytes(32,'little'))
    row={}
    base=0
    for k in symbols:
        f=freqs[k]
        row[k]=(f,base)
        base+=f
        if k!=symbols[-1]:
            if f>=128:model.extend((128|(f&127),f>>7))
            else:model.append(f)
    return model,row


def _encode_py(data,order):
    from collections import Counter,defaultdict
    counts=defaultdict(Counter)
    if order:
        ctx=0
        for sym in data:
            counts[ctx][sym]+=1
            ctx=sym
    else:counts[0].update(data)
    if not data:counts[0][0]=1
    header=bytearray([0xa0|order])
    if order:header.append(len(counts)-1)
    rows={}
    for k in sorted(counts):
        if order:header.append(k)
        model,rows[k]=_model_py(counts[k])
        header.extend(model)
    state=_L
    stack=bytearray()
    for i in range(len(data)-1,-1,-1):
        ctx=data[i-1] if order and i else 0
        f,base=rows[ctx][data[i]]
        while state>=f<<19:
            stack.append(state&255)
            state>>=8
        q,rem=divmod(state,f)
        state=(q<<12)+rem+base
    header.extend(state.to_bytes(4,'little'))
    stack.reverse()
    header.extend(stack)
    return bytes(header)


def _decode_py(frame,expected):
    from bisect import bisect_right
    pos=1
    order=frame[0]&1
    def take():
        nonlocal pos
        _check(pos<len(frame))
        p=pos
        pos+=1
        return frame[p]
    rows={}
    previous=-1
    for _ in range(take()+1 if order else 1):
        ctx=take() if order else 0
        _check(ctx>previous)
        previous=ctx
        count=take()+1
        if count<=32:
            syms=[take() for _ in range(count)]
            _check(syms==sorted(set(syms)))
        else:
            mask=int.from_bytes(bytes(take() for _ in range(32)),'little')
            syms=[k for k in range(256) if mask>>k&1]
            _check(len(syms)==count)
        cum=[0]
        for _ in range(count-1):
            f=take()
            if f>=128:
                high=take()
                _check(0<high<32)
                f=(f&127)|(high<<7)
            _check(f>0 and cum[-1]+f<_R)
            cum.append(cum[-1]+f)
        cum.append(_R)
        rows[ctx]=syms,cum
    state=int.from_bytes(bytes(take() for _ in range(4)),'little')
    _check(_L<=state<_L<<8)
    out=bytearray(expected)
    ctx=0
    for i in range(expected):
        _check(ctx in rows)
        syms,cum=rows[ctx]
        idx=state&(_R-1)
        j=bisect_right(cum,idx)-1
        out[i]=sym=syms[j]
        state=(cum[j+1]-cum[j])*(state>>12)+idx-cum[j]
        while state<_L:state=(state<<8)|take()
        if order:ctx=sym
    _check(pos==len(frame) and state==_L)
    return bytes(out)
