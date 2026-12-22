"""Ordinamento delle rotazioni di una sequenza e modello adattivo di ranghi e ripetizioni."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
import ctypes as ct
import struct,shutil,tempfile,subprocess
from pathlib import Path
import pydivsufsort as div

def build():
    if os.getenv('ORIGAMI_PORTABLE')=='1':return None,None
    cc=shutil.which(os.environ.get('CC','gcc')) or shutil.which('clang')
    if not cc:return None,None
    tmp=tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    libfile=Path(tmp.name)/('rank11.dll' if os.name=='nt' else 'rank11.so')
    try:
        subprocess.run([cc,'-std=c99','-O3','-shared',*(['-fPIC'] if os.name!='nt' else []),
            str(Path(__file__).with_name('rank11.c').resolve()),'-o',str(libfile)],
            capture_output=True,check=True)
        lib=ct.CDLL(str(libfile))
        fn=lib.rank11
        fn.argtypes=[ct.c_char_p,ct.c_size_t,ct.c_void_p,ct.c_size_t,ct.c_int]
        fn.restype=ct.c_size_t
        return tmp,fn
    except (OSError,subprocess.CalledProcessError,AttributeError):
        tmp.cleanup()
        return None,None
_temp,_fn=build()
def encode(data):
    n=len(data)
    if n<16:return None
    idx,raw=div.bw_transform(data)
    if not 1<=int(idx)<=n:raise ValueError('Indice BWT inatteso')
    if _fn:
        buf=ct.create_string_buffer(n)
        size=_fn(raw.tobytes(),n,buf,n,0)
        if not size:return None
        payload=buf[:size]
    else:
        import rankportable
        payload=rankportable.encode(raw.tobytes())
        if len(payload)>n:return None
    return struct.pack('<I',int(idx))+payload
def decode(blob,n):
    if not 16<=n<=8388608 or len(blob)<8:raise ValueError('BWT incompleto')
    idx=struct.unpack_from('<I',blob)[0]
    if not 1<=idx<=n:raise ValueError('Indice BWT non valido')
    if _fn:
        buf=ct.create_string_buffer(n)
        if _fn(blob[4:],len(blob)-4,buf,n,1)!=n:raise ValueError('Dati BWT corrotti')
        raw=buf.raw
    else:
        import rankportable
        raw=rankportable.decode(blob[4:],n)
    return div.inverse_bw_transform(idx,raw).tobytes()
