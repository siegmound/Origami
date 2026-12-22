"""Codifiche indipendenti sull'intero file. Soltanto per gli input del benchmark."""
import bz2,lzma,gzip,json,time,sys,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import zstandard as zs
def baseline(p):
    data=p.read_bytes()
    sizes={};dur={}
    for key,encode,decode in [
        ('z9',zs.ZstdCompressor(level=9).compress,zs.ZstdDecompressor().decompress),
        ('z19',zs.ZstdCompressor(level=19).compress,zs.ZstdDecompressor().decompress),
        ('gzip9',lambda x:gzip.compress(x,compresslevel=9,mtime=0),gzip.decompress),
        ('bzip2',lambda x:bz2.compress(x,compresslevel=9),bz2.decompress),
        ('xz6',lambda x:lzma.compress(x,format=lzma.FORMAT_XZ,preset=6),lzma.decompress)]:
        now=time.monotonic()
        b=encode(data)
        dur[key]=round(time.monotonic()-now,5)
        if decode(b)!=data:raise ValueError((p,key))
        sizes[key]=len(b)
    print(p.name,sizes,flush=True)
    return dict(file=p.name,source=len(data),sha256=hashlib.sha256(data).hexdigest(),sizes=sizes,encode_s=dur)
if __name__=='__main__':
    dest=Path(sys.argv[1])
    paths=sorted([p for root in sys.argv[3:] for p in Path(root).iterdir() if p.is_file()],key=lambda p:-p.stat().st_size)
    if len(set(p.name for p in paths))!=len(paths):raise ValueError('Nomi duplicati')
    dest.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(int(sys.argv[2])) as ex:
        for record in ex.map(baseline,paths):
            (dest/(record['file']+'.json')).write_text(json.dumps(record,indent=2))
