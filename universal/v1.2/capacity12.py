"""Separate 4 GiB + 37 B streaming test from large11."""
from bench12 import *
from large11 import Compare
def check(src,a):
    with open(src,'rb') as f,open(a,'rb') as g:
        r=o.unpack_stream(g,Compare(f))
        o.require(not f.read(1));return r
if __name__=='__main__':
    dest=Path('capacity');dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        src=Path(d)/'data';a=Path(d)/'archive'
        piece=bytes(range(256))*4096
        with src.open('xb') as f:
            for i in range(512):f.write(bytes([i%4])+piece[1:]+piece*7)
            f.write(piece[:37])
        for k in 'ABCDEFGH':
            r=phase(o.pack,src,a,k)
            s=phase(check,src,a)
            o.require(r['raw']==s['raw']==(1<<32)+37 and r['stored']==a.stat().st_size and r['sha256']==s['sha256']==json.load(open('results/large.json'))['sha256'])
            a.unlink()
            (dest/(k+'.json')).write_text(json.dumps(dict(profile=k,pack=r,unpack=s,verified=True)))
            print(k,r['stored'],r['wall'],s['wall'],flush=True)
