"""Misura l'archivio realmente scritto e confronta la ricostruzione byte per byte."""
import origami11 as og
from pathlib import Path
import tempfile,json,sys,time,hashlib
from concurrent.futures import ProcessPoolExecutor
def measure(t):
    p,root,profile,block=t
    rows=[]
    with tempfile.TemporaryDirectory() as d:
        dest=Path(d)/'archive.ogu'
        restored=Path(d)/'restored'
        start=time.monotonic()
        result=og.pack(p,dest,profile=profile,block=block,trace=rows.append)
        middle=time.monotonic()
        view=og.unpack(dest,restored)
        end=time.monotonic()
        og.require(result['stored']==dest.stat().st_size and result['sha256']==view['sha256'])
        with p.open('rb') as a,restored.open('rb') as b:
            while x:=a.read(1048576):og.require(x==b.read(len(x)))
            og.require(not b.read(1))
        with dest.open('rb') as f:archive_sha256=hashlib.file_digest(f,'sha256').hexdigest()
    result.update(file=p.name,profile=profile,block_size=block,archive_sha256=archive_sha256,pack_s=round(middle-start,5),
                  unpack_s=round(end-middle,5),verified=True,records=rows)
    with (root/(p.name+'.json')).open('x') as out:json.dump(result,out,indent=2)
    print(p.name,result['stored'],result['pack_s'],result['selected'],flush=True)
if __name__=='__main__':
    dest=Path(sys.argv[1]);jobs=int(sys.argv[2]);profile=sys.argv[3];block=int(sys.argv[4])
    ps=sorted([p for root in sys.argv[5:] for p in Path(root).iterdir() if p.is_file()],key=lambda p:-p.stat().st_size)
    if len(set(p.name for p in ps))!=len(ps):raise ValueError('Nomi duplicati')
    dest.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(jobs) as ex:list(ex.map(measure,[(p,dest,profile,block) for p in ps]))
