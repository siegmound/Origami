import origami12 as o
import os,json,sys,resource,time,hashlib,random,tempfile,csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
def phase(fn,*args):
    rd,wr=os.pipe()
    pid=os.fork()
    if not pid:
        os.close(rd)
        try:
            t=time.perf_counter();c=time.process_time()
            r=fn(*args)
            r.update(cpu=time.process_time()-c,wall=time.perf_counter()-t,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            os.write(wr,json.dumps(r).encode())
        except BaseException:
            import traceback
            traceback.print_exc();os._exit(1)
        os._exit(0)
    os.close(wr)
    with os.fdopen(rd,'rb') as f:raw=f.read()
    assert os.waitpid(pid,0)[1]==0
    return json.loads(raw)
def run(t):
    p,k,out,digest=t
    target=out/(p.name+'.'+k+'.json')
    if target.exists():return
    with tempfile.TemporaryDirectory() as d:
        a=Path(d)/'archive';b=Path(d)/'restored'
        r=phase(o.pack,p,a,k)
        s=phase(o.unpack,a,b)
        o.require(r['sha256']==s['sha256']==digest and a.stat().st_size==r['stored'] and p.read_bytes()==b.read_bytes())
        row=dict(file=p.name,profile=k,pack=r,unpack=s,verified=True)
        target.write_text(json.dumps(row))
        print(p.name,k,r['stored'],round(r['wall'],3),flush=True)
if __name__=='__main__':
    out=Path(sys.argv[1]);out.mkdir(exist_ok=True)
    ref={r['file']:r['sha256'] for r in csv.DictReader(open('results/files.csv',encoding='utf-8-sig'))}
    if Path('holdout.json').exists():ref.update(json.load(open('holdout.json')))
    tasks=[]
    for root in sys.argv[4:]:
        for p in Path(root).iterdir():
            if p.name not in ref:continue
            digest=hashlib.sha256(p.read_bytes()).hexdigest()
            if digest!=ref[p.name]:print('MISMATCH',p);continue
            tasks.extend((p,k,out,digest) for k in sys.argv[3])
    random.Random(120).shuffle(tasks)
    tasks.sort(key=lambda t: -t[0].stat().st_size)
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:list(pool.map(run,tasks))
