"""DIAG-01: read frozen v7 runs, measure CPU then optional CUDA hybrid prefill."""
import argparse
import fcntl
import json
import os
import platform
from pathlib import Path
import subprocess
import sys
import time
import traceback
import numpy as np
from backend import CPU, CUDA, selfcheck
from campaign import physical,code
from storage7 import save,record,sha,npfile
from inputs import read_old, diagnostic, digest
from experiment import backend_run,compare

HERE = Path(__file__).resolve().parent


def inventory():
    def run(*cmd):
        try:
            return subprocess.check_output(cmd,text=True,stderr=subprocess.STDOUT,timeout=10).strip()
        except (OSError,subprocess.SubprocessError) as e:
            return str(e)
    return dict(cpu=run('lscpu'),gpu=run('nvidia-smi','--query-gpu=index,name,uuid,driver_version,memory.total,memory.free',
                                     '--format=csv'),visible=os.getenv('CUDA_VISIBLE_DEVICES'),
                numa=run('numactl','--show'),compiler=run('g++','--version'),
                host=platform.node(),python=sys.version,numpy=np.__version__,
                time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))


def probe(device):
    try:
        g = CUDA(device)
    except (OSError,AttributeError,RuntimeError,MemoryError) as e:
        print(json.dumps(dict(status='UNAVAILABLE',reason=str(e))))
        return
    try:
        err = selfcheck(g)
        print(json.dumps(dict(status='READY',max_error=err,info=g.info)))
    finally:
        g.close()


def child(dest,which,device):
    m = record(dest/'manifest.json')
    os.sched_setaffinity(0,set(m['cpus']))
    src = Path(m['source'])
    paths,panels,old,checks,_ = read_old(src,m['size'],hash_inputs=False)
    if checks!=m['source_files']:
        raise ValueError('v7 results changed during execution')
    if m['diagnostic']['mode']!='unavailable':
        with np.load(dest/'holdout.npz',allow_pickle=False) as data:
            panels['diagnostic'] = data['ids']
            if digest(data['ids'])!=m['diagnostic']['sha256']:
                raise ValueError('diagnostic digest mismatch')
    dev = CPU() if which=='cpu' else CUDA(device)
    try:
        backend_run(dest/which,dev,m,paths,panels,old,len(m['cpus']),m['batch'])
    finally:
        dev.close()


def setup(root,src,dest,size,cpus,batch,holdout,fixture=False):
    paths,panels,_,checks,vocab = read_old(src,size,fixture=fixture)
    a,meta = diagnostic(root,paths,panels,vocab,holdout)
    sources = code()
    sources.update({'diag01/'+p.name:sha(p) for p in [*HERE.glob('*.py'),HERE/'run.sh',HERE/'mock_gpu.c']})
    m = dict(size=size,source=str(src),source_files=checks,cpus=cpus,batch=batch,
             diagnostic=meta,code=sources,fixture=fixture,python=platform.python_version(),
             numpy=np.__version__,host=platform.node(),
             compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0])
    path = dest/'manifest.json'
    dest.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if record(path)!=m:
            raise ValueError('Changed input, code or configuration. Use a fresh --out.')
    elif any(dest.iterdir()):
        raise ValueError('Nonempty model output without manifest')
    else:
        save(path,m)
    if a is not None:
        npfile(dest/'holdout.npz',ids=a)
    return m


def launch(dest,which,device,cpus):
    n = str(len(cpus))
    env = dict(os.environ,OPENBLAS_NUM_THREADS=n,MKL_NUM_THREADS=n,OMP_NUM_THREADS=n,
               BLIS_NUM_THREADS=n,NVIDIA_TF32_OVERRIDE='0')
    # Set affinity before loading threaded BLAS in the child.
    before = os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0,set(cpus))
        subprocess.run([sys.executable,'-u',str(HERE/'driver.py'),'_child',str(dest),which,str(device)],
                       env=env,check=True)
    finally:
        os.sched_setaffinity(0,before)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--sizes',nargs='+',type=int,choices=[32,72],default=[32,72])
    parser.add_argument('--v70',type=Path,help='directory containing 32 and 72 of frozen SVD run')
    parser.add_argument('--out',type=Path)
    parser.add_argument('--holdout',type=Path,help='trusted new validation IDs .npy [N,65]')
    parser.add_argument('--gpu',choices=['auto','off','required'],default='auto')
    parser.add_argument('--device',type=int,default=0,help='logical CUDA device after CUDA_VISIBLE_DEVICES')
    parser.add_argument('--threads',type=int,default=64)
    parser.add_argument('--batch',type=int,default=32)
    parser.add_argument('--preflight',action='store_true')
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    prev = (args.v70 or root/'private/origami-v70/svd').resolve(strict=True)
    out = (args.out or root/'private/origami-diag01/results').resolve()
    if (args.batch<1 or args.threads<1 or args.device<0 or root==Path('/') or
            out==prev or prev in out.parents or out in prev.parents or out==root
            or out in root.parents):
        parser.error('Invalid settings or unsafe destination')
    if out.exists() and any(out.iterdir()) and not (out/'.diag01').is_file():
        parser.error('Choose an empty output directory')
    out.mkdir(parents=True,exist_ok=True)
    (out/'.diag01').touch()
    lock = (out/'.lock').open('a')
    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    cpus = physical(args.threads)
    data = inventory()
    print('GPU inventory',data['gpu'],flush=True)
    gpu = {'status':'OFF'}
    if args.gpu!='off':
        try:
            probe_cmd = [sys.executable,str(HERE/'driver.py'),'_probe',str(args.device)]
            gpu = json.loads(subprocess.check_output(probe_cmd,text=True,timeout=120).strip().splitlines()[-1])
        except Exception as e:
            gpu = dict(status='PROBE_FAILED',reason=str(e))
    print('CUDA',gpu,flush=True)
    data.update(gpu_probe=gpu,cpus=cpus,batch=args.batch)
    save(out/'inventory.json',data)
    failed = gpu['status']=='PROBE_FAILED' or (args.gpu=='required' and gpu['status']!='READY')
    status = {}
    report = out/('preflight.json' if args.preflight else 'status.json')
    for size in dict.fromkeys(args.sizes):
        dest = out/str(size)
        s = status[str(size)] = dict(cpu='PENDING',cuda=gpu['status'])
        save(report,status)
        try:
            m = setup(root,prev/str(size),dest,size,cpus,args.batch,args.holdout)
            s.update(panel=m['diagnostic'],cpu='READY')
            if m['diagnostic']['mode'] in ('pilot_only','unavailable'):
                failed = True
                s['coverage'] = 'PARTIAL'
            print('PLAN',size,s,flush=True)
            save(report,status)
        except Exception as e:
            s.update(cpu='BLOCKED',reason=str(e))
            traceback.print_exc()
            failed = True
            save(report,status)
            continue
        if args.preflight:
            continue
        for which in ['cpu']+(['cuda'] if gpu['status']=='READY' else []):
            try:
                s[which] = 'RUNNING'
                save(report,status)
                launch(dest,which,args.device,cpus)
                s[which] = 'COMPLETE'
            except Exception as e:
                traceback.print_exc()
                failed = True
                s[which] = 'FAILED'
                s[which+'_error'] = str(e)
            save(report,status)
        if s['cpu']==s['cuda']=='COMPLETE':
            try:
                ok = compare(dest)
                s['comparison'] = 'PASS' if ok else 'REVIEW'
                failed |= not ok
            except Exception as e:
                traceback.print_exc()
                failed = True
                s['comparison'] = str(e)
        save(report,status)
    print(json.dumps(status,indent=2),flush=True)
    return 2 if failed else 0


if __name__=='__main__':
    if sys.argv[1:2]==['_probe']:
        probe(int(sys.argv[2]))
    elif sys.argv[1:2]==['_child']:
        child(Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]))
    else:
        sys.exit(main())
