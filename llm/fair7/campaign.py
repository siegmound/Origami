"""Origami LLM v7.0. Offline controlled ablation of the two rank-4 factors of v6 A."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import platform
import re
import resource
import shutil
import subprocess
import sys
import time
import traceback
import numpy as np
from storage7 import (atomic, discover, fingerprints, inventory, npfile, panel_files,
                      read_index, record, save, sha)
from scale_plan import MODELS
from panels7 import load_panels
from measure7 import compare, fit_stage, quality_stage, timing

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]

def code():
    files=list(HERE.glob('*.py'))+[HERE/'run.sh',REPO/'tools/scale_plan.py']
    files += [REPO/'v6'/n for n in ('decode.cpp','decode.py','runtime6.py','evaluate.py','speed.py')]
    files += [REPO/'base/v5/src'/n for n in ('linear.cpp','lookup4.cpp')]
    return {str(p.relative_to(REPO)):sha(p) for p in files}

def physical(limit):
    allowed=sorted(os.sched_getaffinity(0))
    cores={}
    for c in allowed:
        base=Path(f'/sys/devices/system/cpu/cpu{c}/topology')
        try:pair=tuple((base/n).read_text().strip() for n in ('physical_package_id','core_id'))
        except OSError:pair=(c,)
        cores.setdefault(pair,c)
    return list(cores.values())[:limit]

def prior(root):
    # The local report is optional. Its rounded numbers are a consistency check only.
    expected={}
    for p in (root/'private/RAPPORTO.md',root/'RAPPORTO.md'):
        if not p.is_file():continue
        for line in p.read_text().splitlines():
            parts=[s.strip() for s in line.strip().replace('\\','').replace('**','').strip('|').split('|')]
            if len(parts)<7 or not re.fullmatch(r'(7|32|72)B',parts[0]):continue
            if parts[1] not in ('BF16','A','D') or parts[4] not in ('history','confirmation'):continue
            try:
                entry=dict(ppl=float(parts[6].replace(',','.')),size=int(parts[2]))
            except ValueError:continue
            label='BF' if parts[1]=='BF16' else parts[1]
            expected.setdefault(parts[0][:-1],{}).setdefault(parts[4],{})[label]=entry
        break
    return expected

def resolve_ids(files,paths,size,spec):
    archive=Path(paths['A'])
    index=read_index(archive)
    offset,dt,shape=index['arrays']['_tokenizer']
    if dt!='|u1' or len(shape)!=1 or shape[0]>64<<20:raise ValueError('invalid tokenizer')
    from tokenizers import Tokenizer
    with archive.open('rb') as f:
        f.seek(offset)
        tok=Tokenizer.from_str(f.read(shape[0]).decode())
    bf_token=Path(paths['BF'])/'tokenizer.json'
    if bf_token.is_file() and json.loads(Tokenizer.from_file(str(bf_token)).to_str())!=json.loads(tok.to_str()):
        raise ValueError('BF16 and A tokenizers differ')
    return load_panels(panel_files(files,paths['BF'],size,spec.get('data')),tok,spec.get('panels'))

def child(run,stage):
    spec=record(run/'manifest.json')
    cfg=spec['settings']
    os.sched_setaffinity(0,set(cfg['cpus']))
    files=spec['files']
    with np.load(run/'panels.npz',allow_pickle=False) as p:
        panels={k:p[k] for k in p.files}
    start=time.monotonic()
    if stage=='fit':result=fit_stage(files,panels,run,cfg)
    elif stage=='timing':result=timing(files,panels,run,cfg)
    else:result=quality_stage(stage,files,panels,run,cfg)
    result.update(seconds_process=time.monotonic()-start,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    save(run/(stage+'.json'),result)

def execute(run,stage,settings):
    path=run/(stage+'.json')
    if not path.is_file():
        speed=stage=='timing'
        count=str(settings['threads'])
        blas='1' if speed else count
        env=dict(os.environ,OPENBLAS_NUM_THREADS=blas,OMP_NUM_THREADS=count,
                 BLIS_NUM_THREADS=blas,MKL_NUM_THREADS=blas,
                 OMP_WAIT_POLICY='ACTIVE' if speed else 'PASSIVE',GOMP_SPINCOUNT='1000000' if speed else '40000')
        print('START',run.name,stage,flush=True)
        subprocess.run([sys.executable,'-u',str(HERE/'campaign.py'),'_stage',str(run),stage],
                       check=True,env=env)
    else:print('RESUME',stage,flush=True)
    data=record(path)
    if stage=='fit':
        if len(data['factors'])!=data['projections']:raise ValueError('factor count')
        for k,digest in data['factors'].items():
            if sha(run/'factors'/k)!=digest:raise ValueError(f'factor checksum {k}')
        if data['materialized'] and sha(run/'V70.oq6')!=data['sha256']:raise ValueError('bad V70.oq6 digest')
    return data

def verify_prior(expected,panels,records,files):
    checks={}
    for panel in panels:
        for name,reference in expected.get(panel,{}).items():
            if name not in records:continue
            value=records[name]['panels'][panel]['ppl']
            ok=abs(value-reference['ppl'])<=.001
            if name!='BF':ok &= Path(files[name]).stat().st_size==reference['size']
            checks[panel+'/'+name]=dict(expected_ppl=reference['ppl'],observed_ppl=value,match=bool(ok))
    return checks

def verdict(size,params,fit,comparison,paired,checks,fixture):
    bpw=fit['archive_bytes']*8/params
    out=dict(bits_per_parameter=bpw,within_budget=bpw<=4.2 and (size!=7 or fit['archive_bytes']<4_000_000_000))
    if fixture:out['decision']='SYNTHETIC_ONLY';return out
    if any(not c['match'] for c in checks.values()):out['decision']='REFERENCE_MISMATCH';return out
    if not out['within_budget']:out['decision']='FAIL_SIZE';return out
    if 'confirmation' not in comparison:out['decision']='HISTORY_ONLY';return out
    quality=comparison['confirmation']['V70']['delta_pct']
    if quality['lo']>1:out['decision']='FAIL_PPL'
    elif paired is None:out['decision']='SPEED_UNAVAILABLE'
    elif paired['ratio_ci']['hi']<1:out['decision']='FAIL_SPEED'
    elif quality['hi']<=1 and paired['ratio_ci']['lo']>=1:
        out['decision']='MEETS_REPLAY_THRESHOLDS' if fit['materialized'] else 'OVERLAY_ONLY'
    else:out['decision']='INCONCLUSIVE'
    return out

def report(run,result):
    v=result['verdict']
    fit=result['stages']['fit']
    settings=result['settings']
    lines=[f"# Origami v7.0 · {result['size']}B · {settings['method']}",'',
           f"**{v['decision']}**",'',
           'Replica sui pannelli disponibili. Non costituisce una conferma su testi mai osservati.',
           'Le variazioni relative di PPL sono percentuali. Gli intervalli al 95% usano 50.000 repliche appaiate per articolo.',
           '',f"Archivio di riferimento {fit['archive_bytes']:,} byte. Costo {v['bits_per_parameter']:.6f} bit/parametro.",
           f"Fattori FP16 {fit['factor_bytes']:,} byte in {fit['projections']} proiezioni. Scelte {fit['chosen']}. Ripieghi numerici {fit['fallbacks']}.",
           'Archivio nuovo verificato con SHA-256.' if fit['materialized'] else
           'Fattori applicati in memoria. La dimensione indicata è quella di una sostituzione a parità di layout. Nessun nuovo archivio completo.',
           '', '| Pannello | Variante | PPL | Δ % su BF16 [IC] | Δ % su A [IC] |',
           '|---|---|---:|---:|---:|']
    def fmt(x):return f"{x['estimate']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}]"
    for panel,entries in result['comparison'].items():
        for name,row in entries.items():
            lines.append(f"| {panel} | {name} | {row['ppl']:.6f} | {fmt(row['delta_pct'])} | {fmt(row['vs_A_pct'])} |")
    lines+=['','## Tempi e controlli','']
    if result['paired']:
        t=result['paired']
        lines+=[f"V70 {t['tokens_s']['v6']['median']:.4f} token/s, D {t['tokens_s']['D']['median']:.4f} token/s. Rapporto V70/D {fmt(t['ratio_ci'])}.",
                f"{t['pairs']} coppie, {t['rejected_trials']} misurazioni escluse. Prefissi da {t['prompt_source']}. La sigla v6 nel CSV delle coppie indica V70."]
    else:lines+=['Nessuna misura appaiata valida contro D.']
    for stage,error in result['issues'].items():
        lines += [f"- {stage} · {error}"]
    lines+=['',f"Thread {settings['threads']}, CPU {settings['cpus']}.",
            '', '| Processo | Secondi | Picco RSS KiB | Max Δ logit | Max Δ KV |',
            '|---|---:|---:|---:|---:|']
    for name,r in result['stages'].items():
        e=r.get('check',{}).get('errors',{})
        lines.append(f"| {name} | {r['seconds_process']:.2f} | {r['rss_kib']} | {e.get('logits','—')} | {e.get('kv','—')} |")
    lines+=['','Le fasi riprese riportano il tempo del processo completato, senza sommare tentativi interrotti.',
            'La PPL usa prefill denso, il decode usa kernel fused. Il tempo al primo token è diagnostico.',
            '', '## Confronto con il rapporto locale','']
    if not result['prior_checks']:lines+=['Rapporto assente o senza righe riconosciute. Riferimenti ricalcolati sullo stesso input.']
    for k,c in result['prior_checks'].items():lines.append(f"- {k} · {c}")
    atomic(run/'REPORT.md',lambda f:f.write(('\n'.join(lines)+'\n').encode()))

def perform(run,size,files,panels,metadata,settings,expected,fixture=False):
    run.mkdir(parents=True,exist_ok=True)
    hashes=fingerprints(files)
    settings={**settings,'A_sha256':hashes[files['A']]['sha256']}
    manifest=dict(size=size,fixture=fixture,files=files,inputs=hashes,panels=metadata,settings=settings,
                  code=code(),python=platform.python_version(),numpy=np.__version__,machine=platform.machine(),
                  compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0])
    path=run/'manifest.json'
    if path.exists() and record(path)!=manifest:
        raise ValueError('Manifest diverso. Scegliere una nuova cartella con --out.')
    if not path.exists():
        if any(run.iterdir()):raise ValueError(f'Cartella non vuota senza manifest {run}')
        save(path,manifest)
    npfile(run/'panels.npz',**panels)
    stages={}
    stages['fit']=execute(run,'fit',settings)
    names=['BF','A','V70']
    issues={}
    for name in names:
        stages[name]=execute(run,name,settings)
    if 'D' in files:
        try:
            stages['D']=execute(run,'D',settings)
            names.append('D')
        except (subprocess.CalledProcessError,ValueError,OSError) as exc:
            traceback.print_exc()
            issues['D']=str(exc)
    else:
        issues['D']='Archivio D assente'
    comparison=compare(run,names,panels)
    checks=verify_prior(expected,comparison,stages,files)
    paired=None
    if 'D' in stages and settings['pairs']:
        try:
            paired=execute(run,'timing',settings)
            stages['timing']=paired
        except (subprocess.CalledProcessError,ValueError,OSError) as exc:
            traceback.print_exc()
            issues['timing']=str(exc)
    params=MODELS[size].bf16_bytes//2 if not fixture else 1
    decision=verdict(size,params,stages['fit'],comparison,paired,checks,fixture)
    result=dict(size=size,settings=settings,comparison=comparison,prior_checks=checks,
                paired=paired,stages=stages,verdict=decision,issues=issues)
    save(run/'summary.json',result)
    report(run,result)
    print('FINISH',run,decision,flush=True)
    return result

def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,help='directory containing src, models and private')
    p.add_argument('--sizes',nargs='+',choices=[7,32,72],type=int,default=[7,32,72])
    p.add_argument('--method',choices=['svd','ridge','select'],default='svd')
    p.add_argument('--out',type=Path)
    p.add_argument('--inputs',type=Path,help='JSON by size with absolute BF/A/D/panels paths')
    p.add_argument('--preflight',action='store_true')
    p.add_argument('--require-confirmation',action='store_true',
                   help='require both frozen quality panels and D for the large models')
    p.add_argument('--threads',type=int,default=64)
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--chunk',type=int,default=512)
    p.add_argument('--pairs',type=int,default=8)
    p.add_argument('--steps',type=int,default=24)
    p.add_argument('--archive',choices=['auto','always','overlay'],default='auto')
    opts=p.parse_args()
    if min(opts.threads,opts.batch,opts.chunk,opts.steps)<1 or opts.steps>1000 or (opts.pairs not in (0,) and opts.pairs<4):
        p.error('dimensioni non valide, usare 0 o almeno 4 coppie')
    if not __debug__:raise RuntimeError('No python -O')
    root=opts.root.resolve(strict=True)
    if not root.is_dir() or root==Path('/'):p.error('indicare la cartella della campagna')
    out=(opts.out or root/'private'/'origami-v70'/opts.method).resolve()
    if out==root or out in root.parents:p.error('output non valido')
    if out.exists() and any(out.iterdir()) and not (out/'.fair7-output').is_file():p.error('output occupato')
    out.mkdir(parents=True,exist_ok=True)
    (out/'.fair7-output').touch()
    lock=(out/'.lock').open('a')
    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    files=inventory(root,out)
    custom=record(opts.inputs) if opts.inputs else {}
    expected=prior(root)
    cpus=physical(opts.threads)
    settings=dict(cpus=cpus,threads=len(cpus),batch=opts.batch,chunk=opts.chunk,pairs=opts.pairs,
                  steps=opts.steps,method=opts.method)
    plan={};jobs={};failed=False
    available=shutil.disk_usage(out).free
    for size in dict.fromkeys(opts.sizes):
        try:
            spec=custom.get(str(size),{})
            paths=discover(files,size,spec)
            if not paths:
                if size==7 and (32 in opts.sizes or 72 in opts.sizes):
                    plan[size]=dict(status='SKIPPED_7B_NOT_FOUND');continue
                raise ValueError(f'{size}B non trovato')
            arrays,meta=resolve_ids(files,paths,size,spec)
            if opts.require_confirmation and size!=7:
                missing=sorted({'history','confirmation'}-arrays.keys())
                if 'D' not in paths:missing.append('D')
                if missing:raise ValueError(f'Input mancanti {missing}. Usare --inputs con gli input congelati.')
            dest=out/str(size)
            archive=dest/'V70.oq6'
            needed=Path(paths['A']).stat().st_size
            materialize=opts.archive=='always' or (opts.archive=='auto' and available>=needed+(1<<30))
            if opts.archive=='auto' and (dest/'manifest.json').exists():
                materialize=record(dest/'manifest.json')['settings']['materialize']
            required=0 if archive.exists() or not materialize else needed
            if available<required+(512<<20):raise OSError('spazio insufficiente, provare --archive overlay e --out nuovo')
            available-=required+(256<<20)
            cfg=dict(settings,materialize=materialize)
            plan[size]=dict(status='READY',files=paths,panels=meta,materialize=materialize,
                            output=str(dest),additional_archive_bytes=required)
            jobs[size]=(dest,size,paths,arrays,meta,cfg,expected.get(str(size),{}))
        except Exception as exc:
            plan[size]=dict(status='BLOCKED',reason=str(exc))
            failed=True
            traceback.print_exc()
    save(out/'preflight.json',dict(plan=plan,settings=settings))
    print(json.dumps(plan,indent=2),flush=True)
    if not jobs:return 2
    if opts.preflight:return 2 if failed else 0
    for size,args in jobs.items():
        try:
            plan[size]['status']='RUNNING'
            save(out/'status.json',plan)
            result=perform(*args)
            plan[size]['status']='COMPLETE'
            plan[size]['verdict']=result['verdict']
            if (result['issues'] or 'confirmation' not in args[3] and size!=7
                    or result['verdict']['decision']=='REFERENCE_MISMATCH'):
                plan[size]['issues']=result['issues']
                plan[size]['coverage']='PARTIAL'
                failed=True
        except Exception as exc:
            traceback.print_exc()
            plan[size].update(status='BLOCKED',reason=str(exc))
            failed=True
        save(out/'status.json',plan)
    return 2 if failed else 0

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='_stage':child(Path(sys.argv[2]),sys.argv[3])
    else:sys.exit(cli())
