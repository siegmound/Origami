"""One fixed-rank ablation. Reuse OQ6 kernels and the original scoring/ABBA protocol."""
import csv
import hashlib
import io
import json
from pathlib import Path
import resource
import time
import numpy as np
from engine7 import NAMES, open_net
from refit7 import fit_projection
from storage7 import atomic, export, npfile, read_index, record, save, segments, sha
from evaluate import score_head

def write_rows(path,rows):
    s=io.StringIO()
    writer=csv.DictWriter(s,fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    atomic(path,lambda f:f.write(s.getvalue().encode()))

def key(layer,j):
    return f'model.layers.{layer}.{NAMES[j]}.weight'

def fit(a,bf,cal,run,method,chunk):
    """One BF teacher pass. Save validated pairs independently to permit restarts."""
    names={'qkv':(0,1,2),'o':(3,),'mlp':(4,5),'down':(6,)}
    if len(a.layers)!=len(bf.layers):raise ValueError('incompatible depth')
    rows=[]
    def hook(i,name,x):
        # Match the BF16 activation capture of v6/baseline.py.
        bits=np.ascontiguousarray(x,dtype='f').view('<u4')
        x=((bits+0x7fff+((bits>>16)&1)) & 0xffff0000).view('<f4')
        for j in names[name]:
            layer=key(i,j)
            target=run/'factors'/f'{i:03d}-{j}.npz'
            if not target.is_file():
                start=time.monotonic()
                left,right,s=fit_projection(a.layers[i][j],bf.layers[i][j],x,method,chunk)
                s.update(name=layer,seconds=time.monotonic()-start)
                npfile(target,left=left,right=right,info=json.dumps(s,allow_nan=False))
            with np.load(target,allow_pickle=False) as data:
                row=json.loads(str(data['info']))
                if row['name']!=layer or row['method']!=method:raise ValueError('checkpoint incoerente')
                rows.append(row)
        if name=='down':
            print('R4',i+1,'/',len(a.layers),'proiezioni',len(rows),flush=True)
    bf.hidden(cal,hook=hook)
    if len(rows)!=7*len(a.layers):raise ValueError('missing rows')
    write_rows(run/'projections.csv',rows)
    return rows

def updates(run,depth):
    data={}
    for i in range(depth):
        for j in range(7):
            with np.load(run/'factors'/f'{i:03d}-{j}.npz',allow_pickle=False) as f:
                for attr in ('left','right'):data[key(i,j)+'/'+attr]=f[attr]
    return data

def fit_stage(files,panels,run,cfg):
    source=Path(files['A'])
    a=open_net(source,'A',cfg['threads'])
    bf=open_net(files['BF'],'BF',cfg['threads'])
    rows=fit(a,bf,panels['calibration'],run,cfg['method'],cfg['chunk'])
    data=updates(run,len(a.layers))
    ranges=segments(source,data)
    result=dict(projections=len(rows),fallbacks=sum(bool(r['fallback']) for r in rows),
                chosen={n:sum(r['chosen']==n for r in rows) for n in ('svd','ridge','old')},
                factor_bytes=sum(t.nbytes for _,_,t in ranges),archive_bytes=source.stat().st_size,
                factors={p.name:sha(p) for p in sorted((run/'factors').glob('*.npz'))},
                source_sha256=cfg['A_sha256'],materialized=cfg['materialize'])
    if cfg['materialize']:
        target=run/'V70.oq6'
        if target.exists():
            # A crash between atomic archive export and receipt creation is recoverable.
            verify_export(source,target,ranges,cfg['A_sha256'])
            result['sha256']=sha(target)
        else:
            result['sha256']=export(source,data,target,cfg['A_sha256'])
    return result

def verify_export(source,target,ranges,source_sha):
    if sha(source)!=source_sha or target.stat().st_size!=source.stat().st_size:raise ValueError('source changed')
    with source.open('rb') as a,target.open('rb') as out:
        def through(stop):
            while a.tell()<stop:
                block=a.read(min(8<<20,stop-a.tell()))
                if not block or out.read(len(block))!=block:raise ValueError('export mismatch')
        for off,_,data in ranges:
            through(off)
            if out.read(data.nbytes)!=data.tobytes():raise ValueError('factor mismatch')
            a.seek(data.nbytes,1)
        through(source.stat().st_size)

def load_variant(name,files,run,cfg):
    if name!='V70':return open_net(files[name],name,cfg['threads'])
    receipt=record(run/'fit.json')
    if receipt['materialized']:return open_net(run/'V70.oq6','A',cfg['threads'])
    net=open_net(files['A'],'A',cfg['threads'])
    values=updates(run,len(net.layers))
    segments(Path(files['A']),values)
    for i,layer in enumerate(net.layers):
        for j,w in enumerate(layer[:7]):
            w.left=values[key(i,j)+'/left'].astype('f')
            w.right=values[key(i,j)+'/right'].astype('f')
    return net

def logits(net,h):
    return np.concatenate([h@net.head.dense(slice(i,min(i+4096,net.vocab))).T
                           for i in range(0,net.vocab,4096)],axis=1)

def check(net,ids):
    ids=ids[:8]
    if len(ids)!=8:raise ValueError('require eight tokens')
    start=time.monotonic()
    kv=net.new_kv(8)
    whole=net.prefill(ids,kv)
    first=logits(net,whole[-1:])
    ttft=time.monotonic()-start
    reference=logits(net,whole)
    other=net.new_kv(8)
    parts=np.vstack([net.prefill(ids[:3],other),net.prefill(ids[3:],other,3)])
    seg=logits(net,parts)
    third=net.new_kv(8)
    step=np.stack([net.step(int(t),i,third) for i,t in enumerate(ids)])
    def delta(a,b):
        err=float(np.abs(a-b).max())
        if not np.isfinite(err):raise ValueError('non-finite check')
        return err
    errors=dict(logits=delta(reference,step),segmented=delta(reference,seg),
                kv=delta(kv,third),kv_segmented=delta(kv,other),last=delta(reference[-1],first[0]))
    top=reference.argmax(1)
    matches=int(np.sum((top==seg.argmax(1))&(top==step.argmax(1))))
    # Identical prefix, then three greedy steps on each cache.
    generated=[]
    prefixes=[]
    for state,initial in [(kv,reference),(other,seg),(third,step)]:
        k=net.new_kv(11)
        k[:,:,:,:8,:]=state
        t=int(initial[-1].argmax())
        seq=[t]
        for j in range(3):
            t=int(net.step(t,8+j,k).argmax());seq.append(t)
        generated.append(seq)
    if max(errors.values())>=.05 or matches!=8 or generated[1:]!=generated[:1]*2:
        raise ValueError(f'KV/logit/greedy mismatch {errors} top1={matches} generation={generated}')
    return dict(passed=True,errors=errors,top1_matches=matches,vocab=net.vocab,
                positions=8,generated=generated[0],kv_bytes_8=kv.nbytes,first_token_8_s=ttft)

def quality(net,ids,run,label,batch):
    records=[]
    for j in range(0,len(ids),batch):
        part=ids[j:j+batch]
        out=run/'batches'/f'{label}-{j:04d}.npz'
        if not out.exists():
            begin=time.monotonic()
            h=net.hidden(part[:,:-1],log=True)
            nll,top=score_head(h,net.head,part[:,1:],net.vocab)
            if not np.isfinite(nll).all() or nll.min() < -1e-5:raise ValueError('bad NLL')
            npfile(out,nll=nll,top=top,ids=part,seconds=time.monotonic()-begin)
        with np.load(out,allow_pickle=False) as f:
            if not np.array_equal(f['ids'],part):raise ValueError('stale panel checkpoint')
            l,t=f['nll'],f['top']
            if t.shape!=part[:,1:].shape or t.shape!=l.shape or not np.isfinite(l).all():
                raise ValueError('invalid partial score')
            records.append((l,t,float(f['seconds'])))
        print(label,min(j+batch,len(ids)),'/',len(ids),flush=True)
    nll,top=[np.concatenate(z) for z in zip(*[r[:2] for r in records])]
    npfile(run/(label+'.npz'),nll=nll,top=top,ids=ids)
    return dict(nll=float(nll.mean()),ppl=float(np.exp(nll.mean())),tokens=nll.size,
                top1=float(np.mean(top==ids[:,1:])),seconds=sum(v[2] for v in records))

def quality_stage(name,files,panels,run,cfg):
    before=time.monotonic()
    net=load_variant(name,files,run,cfg)
    result=dict(load_s=time.monotonic()-before,panels={})
    prompt=panels.get('speed',panels['calibration'])[0]
    result['check']=check(net,prompt)
    for panel in ('history','confirmation'):
        if panel in panels:
            result['panels'][panel]=quality(net,panels[panel],run,f'{name}-{panel}',cfg['batch'])
    return result

def interval(values,ratio=False):
    a=np.asarray(values,dtype='d')
    if a.ndim!=1 or not len(a) or not np.isfinite(a).all():raise ValueError('invalid pairs')
    rng=np.random.default_rng(20261222)
    boots=[]
    for _ in range(50):
        sample=a[rng.integers(len(a),size=(1000,len(a)))]
        boots.append(np.median(sample,axis=1) if ratio else sample.mean(1))
    vals=[np.median(a) if ratio else a.mean(),*np.quantile(np.concatenate(boots),[.025,.975])]
    if not ratio:vals=100*np.expm1(vals)
    return dict(zip(('estimate','lo','hi'),map(float,vals)))

def compare(run,names,panels):
    results={}
    rows=[]
    for panel in ('history','confirmation'):
        if panel not in panels:continue
        means={}
        for name in names:
            with np.load(run/f'{name}-{panel}.npz',allow_pickle=False) as f:
                if not np.array_equal(f['ids'],panels[panel]):raise ValueError('unpaired panels')
                means[name]=f['nll'].mean(axis=1)
                hits=(f['top']==panels[panel][:,1:]).sum(axis=1)
                for i,x in enumerate(means[name]):
                    rows.append(dict(panel=panel,variant=name,article=i+1,nll=float(x),hits=int(hits[i])))
        results[panel]={name:dict(ppl=float(np.exp(v.mean())),delta_pct=interval(v-means['BF']),
                            vs_A_pct=interval(v-means['A'])) for name,v in means.items()}
        for name in names:
            if 'D' in means:results[panel][name]['vs_D_pct']=interval(means[name]-means['D'])
    write_rows(run/'articles.csv',rows)
    return results

def timing(files,panels,run,cfg):
    from speed import measure, summarize
    models={n:load_variant(k,files,run,cfg) for n,k in [('D','D'),('v6','V70')]}
    prompts=panels.get('speed',panels['calibration'][:2,:24]).tolist()
    with (run/'pairs.csv').open('w',newline='') as stream:
        samples=measure(models,prompts,cfg['steps'],cfg['pairs'],3,cfg['threads'],stream)
    result=summarize(samples)
    result['candidate']='V70'
    result['ratio_ci']=interval(result['v6_over_D_by_pair'],ratio=True)
    result['prompt_source']='speed' if 'speed' in panels else 'calibration'
    return result
