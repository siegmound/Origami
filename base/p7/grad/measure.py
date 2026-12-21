"""Attivazioni e sensibilità sul modello Origami v5 D realmente decodificato."""
from pathlib import Path
import os,sys,time,json
start=time.perf_counter()
HERE=Path(__file__).resolve().parent
V5=Path(os.environ.get("V5_ROOT", HERE.parents[1]/"v5")).resolve()
sys.path[:0]=[str(V5/'src'),str(V5/'deps')]
sys.dont_write_bytecode=True
os.environ.update(OQ_ARCHIVE_ONLY='1',SIZE='xl',OQ_RESULTS=str(HERE/'local'))
for k,val in {'OPENBLAS_NUM_THREADS':7,'OMP_NUM_THREADS':6,'QTHREADS':6,'TOKENIZERS_PARALLELISM':'false','OMP_WAIT_POLICY':'PASSIVE'}.items():os.environ.setdefault(k,str(val))
import numpy as np
from qwen import Net,TOKEN,NL,VOC,D,NAMES,norm
def log(*args):
    print(round(time.perf_counter()-start,2),*args,flush=True)
def get_ids(split):
    def texts(tag):
        return json.loads((V5/'data'/(tag+'.json')).read_text(encoding='utf-8'))
    if split=='cal':
        seq=texts('calibration')[2:];t=128
    else:
        seq=texts('test')+texts('holdout');t=64
    ids=np.asarray([TOKEN.encode(x,add_special_tokens=False).ids[:t+1] for x in seq],dtype=np.int32)
    assert ids.shape==((6,129) if split=='cal' else (32,65))
    return ids

def run(net,ids):
    n,t=ids.shape[0],ids.shape[1]-1
    x=net.embed.dense(ids[:,:-1].ravel())
    parts=[]
    temp=Net.__new__(Net)
    temp.cs=net.cs
    for i,layer in enumerate(net.layers):
        parts.append(x.copy())
        temp.layers=[layer]
        x=temp.body(x,n,t)
        if i%4==3:log('forward',i+1)
    from reverse import head,backward
    stats={}
    dx,nll,top=head(net,x,ids[:,1:].ravel(),stats)
    log('head',float(nll.mean()),float(np.exp(nll.mean())))
    if t==64:
        # Piccola copia di lavoro locale per il controllo alle differenze finite.
        np.savez(HERE/'local'/'head_check.npz',x=x[:4],dx=dx[:4],y=ids[0,1:5])
    for i in reversed(range(NL)):
        dx=backward(parts.pop(),dx,net.layers[i],net.cs,i,n,t,stats)
        if i%3==0:log('backward',i)
    stats['model.embed_tokens.weight/g']=np.einsum('ij,ij->j',dx,dx,dtype='d')
    stats['model.embed_tokens.weight/x']=np.bincount(ids[:,:-1].ravel(),minlength=VOC).astype('d')
    assert len(stats)==396
    return stats,nll.reshape(n,t),top.reshape(n,t)

def main(split):
    assert split == 'cal'
    ids=get_ids(split)
    net=Net('D')
    log('init',split,ids.shape)
    total={};values=[];predictions=[]
    for batch in np.array_split(ids,1 if split=='cal' else 2):
        stats,nll,top=run(net,batch)
        for k,v in stats.items():
            if k not in total:total[k]=v
            else:total[k]+=v
        values.append(nll);predictions.append(top)
    nll,top=np.concatenate(values),np.concatenate(predictions)
    metrics={'split':split,'n':int(nll.size),'ppl':float(np.exp(nll.mean())),'correct':int((top==ids[:,1:]).sum())}
    out={k:(v/nll.size).astype(np.float32) for k,v in total.items()}
    for k,v in out.items():assert v.ndim==1 and np.isfinite(v).all() and (v>=0).all() and v.max()>0,k
    p=HERE/(split+'.npz')
    np.savez(p.with_suffix('.next.npz'),**out)
    p.with_suffix('.next.npz').replace(p)
    metrics['seconds']=time.perf_counter()-start
    (HERE/(split+'.json')).write_text(json.dumps(metrics,indent=2))
    log('complete',metrics)
if __name__=='__main__':main(sys.argv[1])
