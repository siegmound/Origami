"""Read-only input discovery, reproducible checkpoints and exact-size OQ6 export."""
from pathlib import Path
import hashlib, json, os, re, struct, tempfile
import numpy as np
from runtime6 import read_index
from scale_plan import MODELS, check_metadata

def sha(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def atomic(path, fn):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        temp=Path(f.name)
        try:
            fn(f)
            f.flush()
            os.fsync(f.fileno())
            os.replace(temp,path)
        finally:
            temp.unlink(missing_ok=True)

def save(path,data):
    atomic(path,lambda f:f.write((json.dumps(data,indent=2,allow_nan=False,sort_keys=True)+'\n').encode()))

def record(path):
    return json.loads(path.read_text())

def npfile(path,**values):
    atomic(path,lambda f:np.savez(f,**values))

def inventory(root,extra=None):
    skip={'.git','.venv','venv','__pycache__','node_modules','.cache','origami-v70'}
    files=[]
    for base,dirs,names in os.walk(root):
        dirs[:]=sorted(d for d in dirs if d not in skip and
                       not (Path(base)/d/'.fair7-output').exists() and
                       (extra is None or (Path(base)/d).resolve()!=extra))
        for name in sorted(names):
            p=Path(base)/name
            if p.is_file():files.append(p)
    return files

def signature(path):
    if path.stat().st_size<16:return b''
    with path.open('rb') as f:
        f.seek(-8,2)
        return f.read(8)

def dconfig(path):
    with path.open('rb') as f:
        f.seek(-16,2)
        n,sig=struct.unpack('<Q8s',f.read(16))
        if sig!=b'ORIGAMI5' or n>16*1024**2:raise ValueError('bad OQ5')
        f.seek(-16-n,2)
        data=json.loads(f.read(n))
        if data.get('variant')!='D':raise ValueError('not D')
        return data['config']

def match(c,size):
    m=MODELS[size]
    return (c.get('hidden_size'),c.get('num_hidden_layers'),c.get('intermediate_size'),
            c.get('num_key_value_heads'),c.get('vocab_size'))==(m.hidden,m.layers,m.intermediate,m.kv_heads,152064)

def one(paths,label,required=True):
    paths=sorted({p.resolve() for p in paths})
    if not paths and not required:return None
    if len(paths)!=1:raise ValueError(f'{label}: atteso un solo candidato, trovati {len(paths)}. Usare --inputs. {paths[:6]}')
    return paths[0]

def discover(files,size,spec):
    found={'BF':[],'A':[],'D':[]}
    for path in files:
        try:
            if path.name=='config.json' and (path.parent/'model.safetensors.index.json').is_file():
                if match(record(path),size):found['BF'].append(path.parent)
            elif (path.suffix.lower() in ('.oq5','.oq6','.origami','.bin','.oq') or
                  (path.stat().st_size>1_000_000_000 and path.suffix not in ('.safetensors','.npy','.npz','.parquet'))):
                sig=signature(path)
                if sig==b'ORIGAMI5' and match(dconfig(path),size):
                    found['D'].append(path)
                if sig==b'ORIGAMI6':
                    index=read_index(path)
                    if not match(index['config'],size):continue
                    r=index.get('recipe',{})
                    policy=str(r.get('policy','')).lower()
                    if (policy in ('b','marginal') or r.get('vocabulary_bits')==4
                            or 'marginal' in path.name.lower() or path.parent.name.upper()=='B'
                            or re.search(r'(^|[-_.])b($|[-_.])',path.name.lower())):continue
                    if r.get('percentages')==[50,30,15,5] or policy in ('a','fixed','primary','quota') or (
                       re.search(r'(^|[-_.])a($|[-_.])',path.name.lower()) or path.parent.name.upper()=='A'):
                        found['A'].append(path)
        except (ValueError,TypeError,KeyError,UnicodeError,struct.error):
            continue
    for k in found:
        if k in spec:found[k]=[Path(spec[k])] if spec[k] else []
    if not any(found.values()) and not spec:return None
    selected={k:one(v,k,k!='D') for k,v in found.items()}
    bf=selected['BF']
    cfg=record(bf/'config.json')
    index=record(bf/'model.safetensors.index.json')
    check_metadata(size,cfg,index)
    a=read_index(selected['A'])
    if not match(a['config'],size):raise ValueError('A: taglia errata')
    recipe=a.get('recipe',{})
    if str(recipe.get('policy','')).lower() in ('b','marginal') or recipe.get('vocabulary_bits')==4:
        raise ValueError('A: politica B')
    configs={'A':a['config']}
    if selected['D']:configs['D']=dconfig(selected['D'])
    for label,config in configs.items():
        if not match(config,size):raise ValueError(f'{label}: taglia errata')
        for key in ('rms_norm_eps','num_attention_heads','rope_theta','tie_word_embeddings'):
            if config.get(key)!=cfg[key]:raise ValueError(f'{label}/config: {key}')
    shards=[bf/s for s in sorted(set(index['weight_map'].values()))]
    if sum(p.stat().st_size for p in shards)<MODELS[size].bf16_bytes:raise ValueError('shard incompleti')
    return {k:str(p) for k,p in selected.items() if p}

def fingerprints(sources):
    bf=Path(sources['BF'])
    index=bf/'model.safetensors.index.json'
    parts=[bf/k for k in sorted(set(record(index)['weight_map'].values()))]
    paths=[bf/'config.json',index]+parts+[Path(sources[k]) for k in ['A','D'] if k in sources]
    expected={}
    if (bf/'sha256.json').is_file():
        def walk(v):
            if isinstance(v,dict):
                for k,d in v.items():
                    if isinstance(d,str) and re.fullmatch('[a-fA-F0-9]{64}',d):
                        expected[Path(k).name]=d.lower()
                    elif isinstance(d,dict) and 'sha256' in d:expected[Path(k).name]=d['sha256']
                    walk(d)
            elif isinstance(v,list):
                for item in v:walk(item)
        walk(record(bf/'sha256.json'))
    result={}
    for path in paths:
        print('SHA256',path.name,flush=True)
        s=sha(path)
        if path.name in expected and expected[path.name]!=s:raise ValueError(f'Digest BF16 diverso per {path}')
        result[str(path)]=dict(bytes=path.stat().st_size,sha256=s,matched_local_manifest=path.name in expected)
    return result

def panel_files(files,bf,size,subdir=None):
    # Allow shared corpus and size-specific panels, excluding other model runs.
    if subdir:return inventory(Path(subdir))
    other={str(i) for i in [7,14,32,72] if i!=size}
    other|={s+'b' for s in other}
    return [p for p in files if not other.intersection(x.lower() for x in p.parts)
            and p.suffix.lower() in ('.npy','.npz','.json','.parquet')]

def segments(a,updates):
    rows=read_index(a)['arrays']
    targets={k for k in rows if k.endswith(('/left','/right'))}
    if not targets or set(updates)!=targets:raise ValueError('Insieme incompleto dei fattori')
    spans=[]
    for key in targets:
        offset,dtype,shape=rows[key]
        data=updates[key]
        if (dtype!='<f2' or data.dtype.str!=dtype or list(data.shape)!=shape or
            not np.isfinite(data).all()):raise ValueError(f'Fattore non valido {key}')
        spans.append((offset,key,np.ascontiguousarray(data)))
    return sorted(spans)

def export(a,updates,dest,source_sha):
    """Stream A into a new file, substituting only the two factor spans per projection."""
    ranges=segments(a,updates)
    if dest.exists():raise FileExistsError(dest)
    original=hashlib.sha256()
    projected=hashlib.sha256()
    def write(out):
        with a.open('rb') as f:
            def through(end):
                while f.tell()<end:
                    b=f.read(min(8<<20,end-f.tell()))
                    if not b:raise ValueError('lettura incompleta')
                    original.update(b);projected.update(b);out.write(b)
            for offset,key,data in ranges:
                through(offset)
                if f.tell()!=offset:raise ValueError('offset sovrapposti')
                old=f.read(data.nbytes)
                if len(old)!=data.nbytes:raise ValueError(key)
                original.update(old)
                view=memoryview(data).cast('B')
                projected.update(view);out.write(view)
            through(a.stat().st_size)
            if original.hexdigest()!=source_sha or out.tell()!=a.stat().st_size:
                raise ValueError('A modificato o lunghezza incoerente')
    atomic(dest,write)
    if sha(dest)!=projected.hexdigest() or read_index(dest)!=read_index(a):
        raise ValueError('verifica esportazione fallita')
    return projected.hexdigest()
