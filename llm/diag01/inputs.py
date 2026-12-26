"""Only read existing local fixtures, never select articles from the reserve."""
from pathlib import Path
import hashlib
import os
import numpy as np
from storage7 import record, sha, read_index
from panels7 import _articles, _select, PARQUET, HISTORY_SHA, RESERVE, SHAPES
from scale_plan import MODELS


def digest(a):
    return hashlib.sha256(a.tobytes(order='C')).hexdigest()


def validate(ids, others, vocab, width=65):
    a = np.asarray(ids)
    if (a.ndim!=2 or len(a)<2 or a.shape[1]!=width or a.dtype.kind not in 'ui'
            or a.min()<0 or a.max()>=vocab):
        raise ValueError(f'Bad diagnostic IDs {a.shape}')
    a = np.ascontiguousarray(a,dtype='<i4')
    seen = {np.asarray(row[:24],dtype='<i4').tobytes() for x in others for row in x}
    for row in a:
        prefix = row[:24].tobytes()
        if prefix in seen:
            raise ValueError('Overlapping 24-token prefix')
        seen.add(prefix)
    return a


def find_validation(root):
    for base,dirs,files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in
                         ('.git','.venv','origami-diag01','__pycache__') and not RESERVE.search(d))
        for name in sorted(files):
            if name.lower().endswith('.parquet') and not RESERVE.search(name):
                p = (Path(base)/name).resolve()
                if (not RESERVE.search(str(p)) and p.is_file() and p.stat().st_size<=16<<20
                        and sha(p)==PARQUET['validation']):
                    return p
    return None


def fresh(path, tokenizer, panels, count=16):
    docs = _articles(path)
    excluded = set(dict(_select(docs,8)))
    used = {tuple(map(int,row[:24])) for a in panels.values() for row in a}
    rows = []
    for title,text in docs:
        if title in excluded:
            continue
        row = tokenizer.encode(text, add_special_tokens=False).ids[:65]
        key = tuple(row[:24])
        if len(row)==65 and key not in used:
            used.add(key)
            rows.append(row)
    if len(rows)<count:
        raise ValueError('Too few eligible validation texts')
    return np.array([rows[(2*i+1)*len(rows)//(2*count)] for i in range(count)],dtype='<i4')


def diagnostic(root, paths, panels, vocab, explicit=None):
    if explicit:
        p = Path(explicit).resolve()
        if RESERVE.search(str(explicit)) or RESERVE.search(str(p)) or p.suffix!='.npy':
            raise ValueError('Use only non-reserve diagnostic .npy files')
        a = validate(np.load(p,allow_pickle=False),panels.values(),vocab)
        return a,dict(source=str(p),mode='operator_holdout',sha256=digest(a))
    reason = 'validation parquet not found'
    p = find_validation(root)
    if p:
        try:
            from tokenizers import Tokenizer
            off,dt,shape = read_index(paths['A'])['arrays']['_tokenizer']
            if dt!='|u1' or len(shape)!=1 or not 1<=shape[0]<=64<<20:
                raise ValueError('tokenizer')
            with open(paths['A'],'rb') as f:
                f.seek(off)
                tok = Tokenizer.from_str(f.read(shape[0]).decode())
            a = validate(fresh(p,tok,panels),panels.values(),vocab)
            return a,dict(source=str(p),mode='validation',sha256=digest(a),
                          parquet_sha256=PARQUET['validation'])
        except Exception as e:
            reason = repr(e)
    # A timing prefix is outside the fit, but does not constitute a fresh corpus.
    if 'speed' in panels:
        a = validate(panels['speed'],[v for k,v in panels.items() if k!='speed'],vocab,24)
        return a,dict(source='v70/speed',mode='pilot_only',reason=reason,sha256=digest(a))
    return None,dict(source=None,mode='unavailable',reason=reason)


def read_old(folder, size, fixture=False, hash_inputs=True):
    m = record(folder/'manifest.json')
    fit = record(folder/'fit.json')
    summary = record(folder/'summary.json')
    if (m['size']!=size or bool(m['fixture'])!=fixture or m['settings']['method']!='svd'
            or not fit['materialized'] or summary['stages']['fit']!=fit
            or summary['verdict']['decision']=='REFERENCE_MISMATCH'):
        raise ValueError('Need matching completed v7 SVD with a materialized V70')
    paths = {k:m['files'][k] for k in ('BF','D','A')}
    paths['V70'] = str(folder/'V70.oq6')
    if any(RESERVE.search(p) for p in paths.values()):
        raise ValueError('reserve not allowed')
    cfg = read_index(paths['A'])['config']
    depth,vocab = cfg['num_hidden_layers'],cfg['vocab_size']
    if (not fixture and (depth!=MODELS[size].layers or vocab!=152064)) or fit['projections']!=7*depth:
        raise ValueError('layer count')
    if read_index(paths['A'])!=read_index(paths['V70']):
        raise ValueError('different OQ6 metadata')
    if fit['source_sha256']!=m['inputs'][paths['A']]['sha256']:
        raise ValueError('A source mismatch')
    needed = {paths['D'],paths['A']}
    bf = Path(paths['BF'])
    idx = bf/'model.safetensors.index.json'
    needed.update([str(idx),str(bf/'config.json')])
    needed.update(str(bf/name) for name in record(idx)['weight_map'].values())
    if needed!=set(m['inputs']):
        raise ValueError('incomplete input manifest')
    checks = {k:(v['sha256'],v['bytes']) for k,v in m['inputs'].items()}
    checks[paths['V70']] = fit['sha256'],fit['archive_bytes']
    for name,(expected,length) in checks.items():
        p = Path(name)
        if RESERVE.search(str(p)) or p.stat().st_size!=length:
            raise ValueError(f'Invalid input {p}')
        if not hash_inputs: continue
        print('SHA256',size,p.name,flush=True)
        if sha(p)!=expected:
            raise ValueError(f'Changed archive or BF shard {p}')
    with np.load(folder/'panels.npz',allow_pickle=False) as data:
        panels = {k:data[k] for k in SHAPES if k in data.files}
    if not {'calibration','history','confirmation'}<=panels.keys():
        raise ValueError('incomplete panels')
    for k,x in panels.items():
        if (not fixture and (x.shape!=SHAPES[k] or (k=='history' and digest(x)!=HISTORY_SHA))
                or digest(x)!=m['panels'][k]['sha256'] or x.dtype.kind not in 'ui'
                or x.min()<0 or x.max()>=vocab):
            raise ValueError(f'Bad panel {k}')
    old = {}
    files = ['manifest.json','fit.json','summary.json','panels.npz']
    if (folder/'projections.csv').is_file():
        files.append('projections.csv')
    for panel in ('history','confirmation'):
        old[panel] = {}
        for label in ('BF','D','A','V70'):
            filename = f'{label}-{panel}.npz'
            files.append(filename)
            with np.load(folder/filename,allow_pickle=False) as data:
                nll,top = data['nll'],data['top']
                if (not np.array_equal(data['ids'],panels[panel]) or nll.shape!=panels[panel][:,1:].shape
                        or top.shape!=nll.shape or not np.isfinite(nll).all()
                        or abs(np.exp(nll.mean())-summary['comparison'][panel][label]['ppl'])>1e-6):
                    raise ValueError(f'Old score mismatch {filename}')
                old[panel][label] = dict(nll=nll,top=top)
    return paths,panels,old,{f:sha(folder/f) for f in files},vocab
