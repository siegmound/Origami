"""Resolve local WikiText-2 token IDs. Never fetch data or open a reserve panel."""
import hashlib
import json
from pathlib import Path
import re
import zipfile

import numpy as np


# Frozen in v6/evaluate.py and base/v5/data/prepara.py at da64571.
HISTORY_SHA = '54b5dfffc92e6a4eb5a2c874fa6fff753a12963077ee9d817eb99e4e08f593ac'
PARQUET = {
    'test': '5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91',
    'validation': '204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c',
}
SHAPES = {'calibration': (6, 128), 'speed': (2, 24), 'history': (58, 65),
          'confirmation': (128, 65)}
ALIASES = dict(cal='calibration', calib='calibration', calibration='calibration',
               hist='history', history='history', historical='history',
               confirm='confirmation', confirmation='confirmation', conf='confirmation',
               speed='speed', prompts='speed', prompt='speed', timing='speed')
GROUPS = {'panel', 'panels', 'ids', 'tokens', 'token_ids', 'benchmark', 'eval',
          'evaluation', 'quality', 'frozen', 'inputs', 'samples', 'data', 'splits'}
IDS = {'ids', 'tokens', 'token_ids', 'input_ids', 'texts', 'arr_0'}
RESERVE = re.compile(r'(?:reserv|riserv)', re.I)
MAX_SMALL = 4 << 20


def _digest(a):
    return hashlib.sha256(a.tobytes(order='C')).hexdigest()


def _role(label):
    words = re.sub(r'[^a-z]+', '_', label.lower()).strip('_').split('_')
    roles = {ALIASES[w] for w in words if w in ALIASES}
    allowed = set(ALIASES) | GROUPS | {'input', 'token', 'panel', 'set', 'wt', 'wikitext'}
    return next(iter(roles)) if len(roles) == 1 and set(words) <= allowed else None


def _articles(path):
    # This function is called only on a byte-for-byte verified local parquet.
    import duckdb
    with duckdb.connect() as db:
        rows = [r[0] for r in db.execute(
            'SELECT text FROM read_parquet(?,file_row_number=true) ORDER BY file_row_number',
            [str(path)]).fetchall()]
    starts = [i for i, t in enumerate(rows) if re.fullmatch(r'\s*= [^=]+ =\s*', t)]
    articles = []
    for i, end in zip(starts, starts[1:] + [len(rows)]):
        text = ''.join(rows[i+1:end]).strip()
        if len(text) >= 2560:
            articles.append((rows[i].strip('= \n'), text[:2560]))
    return articles


def _select(articles, count, exclude=()):
    pool = [p for p in articles if p[0] not in exclude]
    if len(pool) < count:
        raise ValueError('Not enough eligible WikiText-2 articles')
    return [pool[(2*i+1)*len(pool)//(2*count)] for i in range(count)]


def _history(articles):
    first = dict(_select(articles, 16))
    second = dict(_select(articles, 16, first))
    return {**first, **second, **dict(_select(articles, 58))}


def load_panels(files, tokenizer, override=None):
    """Return ({role: int32 IDs}, {role: provenance}) from local campaign files.

    An explicit NPZ replaces discovery entirely. Named calibration IDs must be
    from validation. Prefer signed-off campaign inputs to hand-created arrays.
    A named confirmation is not an independent unseen test.
    """
    vocab = min(152064, tokenizer.get_vocab_size()) if hasattr(tokenizer, 'get_vocab_size') else 152064
    arrays, provenance, expected, parquet = {}, {}, {}, {}
    anonymous = []
    explicit = override is not None

    def add(role, value, source, verified=False):
        if isinstance(value, list) and value and isinstance(value[0], str):
            n = SHAPES[role][1]
            value = [tokenizer.encode(t, add_special_tokens=False).ids[:n] for t in value]
        a = np.asarray(value)
        if role == 'calibration' and a.shape == (8, 128):
            add('speed', a[:2], source, verified)
            a = a[2:]
        if role == 'speed' and a.ndim == 2 and a.shape[0] == 2:
            a = a[:, :24]
        if (a.shape != SHAPES[role] or a.dtype.kind not in 'ui' or
                a.min() < 0 or a.max() >= vocab):
            raise ValueError(f'Invalid {role} IDs {a.shape} {a.dtype} in {source}')
        a = np.ascontiguousarray(a, dtype='<i4')
        digest = _digest(a)
        if role == 'history' and digest != HISTORY_SHA:
            raise ValueError(f'History differs from v6/evaluate.py in {source}')
        if role in arrays and not np.array_equal(a, arrays[role]):
            raise ValueError(f'Conflicting {role} inputs {provenance[role]["source"]} and {source}. '
                             'Provide one complete panels NPZ explicitly.')
        if role not in arrays or verified:
            arrays[role] = a
            status = ('v6_history_sha256' if role == 'history' else 'wikitext_parquet_sha256'
                      if verified else 'explicit_ids' if explicit else 'named_local_input')
            provenance[role] = dict(source=str(source), sha256=digest, shape=list(a.shape),
                                    verification=status)

    def visit(data, role, source, depth=0):
        if depth > 5:
            return
        if isinstance(data, list):
            if role and data and isinstance(data[0], list):
                add(role, data, source)
            elif role and data and all(isinstance(s, str) for s in data):
                # Short strings here can be titles, file names or per-article digests.
                if role == 'calibration' or all(len(s) > 128 for s in data):
                    add(role, data, source)
            elif data and isinstance(data[0], dict):
                if role:
                    for field in ('ids', 'token_ids', 'input_ids', 'tokens'):
                        if all(isinstance(r, dict) and isinstance(r.get(field), list)
                               for r in data):
                            add(role, [r[field] for r in data], source)
                            return
                for record in data:
                    if isinstance(record, dict):
                        name = str(record.get('name', record.get('panel', '')))
                        if not RESERVE.search(name) and _role(name):
                            visit(record, _role(name), source, depth+1)
        elif isinstance(data, dict):
            for key, value in data.items():
                key = key.lower().replace('-', '_')
                if RESERVE.search(key):
                    continue
                tag = _role(key)
                if key in ('sha256','sha256_ids','sha256_tokens') and role and isinstance(value,str):
                    if re.fullmatch('[a-fA-F0-9]{64}', value):
                        expected.setdefault(role, set()).add(value.lower())
                elif key.endswith('_sha256'):
                    prefix = key[:-7]
                    target = (_role(prefix) or (role if prefix in IDS else None))
                    if target and isinstance(value, str) and re.fullmatch('[a-fA-F0-9]{64}', value):
                        expected.setdefault(target, set()).add(value.lower())
                elif tag or key in GROUPS or key in IDS:
                    visit(value, tag or role, source, depth+1)

    sources = [Path(override)] if explicit else sorted({Path(f) for f in files})
    if explicit and (sources[0].suffix.lower() != '.npz' or not sources[0].is_file()
                     or RESERVE.search(str(sources[0]))):
        raise ValueError('Explicit panels must be an existing non-reserve .npz')
    for p in sources:
        name, ext = p.stem.lower().replace('-', '_'), p.suffix.lower()
        if RESERVE.search(str(p)) or ext not in ('.npy', '.npz', '.json', '.parquet'):
            continue
        if ext == '.parquet':
            part = name.split('_')[0]
            if part in PARQUET and part not in parquet and p.stat().st_size <= 16 << 20:
                with p.open('rb') as f:
                    if hashlib.file_digest(f, 'sha256').hexdigest() == PARQUET[part]:
                        parquet[part] = p
            continue
        role = _role(name)
        if not role and name in IDS:
            role = _role(p.parent.name)
        if not (role or explicit or name in GROUPS or
                (ext in ('.npy','.npz') and set(name.split('_')) & {'panels','ids','history','confirmation'})):
            continue
        if p.stat().st_size > MAX_SMALL:
            continue
        if ext == '.json':
            if role or name in {'panels', 'panel', 'ids'}:
                visit(json.loads(p.read_text(encoding='utf-8-sig')), role, p)
        elif ext == '.npy':
            if role or name in IDS or 'ids' in name.split('_'):
                data = np.load(p, allow_pickle=False, mmap_mode='r')
                if role:
                    add(role, data, p)
                elif (data.shape == SHAPES['history'] and data.dtype.kind in 'ui'
                      and 0 <= data.min() <= data.max() < vocab
                      and _digest(data.astype('<i4')) == HISTORY_SHA):
                    add('history', data, p)
                elif data.shape in SHAPES.values():
                    anonymous.append((data,p))
        else:
            with zipfile.ZipFile(p) as z, np.load(p, allow_pickle=False) as archive:
                if len(set(archive.files)) != len(archive.files):
                    raise ValueError(f'Duplicate NPZ entries in {p}')
                for key in archive.files:
                    if RESERVE.search(key):
                        continue
                    target = _role(key) or (role if key in IDS else None)
                    if z.getinfo(key+'.npy').file_size <= MAX_SMALL:
                        if target:
                            add(target, archive[key], f'{p}#{key}')
                        elif key in IDS:
                            anonymous.append((archive[key],f'{p}#{key}'))

    # Saved scores can contain a plain "ids" array. Identify these only by an
    # exact match to the frozen token digest, never by shape or file order.
    for data, source in anonymous:
        if data.dtype.kind not in 'ui' or not data.size or data.min()<0 or data.max()>=vocab:
            continue
        for role,shape in SHAPES.items():
            if data.shape!=shape:continue
            valid={HISTORY_SHA} if role=='history' else expected.get(role,set())
            if valid & {_digest(data.astype('<i4')), _digest(data.astype('<i8'))}:
                add(role,data,source)

    # Never infer the FAIR confirmation from a count, unlabeled test rows or reserve.
    if 'validation' in parquet and ('calibration' not in arrays or 'speed' not in arrays):
        p = parquet['validation']
        docs = [text for _, text in _select(_articles(p), 8)]
        add('calibration', docs, p, True)
    if 'test' in parquet and 'history' not in arrays:
        p = parquet['test']
        add('history', list(_history(_articles(p)).values()), p, True)
    if 'calibration' not in arrays or not {'history', 'confirmation'}.intersection(arrays):
        raise ValueError(f'Found only {sorted(arrays)}. Need calibration (6,128 validation) '
                         'and history (58,65) or confirmation (128,65). '
                         'Provide a complete panels NPZ or local WikiText-2 parquet files.')
    seen = set()
    for role, a in arrays.items():
        # Check all prefixes, including the 24-token timing prompts, across and within panels.
        for row in a:
            key = row[:24].tobytes()
            if key in seen:
                raise ValueError(f'Duplicate or overlapping 24-token prefix in {role}')
            seen.add(key)
        if role in expected and role != 'speed':
            if expected[role] not in ({_digest(a)}, {_digest(a.astype('<i8'))}):
                raise ValueError(f'Inconsistent declared {role} ID digest. Supply a verified NPZ.')
            provenance[role]['verification'] += '+manifest'
    return arrays, provenance
