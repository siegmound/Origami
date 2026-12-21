"""Rigenera gli estratti inglesi del benchmark. Richiede duckdb==1.3.2."""
from pathlib import Path
import hashlib
import json
import re
import urllib.request
import duckdb

ROOT = Path(__file__).resolve().parent
REV = 'b08601e04326c79dfdd32d625aee71d232d685c3'
SPLITS = [
    ('test', 'test', 16, '5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91'),
    ('validation', 'calibration', 8, '204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c'),
]
LENGTH = 2560

def parquet(split, digest):
    path = ROOT / (split + '.parquet')
    if not path.exists():
        for revision in (REV, 'main'):
            url = f'https://huggingface.co/datasets/Salesforce/wikitext/resolve/{revision}/wikitext-2-raw-v1/{split}-00000-of-00001.parquet'
            try:
                with urllib.request.urlopen(url,timeout=60) as res:
                    buf = res.read()
            except OSError:
                if revision=='main':
                    raise
                continue
            if hashlib.sha256(buf).hexdigest()!=digest:
                raise ValueError(f'SHA256 inatteso per {split}')
            path.write_bytes(buf)
            break
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError(f'File non corrispondente a WikiText-2 {split}')
    return path

def select(split, count, digest, exclude=()):
    path = parquet(split,digest)
    with duckdb.connect() as db:
        rows = [r[0] for r in db.execute('SELECT text FROM read_parquet(?,file_row_number=true) ORDER BY file_row_number',[str(path)]).fetchall()]
    starts = [i for i,r in enumerate(rows) if re.fullmatch(r'\s*= [^=]+ =\s*',r)]
    eligible=[]
    for i,end in zip(starts, starts[1:]+[len(rows)]):
        body=''.join(rows[i+1:end]).strip()
        if len(body)>=LENGTH:
            eligible.append((rows[i].strip('= \n'),body[:LENGTH]))
    eligible=[e for e in eligible if e[0] not in exclude]
    print(split,"eligible",len(eligible))
    assert len(eligible)>=count
    return [eligible[(2*i+1)*len(eligible)//(2*count)] for i in range(count)]

def main():
    seen = set()
    for split,name,count,digest in SPLITS+[('test','holdout',16,SPLITS[0][3])]:
        selected = select(split,count,digest, seen if name=="holdout" else ())
        texts = [t for _,t in selected]
        assert len(set(texts))==count and all(len(t)==LENGTH for t in texts)
        titles = [s for s,_ in selected]
        if seen.intersection(titles):
            raise ValueError('Titoli duplicati fra calibrazione e test')
        seen.update(titles)
        raw='\n\n'.join(texts).encode('utf-8')
        (ROOT / (name+'.txt')).write_bytes(raw)
        (ROOT / (name+'.json')).write_text(json.dumps(texts,ensure_ascii=False,indent=2),encoding='utf-8')
        (ROOT / (name+'_titles.json')).write_text(json.dumps(titles,ensure_ascii=False,indent=2),encoding='utf-8')
        print(name,len(raw),hashlib.sha256(raw).hexdigest())

if __name__=='__main__':
    main()
