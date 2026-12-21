"""Recupero verificato dal repository ufficiale Qwen2.5-7B base."""
from pathlib import Path
import json,sys,hashlib,subprocess
root=Path(__file__).resolve().parent
repo=json.loads((root/'scale'/'repo.json').read_text())
import os
folder=Path(os.environ.get('SHARD_DIR',root/'model7'))
folder.mkdir(exist_ok=True)
def get(fn):
    d=next(x for x in repo['siblings'] if x['rfilename']==fn)
    p=folder/fn
    def verify(path):
        assert path.stat().st_size==d['size']
        if 'lfs' in d:
            with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==d['lfs']['sha256']
        else:
            assert hashlib.sha1(f'blob {d["size"]}\0'.encode()+path.read_bytes()).hexdigest()==d['blobId']
    if p.exists():verify(p);return
    temp=p.with_name(fn+'.part')
    url='https://huggingface.co/Qwen/Qwen2.5-7B/resolve/'+repo['sha']+'/'+fn
    subprocess.run(['curl','-fsSL','--retry','2','--connect-timeout','30','--max-time','720','-o',str(temp),url],check=True)
    verify(temp);temp.replace(p)
    print('OK',p.name,d['size'],flush=True)
if __name__=='__main__':
    for s in sys.argv[1:] or ['0','1','2','3','4']:
        if s=='0':
            for n in ('config.json','model.safetensors.index.json','tokenizer.json','tokenizer_config.json','generation_config.json'):get(n)
        else:get(f'model-{int(s):05d}-of-00004.safetensors')
