"""Aggrega costi in byte e verifica la coerenza di dimensioni, digest e candidati."""
import json,csv,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def check(x):
    if not x:raise ValueError('Risultati incompleti o incoerenti')
def report(src,dest):
    dest.mkdir(exist_ok=True,parents=True)
    ref=read(ROOT/'corpora.json')['rows']
    if (ROOT/'canterbury.json').exists():ref+=read(ROOT/'canterbury.json')['rows']
    index={r['file']:r for r in ref}
    for r in read(ROOT/'samples_manifest.json'):
        index[r['file']]=dict(r,group='Campioni',category=r['group'])
    records=[]
    for p in sorted((src/'max').glob('*.json')):
        b=read(src/'baselines'/p.name);m=read(p);f=read(src/'fast'/p.name)
        name=m['file']
        meta=index.get(name)
        if meta is None:
            group=('Controllo' if name=='rotations.bin' else 'Checkpoint' if name=='09_R3_19.npz' else 'ARCANA' if name.startswith('arc_') else 'Altri')
            meta=dict(group=group)
        elif m['sha256']!=meta['sha256'] or m['raw']!=meta['source']:
            if meta['group']!='Campioni':raise ValueError(f'Sorgente diversa dal corpus per {name}')
            print(f'Campione locale diverso dal riferimento, conteggiato separatamente per {name}')
            meta=dict(group='Varianti')
        for q in (m,f):
            check(q['verified'] and q['file']==b['file'] and q['sha256']==b['sha256'] and q['raw']==b['source'])
            check(q['stored']==66+sum(14+r['payload'] for r in q['records']))
            check(sum(r['raw'] for r in q['records'])==q['raw'])
            check(all(r['payload']==min(r['costs'].values())==r['costs'][r['chosen']] for r in q['records']))
            check(q['stored']<=q['raw']+66+14*q['blocks'])
            choices={}
            for rec in q['records']:
                key=rec['chosen']
                if key.startswith(('fold/','tiles/')):key=key.split('/')[0]+'/'+key.split('/')[-1]
                choices[key]=choices.get(key,0)+1
            q['selected']=choices
        def drop(*labels):
            return 66+sum(14+min(v for k,v in r['costs'].items() if k.split('/')[0] not in labels) for r in m['records'])
        row=dict(group=meta['group'],file=name,source=b['source'],**b['sizes'],best_external=min(b['sizes'].values()),
                 fast=f['stored'],maximum=m['stored'],direct=drop('bwt','fold','tiles'),no_geometry=drop('fold','tiles'),
                 no_bwt=drop('bwt'),no_tiles=drop('tiles'),v08=meta.get('v08'),sha256=m['sha256'],
                 max_methods=', '.join(m['selected']))
        records.append(dict(row=row,base=b,fast=f,maximum=m))
    cols=list(records[0]['row'])
    groups={}
    used={r['row']['sha256'] for r in records if r['row']['group'] in ('Calgary','Silesia')}
    for category in sorted(set(r['row']['group'] for r in records))+['Standard30','Standard41','Canterbury10','Standard40']:
        filter_={'Canterbury10':('Canterbury',),'Standard40':('Silesia','Calgary','Canterbury'),'Standard30':('Silesia','Calgary'),'Standard41':('Silesia','Calgary','Canterbury')}.get(category,(category,))
        part=[x['row'] for x in records if x['row']['group'] in filter_]
        if category in ('Standard40','Canterbury10'):
            part=[r for r in part if r['group']!='Canterbury' or r['sha256'] not in used]
        if len(set(r['group'] for r in part))!=len(filter_):continue
        keys=[key for key in cols if all(isinstance(r[key],int) for r in part)]
        sizes={key:sum(r[key] for r in part) for key in keys}
        wins={key:sum(r['maximum']<r[key] for r in part) for key in keys}
        groups[category]=dict(files=len(part),totals=sizes,wins=wins)
        print(category,len(part),sizes,wins)
    with (dest/'files.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=cols)
        writer.writeheader()
        for elem in records:writer.writerow(elem['row'])
    (dest/'results.json').write_text(json.dumps(dict(groups=groups,files=records),indent=2))
if __name__=='__main__':report(Path(sys.argv[1]),Path(sys.argv[2]))
