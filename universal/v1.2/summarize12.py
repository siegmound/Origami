from pathlib import Path
import json,csv,statistics
P='ABCDEFGH'
ref={i['file']:i for i in csv.DictReader(open('results/files.csv',encoding='utf-8-sig'))}
new=json.load(open('holdout.json'))
dig={k:v['sha256'] for k,v in ref.items()}|new
assert len(dig)==76 and len(set(dig.values()))==75
g={k:v['group'] for k,v in ref.items()}|dict.fromkeys(new,'Nuovo')
g['09_R3_19.npz']='ARCANA'
old=[f for f in ref if g[f] not in ['Controllo','ARCANA'] and f!='ptt5']
assert len(old)==56
groups={'Storico':old,'Nuovo':list(new),'ARCANA':[f for f in g if g[f]=='ARCANA'],'Cubi':['rotations.bin'],'Calgary':[f for f in old if g[f]=='Calgary'],'Silesia':[f for f in old if g[f]=='Silesia'],'Canterbury':[f for f in old if g[f]=='Canterbury'],'Campioni':[f for f in old if g[f]=='Campioni'],'Duplicato':['ptt5'],'Capacità':['4GiB+37']}
def save(name,rows):
    with open(name+'.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def item(v):
    r,s=v['pack'],v['unpack'];k=v['profile'];f=v.get('file','4GiB+37')
    assert v['verified'] and r['sha256']==s['sha256']==(dig[f] if f in dig else json.load(open('results/large.json'))['sha256'])
    if k=='A' and f in ref:assert r['stored']==int(ref[f]['maximum']),f
    return dict(group=g.get(f,'Capacità'),file=f,profile=k,raw=r['raw'],stored=r['stored'],pack_cpu=r['cpu'],unpack_cpu=s['cpu'],pack_wall=r['wall'],unpack_wall=s['wall'],pack_MiB=r['rss']/1024,unpack_MiB=s['rss']/1024,selected=str(r['selected']),sha256=r['sha256'],verified=True)
data={}
for root in ('measurements','capacity'):
    for path in sorted(Path(root).glob('*.json')):
        i=item(json.load(open(path)));data[i['file'],i['profile']]=i
def n(f,k):return data[f,k]['stored']
if __name__=='__main__':
    assert len(data)==616,len(data)
    for f in dig:
        assert n(f,'C')<=n(f,'B') and n(f,'D')<=n(f,'C') and n(f,'G')==min(n(f,'E'),n(f,'F')) and n(f,'H')>=n(f,'G'),f
    save('files12',list(data.values()))
    rows=[]
    for group,fs in groups.items():
        for k in P:
            a=[data[f,k] for f in fs];b=[n(f,'A')-n(f,k) for f in fs]
            row=dict(group=group,profile=k,count=len(fs),**{m:sum(i[m] for i in a) for m in ['raw','stored','pack_cpu','unpack_cpu','pack_wall','unpack_wall']},**{m:max(i[m] for i in a) for m in ['pack_MiB','unpack_MiB']},saved=sum(b),wins=sum(x>0 for x in b),losses=sum(x<0 for x in b),median_B=statistics.median(b),without_top4=sum(b)-sum(sorted([x for x in b if x>0],reverse=True)[:4]))
            rows.append(row)
            if group in ['Storico','Nuovo','ARCANA']:print(group,k,row['stored'],row['saved'],*[round(row[i],2) for i in ['pack_cpu','unpack_cpu','pack_MiB','unpack_MiB','wins','losses','without_top4']])
    save('summary12',rows)
