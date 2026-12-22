"""Confronta le misurazioni pubblicate con una replica, anche parziale, per nome e SHA-256."""
from pathlib import Path
import json,argparse

def data(root):
    doc=json.loads((root/'results'/'results.json').read_text(encoding='utf-8'))
    return {f['row']['file']:f for f in doc['files']}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('replica',type=Path,help='Cartella creata da reproduce11.py')
    args=parser.parse_args()
    original=data(Path(__file__).resolve().parent)
    repeat=data(args.replica)
    verified=matched=same_bytes=same_external=0
    for name,file in repeat.items():
        template=original.get(name)
        if not template or template['row']['sha256']!=file['row']['sha256']:
            print('Ingresso diverso o aggiuntivo',name)
            continue
        matched+=1
        if template['base']['sizes']==file['base']['sizes']:same_external+=1
        else:print('Riferimenti esterni diversi',name)
        for profile in ('fast','maximum'):
            a,b=template[profile],file[profile]
            if not b['verified'] or b['sha256']!=a['sha256']:raise ValueError(name)
            verified+=1
            if (a['archive_sha256'],a['stored'])==(b['archive_sha256'],b['stored']):same_bytes+=1
            else:print('Archivio differente',name,profile,b['stored']-a['stored'],'B')
    print(f'{matched}/{len(repeat)} ingressi della replica coincidono con il riferimento di {len(original)} ingressi')
    print(f'{verified} ripristini confermati, {same_bytes} archivi identici, {same_external}/{matched} serie esterne identiche')
    if not matched or matched!=len(repeat) or verified!=same_bytes or same_external!=matched:raise SystemExit(1)
if __name__=='__main__':main()
