"""Rigenera le misure della versione universale. Richiede una destinazione nuova."""
import argparse,sys,subprocess
from pathlib import Path
import tiles11
HERE=Path(__file__).resolve().parent
def run(script,*args,output=None):
    command=[sys.executable,'-B',str(HERE/script),*map(str,args)]
    if output is None:subprocess.run(command,check=True)
    else:
        with output.open('xb') as f:subprocess.run(command,stdout=f,check=True)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--sources',type=Path,help='Cartella con gli ZIP originali, evita il download')
    parser.add_argument('--jobs',type=int,default=2)
    parser.add_argument('--samples-only',action='store_true',help='Solo 16 campioni locali e controllo cubico')
    parser.add_argument('--arcana',type=Path,help='Cartella separata con i cinque NPY e il checkpoint del test storico')
    parser.add_argument('--speed',action='store_true',help='Misura velocità su quattro file in memoria')
    a=parser.parse_args()
    if a.jobs<1 or (a.speed and a.samples_only):parser.error('Verificare --jobs e --speed')
    root=a.out.resolve()
    root.mkdir(exist_ok=False,parents=True)
    other=root/'samples'
    run('sample11.py',other)
    demo=root/'control'
    demo.mkdir()
    (demo/'rotations.bin').write_bytes(tiles11.demo())
    dirs=[other,demo]
    if not a.samples_only:
        for name in ('corpora','canterbury'):
            target=root/name
            run(name+'.py',target,*(['--sources',a.sources.resolve()] if a.sources else []))
            dirs.append(target)
    if a.arcana:dirs.append(a.arcana.resolve())
    run('baseline11.py',root/'baselines',a.jobs,*dirs)
    for profile in ['fast','max']:
        run('bench11.py',root/profile,a.jobs,profile,8388608,*dirs)
    run('summary11.py',root,root/'results')
    if a.speed:run('speed11.py',root/'corpora',other,output=root/'results/speed.json')
    print(root/'results/files.csv')
if __name__=='__main__':main()
