"""Prepara gli 11 file del Canterbury Corpus in una nuova cartella.

Uso con download: python -B canterbury.py corpus
Uso offline: python -B canterbury.py corpus --sources cartella_zip

L'archivio canterburycorpus.zip è la copia di data-compression.info.
Il manifest fissa gli SHA-256 dello ZIP scaricato e dei file estratti.
Il contenuto di ptt5 è identico al file pic di Calgary. Per una verifica
indipendente dai corpus precedenti escluderlo dal totale dei nuovi casi.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

REGISTRY = Path(__file__).with_name('canterbury.json')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def prepare(dest, sources=None):
    dest = Path(dest).resolve()
    if dest.exists():
        raise FileExistsError(dest)
    registry = json.loads(REGISTRY.read_text(encoding='utf-8'))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        out = Path(temp) / 'files'
        out.mkdir()
        for name, spec in registry['sources'].items():
            arc = Path(sources or temp) / spec['archive']
            if sources is None:
                with urlopen(spec['url'], timeout=120) as src, arc.open('xb') as f:
                    shutil.copyfileobj(src, f)
            if digest(arc) != spec['sha256']:
                raise ValueError(f'Impronta inattesa per {arc}')
            rows = [r for r in registry['rows'] if r['group'] == name]
            with ZipFile(arc) as z:
                if sorted(z.namelist()) != sorted(r['file'] for r in rows):
                    raise ValueError(f'Elenco file differente in {arc}')
                for row in rows:
                    member = row['file']
                    if not member or member in ('.','..') or Path(member).name != member:
                        raise ValueError(member)
                    target = out / member
                    with z.open(member) as src, target.open('xb') as f:
                        shutil.copyfileobj(src, f)
                    if target.stat().st_size != row['source'] or digest(target) != row['sha256']:
                        raise ValueError(f'Contenuto inatteso per {member}')
            print(name, len(rows), 'file verificati,', sum(r['source'] for r in rows), 'byte', flush=True)
        if dest.exists():
            raise FileExistsError(dest)
        out.rename(dest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest', type=Path)
    parser.add_argument('--sources', type=Path, help='Cartella che contiene canterburycorpus.zip')
    args = parser.parse_args()
    prepare(args.dest, args.sources)
