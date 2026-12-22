from pathlib import Path
import zipfile,tarfile,sysconfig,sys,hashlib,json
def prepare(dst,archive):
    dst.mkdir()
    with zipfile.ZipFile(archive) as z:
        for name in ('bible.txt','E.coli','world192.txt'):
            (dst/name).write_bytes(z.read(name))
    lib=Path(sysconfig.get_path('purelib'))
    for rel in ['scipy/stats/tests/data/levy_stable/stable-Z1-cdf-sample-data.npy','scipy/stats/_sobol_direction_numbers.npz','scipy/sparse/linalg/tests/propack_test_data.npz','pdfminer/cmap/to-unicode-Adobe-GB1.json.gz','scipy/constants/_codata.py','scipy/version.py','scipy/fftpack/tests/fftw_longdouble_ref.npz']:
        p=lib/rel
        (dst/p.name).write_bytes(p.read_bytes())
    (dst/'bash').write_bytes(Path('/usr/bin/bash').read_bytes())
    with tarfile.open(dst/'scipy_src.tar','w',format=tarfile.GNU_FORMAT) as t:
        for p in sorted((lib/'scipy').rglob('*.py')):
            info=tarfile.TarInfo(p.relative_to(lib).as_posix());info.size=p.stat().st_size
            with p.open('rb') as f:t.addfile(info,f)
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(dst.iterdir())}
if __name__=='__main__':
    manifest=prepare(Path(sys.argv[1]),sys.argv[2])
    if Path('holdout.json').exists() and manifest!=json.load(open('holdout.json')):raise ValueError('Different inputs')
    print(json.dumps(manifest,indent=2))
