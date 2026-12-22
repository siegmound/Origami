"""Campioni generici per Origami 1.1. Nessun input proviene da ARCANA.

Eseguire python sample11.py cartella_nuova. Il programma usa i dati forniti
da matplotlib 3.10.8, scikit-learn 1.8.0 e Pillow 13.0.0. Non scarica dati.
Il file manifest incluso registra i byte della piattaforma di riferimento.
"""
import argparse, gzip, hashlib, io, json, math, random, struct, tarfile, wave, zipfile
from importlib.metadata import distribution
from pathlib import Path
from PIL import Image

def audio():
    rng=random.Random(17318)
    data=io.BytesIO()
    with wave.open(data,'wb') as w:
        rate=22050
        w.setparams((2,2,rate,0,'NONE','not compressed'))
        for i in range(10*rate):
            t=i/rate
            def channel(freq,slope):
                return round(12500*math.sin(math.tau*(freq*t+slope*t*t/2))+rng.gauss(0,22))
            w.writeframesraw(struct.pack('<hh',channel(220,80),channel(223,76)))
    return data.getvalue()

def doc():
    # Tabelle di magazzino sintetiche impaginate come PDF con pagine non compresse.
    rng=random.Random(27537)
    n=42
    objects=['<< /Type /Catalog /Pages 2 0 R >>',
             '<< /Type /Pages /Count %d /Kids [ %s ] >>'%(n,' '.join(f'{4+2*i} 0 R' for i in range(n))),
             '<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>']
    for i in range(n):
        objects.append('<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 3 0 R >> >> /Contents %d 0 R >>'%(5+2*i))
        lines=[f'Inventario di prova - settore {i+1:02}', 'Codice          Scaffale       Articolo           Quantita']
        for j in range(52):
            item=rng.choice(('Viti','Bulloni','Rondelle','Spine','Cerniere','Ganci'))
            lines.append(f'{i+1:02}-{j:03}-{rng.randrange(10000):04}     {rng.randrange(1,100):02}             {item:<19}{rng.randrange(1,950):4}')
        stream='BT /F1 10 Tf 60 785 Td 13 TL\n'+''.join(f'({x}) Tj T*\n' for x in lines)+'ET\n'
        objects.append(f'<< /Length {len(stream)} >>\nstream\n{stream}endstream')
    out=bytearray(b'%PDF-1.4\n')
    refs=['0000000000 65535 f \n']
    for i,v in enumerate(objects,1):
        refs.append(f'{len(out):010} 00000 n \n')
        out.extend(f'{i} 0 obj\n{v}\nendobj\n'.encode())
    out.extend((f'xref\n0 {len(refs)}\n'+''.join(refs)+
        f'trailer\n<< /Size {len(refs)} /Root 1 0 R >>\nstartxref\n{len(out)}\n%%EOF\n').encode())
    return bytes(out)

def generate():
    mpl,sk=distribution('matplotlib'),distribution('scikit-learn')
    def data(dist,path):return dist.locate_file(path).read_bytes()
    m='matplotlib/mpl-data/'
    yield 'licenza.txt','testo','reale','Licenza della distribuzione Matplotlib',data(mpl,next(x for x in mpl.files if str(x).endswith('.dist-info/LICENSE')))
    yield 'stocks.csv','tabella','reale','Matplotlib, sample_data/Stocks.csv',data(mpl,m+'sample_data/Stocks.csv')
    yield 'classification.py','codice','reale','scikit-learn, sklearn/metrics/_classification.py',data(sk,'sklearn/metrics/_classification.py')
    yield 'font.ttf','font','reale','Matplotlib, DejaVu Sans',data(mpl,m+'fonts/ttf/DejaVuSans.ttf')
    yield 'membrane.dat','numerico','reale','Matplotlib, sample_data/membrane.dat',data(mpl,m+'sample_data/membrane.dat')
    yield 'topobathy.npz','compresso','reale','Matplotlib, sample_data/topobathy.npz',data(mpl,m+'sample_data/topobathy.npz')
    jpeg=data(sk,'sklearn/datasets/images/china.jpg')
    credit='scikit-learn, china.jpg, danielbuechele, CC BY 2.0, https://www.flickr.com/photos/danielbuechele/6061409035/'
    yield 'china.jpg','compresso','reale',credit,jpeg
    with Image.open(io.BytesIO(jpeg)) as image:
        for ext,group in [('bmp','raster'),('png','compresso')]:
            out=io.BytesIO()
            image.convert('RGB').save(out,format=ext.upper())
            yield 'china.'+ext,group,'convertito',f'Conversione {ext.upper()} con Pillow della fotografia {credit}',out.getvalue()
    yield 'audio.wav','audio','generato','Segnale stereo di prova, 10 s di frequenze crescenti con rumore, PCM 16 bit',audio()
    yield 'inventario.pdf','documento','generato','42 pagine di inventario simulato, PDF 1.4 a flussi non compressi',doc()
    rng=random.Random(84472)
    entries=[dict(id=i,zone=rng.choice(['NW','NE','SW','SE']),temperature=round(rng.gauss(18,6),2),humidity=rng.randint(10,99),rain=round(rng.expovariate(0.7),2)) for i in range(8000)]
    yield 'meteo.json','dati','generato','8.000 osservazioni meteorologiche simulate',json.dumps(entries,separators=(',',':')).encode()
    yield 'checks.py.gz','compresso','convertito','Gzip del sorgente sklearn/utils/estimator_checks.py',gzip.compress(data(sk,'sklearn/utils/estimator_checks.py'),compresslevel=6,mtime=0)
    out=io.BytesIO()
    with zipfile.ZipFile(out,'w') as archive:
        for name in sorted(str(f) for f in sk.files if str(f).startswith('sklearn/ensemble/') and f.suffix=='.py'):
            info=zipfile.ZipInfo(name)
            info.create_system=3
            archive.writestr(info,data(sk,name),compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
    yield 'ensemble.zip','compresso','convertito','Sorgenti Python di sklearn/ensemble in ZIP DEFLATE',out.getvalue()
    yield 'random.bin','casuale','generato','Byte pseudocasuali indipendenti, seme 101010',random.Random(101010).randbytes(512*1024)
    out=io.BytesIO()
    with tarfile.open(fileobj=out,mode='w',format=tarfile.USTAR_FORMAT) as tar:
        names=sorted(str(f) for f in mpl.files if str(f).startswith('matplotlib/') and '/tests/' not in str(f) and f.suffix in ('.py','.png','.afm') and 'sample_data' not in str(f))
        for name in names:
            content=data(mpl,name)
            member=tarfile.TarInfo(name)
            member.size=len(content)
            tar.addfile(member,io.BytesIO(content))
    yield 'risorse.tar','misto','generato','TAR senza compressione con sorgenti, immagini e metriche dei font di Matplotlib, esclusi i test e sample_data',out.getvalue()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest',type=Path)
    parser.add_argument('--manifest',type=Path,help='Scrive anche un nuovo elenco dei campioni fuori dalla cartella dati')
    args=parser.parse_args()
    args.dest.mkdir(exist_ok=True,parents=True)
    records=[]
    for file,group,kind,origin,b in generate():
        with (args.dest/file).open('xb') as f:f.write(b)
        row=dict(file=file,group=group,kind=kind,origin=origin,source=len(b),sha256=hashlib.sha256(b).hexdigest())
        records.append(row)
        print(file,len(b),flush=True)
    if args.manifest:
        with args.manifest.open('x',encoding='utf-8') as f:json.dump(records,f,ensure_ascii=False,indent=2)
    ref=Path(__file__).with_name('samples_manifest.json')
    if ref.is_file():
        expected={x['file']:x['sha256'] for x in json.loads(ref.read_text(encoding='utf-8'))}
        mismatches=[x['file'] for x in records if expected.get(x['file'])!=x['sha256']]
        if mismatches:print('Versione o piattaforma con byte differenti',mismatches)
    print('File e byte',len(records),sum(x['source'] for x in records))
if __name__=='__main__':main()
