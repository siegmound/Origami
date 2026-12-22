"""Tempi indicativi di sola elaborazione in RAM su quattro file, un processo."""
from origami11 import *
from statistics import median
import io,sys
def run(corp,samples,rounds=3):
    fields=[corp/'book1',samples/'audio.wav',samples/'china.jpg',samples/'risorse.tar']
    data=[p.read_bytes() for p in fields]
    report=dict(method='Mediana di tre passaggi sequenziali su file in memoria, dopo riscaldamento. Origami include la verifica di codifica. Nessun I/O su disco nel cronometro.',files=[p.name for p in fields],raw=sum(map(len,data)),rows={})
    def test(name,enc,dec):
        enc(data[0][:32768])
        compression=[];decompression=[]
        for _ in range(rounds):
            t=time.perf_counter()
            packed=[enc(b) for b in data]
            t1=time.perf_counter()
            out=[dec(b) for b in packed]
            t2=time.perf_counter()
            require(out==data)
            compression.append(t1-t)
            decompression.append(t2-t1)
        report['rows'][name]=dict(bytes=sum(map(len,packed)),pack_s=median(compression),
            unpack_s=median(decompression),times=[compression,decompression])
    for n in (9,19):test('z'+str(n),zs.ZstdCompressor(level=n).compress,zs.ZstdDecompressor().decompress)
    test('xz6',lambda a:lzma.compress(a,preset=6),lzma.decompress)
    for profile in ('fast','max'):
        def enc(a):
            dst=io.BytesIO()
            pack_stream(io.BytesIO(a),dst,profile=profile)
            return dst.getvalue()
        def dec(a):
            dst=io.BytesIO()
            unpack_stream(io.BytesIO(a),dst)
            return dst.getvalue()
        test(profile,enc,dec)
    return report
if __name__=='__main__':print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2])),indent=2))
