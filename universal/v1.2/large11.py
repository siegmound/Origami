"""Verifica facoltativa oltre i 32 bit. Costruisce un file temporaneo ripetitivo di 4 GiB + 37 byte."""
from origami11 import *
import tempfile,sys,platform
class Compare:
    def __init__(self,src):self.src=src
    def write(self,data):
        require(self.src.read(len(data))==data)
        return len(data)
def run():
    with tempfile.TemporaryDirectory() as root:
        src=Path(root)/'test.bin'
        dst=Path(root)/'test.ogu'
        piece=bytes(range(256))*4096
        with src.open('xb') as f:
            for i in range(512):
                # Alterna quattro blocchi da 8 MiB. Gli indici del blocco sono parte dei dati.
                f.write(bytes([i%4])+piece[1:])
                for j in range(7):f.write(piece)
            f.write(piece[:37])
        del piece
        start=time.monotonic()
        result=pack(src,dst,profile='fast')
        middle=time.monotonic()
        with src.open('rb') as f,dst.open('rb') as g:
            rep=unpack_stream(g,Compare(f))
            require(not f.read(1))
        stop=time.monotonic()
        require(src.stat().st_size==result['raw']==rep['raw']==(1<<32)+37)
        require(dst.stat().st_size==result['stored'] and rep['sha256']==result['sha256'])
        result.update(verified=True,pack_s=middle-start,unpack_compare_s=stop-middle,platform=platform.system(),
                      note='4 blocchi distinti ripetuti 128 volte e coda di 37 byte. Test di capacità, escluso dalle statistiche di compressione.')
        if sys.platform.startswith('linux'):
            import resource
            result['max_rss_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':run()
