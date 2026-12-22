"""Verifica di formato, portabilità e indipendenza dal nome della sorgente."""
import io,random,unittest,tempfile
from pathlib import Path
import origami11 as og
import bwt11,rankportable

class Short(io.BytesIO):
    def read(self,n=-1):
        if n<0:raise ValueError('Lettura non limitata')
        return super().read(min(n,33))
def roundtrip(data,profile='fast',block=4096):
    out=io.BytesIO()
    stats=og.pack_stream(Short(data),out,block=block,profile=profile)
    dest=io.BytesIO()
    report=og.unpack_stream(Short(out.getvalue()),dest)
    if dest.getvalue()!=data or stats['sha256']!=report['sha256']:raise AssertionError
    return out.getvalue(),stats
class Universal(unittest.TestCase):
    def test_boundaries(self):
        for size in (0,1,7,15,16,63,64,127,128,255,256,4095,4096,4097,8192,8193):
            data=random.Random(size).randbytes(size)
            blob,info=roundtrip(data,'max' if size<1024 else 'fast')
            self.assertEqual(len(blob),info['stored'])
            self.assertLessEqual(len(blob),size+66+14*((size+4095)//4096))
    def test_all_bytes(self):
        x=bytes(range(256))*18+b'\x00\xff'
        for profile in ('fast','max'):roundtrip(x,profile)
    def test_short_writes(self):
        class Partial(io.BytesIO):
            def write(self,data):return super().write(data[:7])
        raw=bytes(range(256))*63+b'!'
        archive=Partial()
        og.pack_stream(Short(raw),archive,4096,'fast')
        out=Partial()
        og.unpack_stream(Short(archive.getvalue()),out)
        self.assertEqual(out.getvalue(),raw)
    def test_repeat(self):
        s=[bytes([i])*4096 for i in range(5)]
        b,r=roundtrip(b''.join(s[:4]+s[:4]+s[4:]+s[:1]))
        self.assertEqual(r['selected']['repeat'],4)
    def test_no_extension(self):
        with tempfile.TemporaryDirectory() as d:
            src=Path(d)/'nessun_suffisso'
            src.write_bytes((b'Testo identico.\n'*3000)+bytes(range(256)))
            outputs=set()
            for i,suffix in enumerate(('','.jpg','.npz','.zip','.txt','.exe','.bin')):
                new=src.with_suffix(suffix)
                src.rename(new) if new!=src else None
                src=new
                archive=Path(d)/(str(i)+'.ogu')
                og.pack(src,archive)
                outputs.add(archive.read_bytes())
            self.assertEqual(len(outputs),1)
    def test_wrong_inputs(self):
        blob,_=roundtrip(bytes(range(251))*47,'max')
        for s in (b'',blob[:1],blob[:12],blob[:-1],blob[:-33],blob+b'x',blob+blob):
            with self.assertRaises(ValueError):og.unpack_stream(io.BytesIO(s))
        for pos in [0,5,12,16,23,26,len(blob)//2,len(blob)-1]:
            z=bytearray(blob)
            z[pos]^=64
            with self.assertRaises(ValueError):og.unpack_stream(io.BytesIO(z))
        with self.assertRaises(ValueError):og.unpack_stream(io.BytesIO(blob),limit=12)
    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            a,b=Path(d)/'a',Path(d)/'b'
            a.write_bytes(b'originale')
            with self.assertRaises(FileExistsError):og.pack(a,a)
            with self.assertRaises(ValueError):og.unpack(a,b)
            self.assertTrue(a.read_bytes()==b'originale' and not b.exists())
    def test_codecs(self):
        data=(b'abc'*3000)+b'xyz'
        for key in range(5):
            payload=og.deflate(key,data)
            self.assertEqual(og.inflate(key,payload,len(data)),data)
            with self.assertRaises(ValueError):og.inflate(key,payload,len(data)-1)
    def test_portable(self):
        for raw in (bytes(range(256))*4,random.Random(48).randbytes(1300),b'z'*8192,b'\xff'+b'\x00'*2):
            b=rankportable.encode(raw)
            self.assertEqual(rankportable.decode(b,len(raw)),raw)
            if bwt11._fn:
                ct=bwt11.ct
                buf=ct.create_string_buffer(8*len(raw)+200)
                size=bwt11._fn(raw,len(raw),buf,len(buf),0)
                self.assertEqual(buf[:size],b)
                self.assertEqual(bwt11._fn(b,len(b),buf,len(raw),1),len(raw))
                self.assertEqual(buf[:len(raw)],raw)
    def test_cli_families(self):
        data=og.tiles11.demo()
        _,r=roundtrip(data,'fast',1<<20)
        self.assertTrue(any(x.startswith('tiles/') for x in r['selected']))
        a=b'lorem ipsum dolor sit amet, quo?\n'*800
        b=bwt11.encode(a)
        self.assertEqual(bwt11.decode(b,len(a)),a)
if __name__=='__main__':unittest.main(verbosity=2)
