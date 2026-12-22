import origami12 as o,unittest,random,tempfile,io
from pathlib import Path
class Tests12(unittest.TestCase):
    def test_context(self):
        for x in (b'a'*22222,bytes(range(256))*100,random.Random(55).randbytes(32000)):
            b=o.context(x)
            self.assertEqual(o.inverse(5,0,b,len(x),[]),x)
            with self.assertRaises(ValueError):o.inverse(5,0,b+b'x',len(x),[])
    def test_profiles(self):
        with tempfile.TemporaryDirectory() as d:
            src,a,b=[Path(d)/n for n in 'sab']
            for x in (b'',b'abc',b'word 1\nword 2\n'*900,random.Random(53).randbytes(4096)*3):
                src.write_bytes(x)
                for k in 'ABCDEFGH':
                    r=o.pack(src,a,k,4096)
                    o.unpack(a,b)
                    self.assertEqual(b.read_bytes(),x)
                    b.unlink()
                    data=a.read_bytes()
                    with self.assertRaises(ValueError):o.unpack_stream(io.BytesIO(data[:-1]))
                    if x:
                        with self.assertRaises(ValueError):o.unpack_stream(io.BytesIO(data),limit=len(x)-1)
                    if k=='A':
                        with src.open('rb') as f:
                            out=io.BytesIO();o.o.pack_stream(f,out,4096,'max')
                            self.assertEqual(out.getvalue(),data)
                    a.unlink()
    def test_legacy(self):
        with open('examples/rotations.ogu','rb') as f:
            out=io.BytesIO();o.unpack_stream(f,out)
            self.assertEqual(out.getvalue(),o.tiles11.demo())
