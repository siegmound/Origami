"""Verifiche indipendenti del ramo geometrico sul flusso di byte."""
import unittest
import numpy as np
import folds11 as f


class TestFolds(unittest.TestCase):
    def test_pitches_and_borders(self):
        rng = np.random.default_rng(20261222)
        source = rng.bytes(386)
        for w in f.WIDTHS:
            for offset in range(w):
                for big in ([False,True] if w>1 else [False]):
                    n = (len(source)-offset)//w
                    for layout in ([f.LINEAR,f.LANES,f.BITS] if w>1 else [f.LINEAR,f.BITS]):
                        for op in (f.PLAIN,f.SUB,f.ZZ,f.XOR):
                            if op==f.PLAIN and layout==f.LINEAR:
                                continue
                            for q in ([()] if op==f.PLAIN else [(1,),(n-1,),(1,1),(3,11),(1,4,36)]):
                                code = f._encode(source,(w,offset,big,op,layout,q))
                                self.assertEqual(len(code),len(source)+f.HEADER.size)
                                self.assertEqual(f.restore(code,len(source)),source)

    def test_arbitrary_input(self):
        rng = np.random.default_rng(2026)
        for n in (0,1,13,127,128,129,257,513,991,1023,12345,16384,16385,65535,65536,65537):
            for source in (rng.bytes(n),bytes(n),np.arange(n,dtype='u1').tobytes()):
                tests = list(f.candidates(source))
                self.assertLessEqual(len(tests),2)
                for name,packed in tests:
                    self.assertIsInstance(name,str)
                    self.assertEqual(f.restore(packed,n),source)

    def test_grid(self):
        # Ogni riga è una copia perturbata di una riga di valori casuali.
        # Non sono inseriti metadati che rivelino la geometria.
        rng = np.random.default_rng(611)
        data = rng.integers(0,65536,173,dtype='u2') + rng.integers(0,8,(1501,173),dtype='u2')
        source = bytes([16]) + data.astype('>u2').tobytes() + b'xk'
        tests = list(f.candidates(source))
        self.assertTrue(tests)
        for _,packed in tests:
            self.assertEqual(f.restore(packed,len(source)),source)

    def test_invalid_descriptor(self):
        n = 151
        for fields in (
            (3,0,2,1,1,0,0), (0,0,2,1,1,0,0), (1,1,2,1,1,0,0),
            (1,0,3,1,1,0,0), (1,0,10,1,1,0,0), (2,0,24,0,0,0,0),
            (2,0,0,0,0,0,0), (2,0,8,1,1,0,0), (1,0,2,0,0,0,0),
            (8,0,2,1,n//8,0,0), (8,0,2,1,0,0,0), (8,0,2,4,1,3,9),
            (8,0,2,1,1,3,0)):
            code=f.HEADER.pack(*fields)+bytes(n)
            with self.assertRaises(ValueError):
                f.restore(code,n)
        ok=f._encode(bytes(n),(8,1,True,f.XOR,f.BITS,(1,3,9)))
        for b in (ok[:-1],ok+b'x',b''):
            with self.assertRaises(ValueError):
                f.restore(b,n)


if __name__ == '__main__':
    unittest.main(verbosity=2)
