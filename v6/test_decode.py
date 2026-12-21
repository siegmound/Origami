"""Confronta il decoder integrato con un impacchettamento NumPy indipendente."""
from pathlib import Path
import tempfile
import subprocess
import unittest
from unittest.mock import patch
import numpy as np
import decode


def sample(m=63, groups=9, seed=180):
    rng = np.random.default_rng(seed)
    width = np.array([3,4,6,8])
    kinds = rng.integers(4, size=(m,groups), dtype='u1')
    kinds[:4] = np.arange(4, dtype='u1')[:,None]
    shifts = np.arange(4, dtype='u1')*2
    tags = np.pad(kinds, ((0,0),(0,(-groups)%4))).reshape(m,-1,4)
    tags = ((tags<<shifts).sum(2)).astype('u1')
    offsets = np.r_[0,(width[kinds].sum(1)*8).cumsum()].astype('<u4')
    lut = rng.normal(size=(4,256)).astype('f')
    scales = rng.integers(256, size=kinds.shape, dtype='u1')
    scales[0] = 0
    scales[1] = 255
    bias = (2**(width[kinds]-1))[:,:,None]
    codes = rng.integers(256, size=(m,groups,64), dtype='u1') & ((2*bias-1).astype('u1'))
    codes[:,:,0] = 0
    codes[:,:,-1] = (2*bias[:,:,0]-1).astype('u1')
    expected = ((codes-bias).astype('f') * lut[kinds,scales,None]).reshape(m,-1)
    stream = bytearray()

    def low2(c):
        return np.bitwise_or.reduce((c.reshape(4,16)&3) << shifts[:,None], axis=0)

    for t,b in zip(kinds.flat,codes.reshape(-1,64)):
        if t==0:
            stream.extend(low2(b))
            stream.extend(np.packbits(b>>2, bitorder='little'))
        elif t in (1,2):
            stream.extend((b[:32]&15) | (b[32:]<<4))
            if t==2:
                stream.extend(low2(b>>4))
        else:
            stream.extend(b)
    return (np.frombuffer(stream, 'u1'), offsets, tags, scales, lut),expected


class TestDecode(unittest.TestCase):
    def compare(self):
        for groups in (1,2,3,4,13,56,296):
            args, expected = sample(groups=groups)
            mat = decode.Packed(*args, threads=3)
            x = np.random.default_rng(42).standard_normal(mat.n, dtype='f')
            self.assertEqual(mat.m, expected.shape[0])
            self.assertEqual(mat.n, groups*64)
            self.assertEqual(mat.cost, sum(a.nbytes for a in args))
            np.testing.assert_array_equal(mat.dense(), expected)
            for pick in (slice(3,2),slice(None,None,-2),np.array([[2,-2],[0,2]]),5,-1):
                np.testing.assert_array_equal(mat.dense(pick), expected[pick])
            ref = expected.astype('d') @ x.astype('d')
            den = np.linalg.norm(ref)
            self.assertLess(np.linalg.norm(mat.mv(x)-ref)/den, 3e-6)

    def test_native(self):
        self.compare()

    def test_scalar(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(__file__).with_name('decode.cpp')
            out = Path(tmp)/'scalar.so'
            subprocess.run(['g++','-std=c++17','-O2','-fPIC','-shared','-DLINEAR_PORTABLE',
                            str(src),'-o',str(out)],check=True)
            with patch.object(decode, '_lib', decode._load(out)):
                self.compare()

    def test_guards(self):
        args,expected = sample()
        q,off,t,s,lut = args
        def reject(idx, value):
            alt = list(args)
            alt[idx] = value
            with self.assertRaises(ValueError):
                decode.Packed(*alt,threads=1)
        reject(0,q[:-1])
        reject(0,q[::2])
        reject(1,off[1:])
        reject(1,off.astype('i8'))
        wrong = off.copy()
        wrong[2] = off[3]
        reject(1,wrong)
        wrong = t.copy()
        wrong[0,0] |= 3
        reject(2,wrong)
        wrong = t.copy()
        wrong[0,-1] |= 128
        reject(2,wrong)
        reject(3,s[:-1])
        reject(4,lut.flatten())
        reject(4,lut.astype('d'))
        reject(4,np.full_like(lut,np.nan))
        mat = decode.Packed(*args,threads=1)
        off[:] = 0
        t[:] = 0
        np.testing.assert_array_equal(mat.dense(),expected)
        for ids in (mat.m,-mat.m-1,np.array([2**64-1],dtype='u8')):
            with self.assertRaises(IndexError):
                mat.dense(ids)
        for x in (np.zeros(mat.n),np.zeros(mat.n-1,'f'),np.zeros(2*mat.n,'f')[::2]):
            with self.assertRaises(ValueError):
                mat.mv(x)


if __name__ == '__main__':
    unittest.main()
