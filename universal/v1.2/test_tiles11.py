"""Verifiche indipendenti delle tessere ruotate e traslate."""
import unittest
import numpy as np
import tiles11 as t


def pattern(side,ngroups,n):
    rng = np.random.default_rng(4112+side)
    prototypes = rng.integers(0,256,(ngroups,side**3),dtype='u1')
    angles = rng.integers(0,24,n)
    turns = t._geometry(side)[0][angles]
    return (np.take_along_axis(prototypes[np.arange(n)%ngroups],turns,axis=1)
            +rng.integers(0,256,(n,1),dtype='u1')).tobytes()


class TestTiles(unittest.TestCase):
    def test_demo(self):
        data = t.demo()
        self.assertEqual(len(data),524288)
        ((name,blob),) = t.candidates(data)
        self.assertEqual(name,'cube4')
        self.assertLess(len(blob),len(data))
        self.assertEqual(t.restore(blob,len(data)),data)

    def test_group(self):
        for side in (2,3,4):
            q,inv,_ = t._geometry(side)
            self.assertEqual(len(set(map(tuple,q))),24)
            points = np.indices((side,)*3).reshape(3,-1).T
            for p,r in zip(q,inv):
                basis = points[p[[side*side,side,1]]]-points[p[0]]
                self.assertEqual(round(np.linalg.det(basis)),1)
                self.assertTrue(np.array_equal(p[r],np.arange(side**3)))

    def test_all_rotations(self):
        rng = np.random.default_rng(4115)
        for side in (2,3,4):
            w = side**3
            q,inv,_ = t._geometry(side)
            for x in (rng.integers(0,256,w,dtype='u1'),np.zeros(w,'u1'),np.eye(w,dtype='u1')[0]):
                rows=x[q]+np.arange(24,dtype='u1')[:,None]
                base,angles,shifts=t._canonical(rows,side)
                self.assertTrue(np.all(base==base[0]))
                restored=np.take_along_axis(base,inv[angles],axis=1)+shifts[:,None]
                self.assertTrue(np.array_equal(rows,restored))

    def test_candidates(self):
        for side in (2,3,4):
            data=pattern(side,9,512)+b'xyz'
            ((name,blob),)=t.candidates(data)
            self.assertEqual(name,'cube'+str(side))
            self.assertEqual(t.restore(blob,len(data)),data)

    def test_groups_and_ids(self):
        for side in (2,3,4):
            for groups in (1,256,257):
                data=pattern(side,groups,t._GROUP+11)+bytes(side**3-1)
                blob=t._encode(data,side)
                self.assertEqual(t.restore(blob,len(data)),data)

    def test_negative(self):
        for x in (b'',bytes(42),bytes(100000),np.random.default_rng(12).bytes(300000)):
            self.assertEqual(list(t.candidates(x)),[])

    def test_malformed(self):
        x=pattern(4,4,256)+b'end'
        data=t._encode(x,4)
        head=t._HEADER.size
        count=t._COUNT.unpack_from(data,head)[0]
        ids=head+2+count*63
        def change(i,v):
            return data[:i]+bytes([v])+data[i+1:]
        for blob in (data[:-1],data+b'z',data[:2],change(0,5),change(head,0),
                     change(ids,count),change(ids+256,24),change(1,0)):
            with self.assertRaises(ValueError):
                t.restore(blob,len(x))
        with self.assertRaises(ValueError):
            t.restore(data,len(x)+1)

if __name__=='__main__':
    unittest.main(verbosity=2)
