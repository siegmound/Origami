"""Small independent checks for sensitivity, exact quotas and container boundaries."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from rank import allocate, score, kernel
from runtime6 import Writer, read_index, EMBED


class PlanTests(unittest.TestCase):
    def test_quota(self):
        for scores in [np.zeros(100, "u2"), np.arange(100, dtype="u2")[::-1],
                       np.arange(100, dtype="u2")//17]:
            tags, cuts = allocate(scores)
            np.testing.assert_array_equal(np.bincount(tags), [50,30,15,5])
            self.assertEqual(len(cuts), 3)
            for k in range(3):
                self.assertLessEqual(scores[tags == k].max(), scores[tags == k+1].min())
            np.testing.assert_array_equal(tags, allocate(scores)[0])

    def test_packed_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"tiny.oq6"
            f = Writer(path, {}, {})
            f.add("one", np.ones(4, "f"))
            f.add("two", np.zeros((2,2), "u1"))
            with self.assertRaises(ValueError):
                f.add("one", np.zeros(2, "f"))
            size = f.finish()
            self.assertEqual(read_index(path)["arrays"]["two"][0], 64)
            self.assertEqual(size, path.stat().st_size)
            path.write_bytes(path.read_bytes()[:-2])
            with self.assertRaises(ValueError):
                read_index(path)

    def test_size_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"over.oq6"
            f = Writer(path, {}, {})
            f.add("one", np.ones(4,"f"))
            with self.assertRaises(ValueError):
                f.finish(cap=10)
            self.assertFalse(path.exists())

    def test_native_importance(self):
        # A non-identity permutation, a nonzero rank term and a vocabulary lookup.
        rng = np.random.default_rng(42)
        m,n = 7,256
        ref = rng.integers(1,9,(m,n)).astype("f")
        b = ((ref.view("u4") >> 16).astype("u2"))
        x, g = (rng.integers(1,5,size=z).astype("f") for z in [n,m])
        for name in (EMBED, "normal"):
            dense = lambda sl: np.zeros_like(ref[sl])
            w = SimpleNamespace(dense=dense)
            if name == EMBED:
                stats = {name+"/x":g, name+"/g":x}
                error = ref
                weight = x
            else:
                order = rng.permutation(n)
                w = SimpleNamespace(order=order, base=w, left=np.ones((m,4),"f"),
                                    right=np.ones((4,n),"f"))
                stats = {name+"/x":x, name+"/g":g}
                error = ref[:,order]-4
                weight = x[order]
            result = score(w, name, b, stats, kernel(), 2)
            proxy = ((error**2*weight)*g[:,None]).reshape(m,n//64,64).sum(-1)
            np.testing.assert_array_equal(result, proxy.view("u4") >> 16)


if __name__ == "__main__":
    unittest.main()
