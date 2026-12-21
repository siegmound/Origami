"""Verifica di codici, scale, triangolo e formato per i quattro livelli di precisione."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import encode as enc
    from .decode import Packed
else:
    import encode as enc
    from decode import Packed


BITS = np.array([3, 4, 6, 8], dtype=int)


def lut():
    positive = np.geomspace(0.125, 16., 128, dtype=np.float32) / (1 << (BITS[:, None]-1))
    return np.concatenate([positive, -positive], axis=1).astype("f")


def checked_block(w, d, tag, table, scale_index, triangle):
    """Implementazione NumPy indipendente della ricerca e del feedback del blocco."""
    cap = 1 << (BITS[tag] - 1)
    center = min(127, np.searchsorted(table[:128], np.abs(w).max() / float(cap)))
    start = max(0, center - (12, 6, 3, 2)[tag])
    end = min(128, center + (5, 4, 4, 3)[tag] + 1)
    indices = np.r_[start:end, 128+start:128+end]
    assert scale_index in indices
    options = table[indices, None]
    candidate = np.clip(np.rint(w * np.reciprocal(options)), -cap, cap-1)
    losses = np.sum((candidate * options - w)**2 * d, axis=1)
    np.testing.assert_allclose(losses[indices == scale_index][0], losses.min(), rtol=2e-6)
    scale = table[scale_index]
    x = w.copy()
    codes = np.empty(64, dtype=np.float32)
    for k in range(64):
        codes[k] = min(cap - 1, max(-cap, np.rint(x[k] * np.reciprocal(scale))))
        if triangle is not None:
            err = x[k] - codes[k] * scale
            x[k+1:] -= err * triangle[k, k+1:]
    return codes * scale


class EncodeTests(unittest.TestCase):
    def test_portable(self):
        source = Path(__file__).with_name("encode.cpp")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "portable.so"
            subprocess.run(["g++", "-std=c++17", "-DLINEAR_PORTABLE", "-O2",
                            "-fPIC", "-shared", str(source), "-o", str(path)], check=True)
            with patch.object(enc, "_native", enc._load(path)):
                self.test_roundtrip()
                self.test_signed_limits_and_ties()

    def test_roundtrip(self):
        rng = np.random.default_rng(42)
        m, n = 23, 512
        w = rng.standard_normal((m, n), dtype=np.float32)
        d = rng.uniform(.25, 3., n).astype("f")
        table = lut()
        labels = rng.integers(0, 4, (m, n//64), dtype="u1")
        tri = np.tile(np.eye(64, dtype="f"), (n//64, 1, 1))
        tri[:, np.arange(63), np.arange(1, 64)] = .125
        for u in (None, tri):
            arrays = enc.encode(w, table, d, u, labels, 3)
            q, offsets, tags, scales = arrays
            for got, single in zip(arrays, enc.encode(w, table, d, u, labels, 1)):
                np.testing.assert_array_equal(got, single)
            lengths = (8 * BITS[labels]).sum(axis=1)
            np.testing.assert_array_equal(offsets, np.r_[0, np.cumsum(lengths)])
            self.assertEqual(len(q), lengths.sum())
            for i in range(4):
                np.testing.assert_array_equal((tags >> (2*i)) & 3, labels[:, i::4])
            dense = Packed(*arrays, table, 2).dense()
            expected = np.empty_like(dense)
            for i, j in np.ndindex(labels.shape):
                sl = slice(j*64, j*64+64)
                tag = labels[i, j]
                expected[i, sl] = checked_block(w[i, sl], d[sl], tag, table[tag],
                                               scales[i, j], None if u is None else u[j])
            np.testing.assert_array_equal(dense, expected)

    def test_signed_limits_and_ties(self):
        table = np.ones((4, 256), "f")
        table[:, 128:] *= -1
        d = np.ones(256, "f")
        labels = np.tile(np.arange(4, dtype="u1"), (3, 1))
        # Il codice più grande in valore assoluto è rappresentabile su un solo lato.
        w = np.zeros((3, 256), "f")
        cap = 1 << (BITS - 1)
        w[0, ::64] = -cap
        w[1, ::64] = cap
        w[:, 1::64] = 0.5
        w[:, 2::64] = 1.5
        data = enc.encode(w, table, d, None, labels, 1)
        self.assertTrue((data[3][0] < 128).all())
        self.assertTrue((data[3][1] >= 128).all())
        np.testing.assert_array_equal(Packed(*data, table, 1).dense(), np.rint(w))

    def test_invalid_args(self):
        valid = [np.zeros((2, 256), "f"), lut(), np.ones(256, "f"), None,
                 np.zeros((2, 4), "u1"), 1]
        cases = [(0, np.ones((1, 64), "f")), (0, valid[0][:, ::-1]),
                 (0, np.full((2, 256), np.nan, "f")), (0, valid[0].astype("d")),
                 (1, np.zeros((4, 256), "f")), (1, valid[1][:, ::-1].copy()),
                 (2, -valid[2]), (3, np.ones((4, 64, 32), "f")),
                 (4, np.full((2, 4), 4, "u1")), (4, np.zeros((2, 3), "u1")),
                 (5, 0), (5, 1.5)]
        for idx, arg in cases:
            args = valid.copy()
            args[idx] = arg
            with self.subTest(index=idx), self.assertRaises((TypeError, ValueError)):
                enc.encode(*args)


if __name__ == "__main__":
    path = os.environ.get("OQ6_TEST_ENCODER")
    if path:
        with patch.object(enc, "_native", enc._load(path)):
            unittest.main()
    else:
        unittest.main()
