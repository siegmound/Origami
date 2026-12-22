"""Small, offline checks independent of model files or native kernels."""
import json
from types import SimpleNamespace
import unittest

import numpy as np

from refit7 import fit_projection


class Rows:
    def __init__(self, value):
        self.data = value
        self.largest_read = 0

    def dense(self, sl):
        rows = self.data[sl]
        self.largest_read = max(self.largest_read, len(rows))
        return rows


def example(t=18, m=37, n=23):
    rng = np.random.default_rng(42)
    f = lambda *shape: rng.standard_normal(shape, dtype="f")
    p = rng.permutation(n)
    bf = Rows(f(m, n))
    core = Rows(bf.data[:, p] + f(m, n) * .1)
    a = SimpleNamespace(order=p, base=core,
                        left=f(m, 4).astype("e").astype("f"),
                        right=f(4, n).astype("e").astype("f"))
    return a, bf, f(t, n)


class Refit(unittest.TestCase):
    def test_svd_optimal_loss_and_layout(self):
        for t, m in ((18, 37), (25, 16)):
            a, bf, x = example(t=t, m=m)
            z = x[:, a.order]
            e = bf.data[:, a.order] - a.base.data
            target = z @ e.T
            s = np.linalg.svd(target.astype("d"), compute_uv=False)
            best = np.dot(s[4:], s[4:]) / target.size
            old = (a.left.copy(), a.right.copy())
            l, r, stats = fit_projection(a, bf, x, chunk=7)
            json.dumps(stats, allow_nan=False)
            self.assertEqual(stats["chosen"], "svd")
            self.assertEqual(stats["rank"], 4)
            self.assertIsNone(stats["new_val_mse"])
            self.assertLessEqual(max(bf.largest_read, a.base.largest_read), 7)
            self.assertEqual(l.nbytes + r.nbytes, 8 * (m + x.shape[1]))
            for value in (l, r):
                self.assertEqual(value.dtype.str, "<f2")
                self.assertTrue(value.flags.c_contiguous)
            actual = np.mean((target - (z @ r.astype("f").T) @ l.astype("f").T)**2)
            np.testing.assert_allclose(actual, best, rtol=2e-5)
            np.testing.assert_allclose(stats["new_mse"], actual, rtol=2e-5)
            np.testing.assert_array_equal(a.left, old[0])
            np.testing.assert_array_equal(a.right, old[1])

    def test_selection_does_not_refit(self):
        a, bf, x = example(t=30)
        l, r, stats = fit_projection(a, bf, x, "select", 5)
        self.assertEqual((stats["n_fit"], stats["n_val"]), (20, 10))
        self.assertLessEqual(stats["new_val_mse"], stats["old_val_mse"])
        z = x[20:, a.order]
        target = z @ (bf.data[:, a.order] - a.base.data).T
        losses = {}
        for name in ("old", "ridge", "svd"):
            if name == "old":
                l0, r0 = a.left, a.right
            else:
                l0, r0, _ = fit_projection(a, bf, x[:20], name, 5)
            losses[name] = np.mean((target - (z @ r0.astype("f").T) @ l0.astype("f").T)**2)
            if name == stats["chosen"]:
                np.testing.assert_array_equal(l, l0)
                np.testing.assert_array_equal(r, r0)
        self.assertEqual(stats["chosen"], min(losses, key=losses.get))

    def test_ridge_uses_original_right(self):
        a, bf, x = example()
        a.order = None
        l, r, stats = fit_projection(a, bf, x, "ridge")
        self.assertEqual(stats["chosen"], "ridge")
        np.testing.assert_array_equal(r, a.right)
        h = (x @ a.right.T).astype("d")
        y = x @ (bf.data - a.base.data).T
        lam = .1 * np.trace(h.T @ h) / 4
        expected = np.linalg.solve(h.T @ h + lam * np.eye(4),
                                   h.T @ y + lam * a.left.astype("d").T)
        np.testing.assert_allclose(l, expected.T, rtol=.001, atol=1e-6)

    def test_degenerate_calibration(self):
        a, bf, x = example()
        x.fill(0)
        for method in ("svd", "ridge", "select"):
            l, r, stats = fit_projection(a, bf, x, method)
            self.assertEqual(stats["chosen"], "old")
            self.assertTrue(stats["fallback"])
            self.assertEqual(stats["old_mse"], 0.)
            np.testing.assert_array_equal(l, a.left)
            np.testing.assert_array_equal(r, a.right)
            json.dumps(stats, allow_nan=False)
        x[:, :2] = np.arange(len(x))[:, None] + np.array([3, 5])
        l, r, stats = fit_projection(a, bf, x)
        self.assertEqual(stats["rank"], 2)
        self.assertFalse(l[:, 2:].any())
        self.assertFalse(r[2:].any())

    def test_invalid_data(self):
        a, bf, x = example()
        for bad in (x[:0], x.ravel(), x.astype("i"), x[:, :-1], x * np.nan):
            with self.assertRaises(ValueError):
                fit_projection(a, bf, bad)
        with self.assertRaises(ValueError):
            fit_projection(a, bf, x, "oops")
        with self.assertRaises(ValueError):
            fit_projection(a, bf, x, chunk=0)
        with self.assertRaises(ValueError):
            fit_projection(a, bf, x[:2], "select")
        a.order[:] = 0
        with self.assertRaises(ValueError):
            fit_projection(a, bf, x)
        a.order = None
        bf.data[0, 0] = np.inf
        with self.assertRaises(ValueError):
            fit_projection(a, bf, x)


if __name__ == "__main__":
    unittest.main()
