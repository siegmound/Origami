"""Small CPU-only checks of token alignment, statistics and scoring."""
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

if __package__:
    from . import evaluate as ev
else:
    import evaluate as ev


class OutputTests(unittest.TestCase):
    def test_streamed_normalization_and_ties(self):
        class Head:
            dense = np.eye(11, dtype=np.float32).__getitem__

        rng = np.random.default_rng(42)
        logits = rng.normal(0, 7, (18, 11)).astype("f")
        logits[0, [0, 4, 10]] = 810
        logits[1] -= 2000
        targets = rng.integers(0, 11, (3, 6))
        targets[0, :3] = [10, 4, 0]
        direct = np.logaddexp.reduce(logits.astype("d"), axis=1)
        direct -= logits[np.arange(18), targets.ravel()]
        for chunk in (1, 4, 11, 64):
            nll, top = ev.score_head(logits, Head(), targets, 11, chunk)
            np.testing.assert_array_equal(top.ravel(), logits.argmax(1))
            np.testing.assert_allclose(nll.ravel(), direct, atol=1e-6)

    def test_next_token_and_partial_batch(self):
        class Head:
            dense = np.eye(7, dtype="f").__getitem__

        class Net:
            head = Head()

            def hidden(self, ids, log):
                return np.eye(7, dtype="f")[(ids.ravel()+1) % 7]

        net = Net()
        ids = np.arange(5*65).reshape(5, 65) % 7
        nll, top = ev.predict(net, ids, 7, batch=2)
        np.testing.assert_array_equal(top, ids[:, 1:])
        np.testing.assert_allclose(nll, np.log(1 + 6 / np.e), atol=1e-6)

    def test_misaligned_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            y = np.arange(8).reshape(2, 4)
            for name, array in [("pred", y/3), ("top1", y), ("correct", y == y)]:
                np.savez(d / f"{name}.npz", BF=array, D=array)
            self.assertEqual(set(ev.references(d, y)), {"BF", "D"})
            with self.assertRaises(ValueError):
                ev.references(d, y[::-1])


class StatisticsTests(unittest.TestCase):
    def setUp(self):
        # Shared difficulty changes sharply between articles. Only paired
        # resampling within strata keeps each treatment contrast constant.
        y = np.ones((58, 64), dtype=np.int32)
        bf = np.random.default_rng(2).uniform(1, 8, y.shape)
        gap = np.repeat([.3, .2, .1], [16, 16, 26])[:, None]
        predictions = {"BF": (bf, y), "D": (bf + gap, y + 1), "v6": (bf + gap/5, y)}
        self.rows = ev.articles(predictions, y)

    def test_aggregate_and_csv_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "articles.csv"
            ev.write_csv(path, self.rows)
            with path.open(newline="") as stream:
                stats = ev.summarize(list(csv.DictReader(stream)), 200)
        self.assertEqual(stats, ev.summarize(self.rows, 200))
        row = next(r for r in stats if r["cohort"] == "all" and r["variant"] == "v6")
        self.assertEqual(row["correct"], 3712)
        self.assertEqual(row["agreement_bf_pct"], 100)
        self.assertEqual(row["better_than_d"], 58)
        for k in ("recovered_pct", "recovered_lo", "recovered_hi"):
            self.assertAlmostEqual(row[k], 80)
        weighted_gap = (16*.3 + 16*.2 + 26*.1) / 58
        for k in ("delta_ppl_pct", "delta_lo", "delta_hi"):
            self.assertAlmostEqual(row[k], 100*np.expm1(weighted_gap/5))
        self.assertAlmostEqual(row["vs_d_pct"], 100*np.expm1(-.8*weighted_gap))

    def test_undefined_ratios(self):
        e = np.ones(3)
        b = np.array([3, -1, 4])
        self.assertEqual(ev.recovered(1, 0, e, b), (None, None, None))
        self.assertEqual(ev.recovered(1, 2, e, b), (50., None, None))

    def test_article_validation(self):
        with self.assertRaises(ValueError):
            ev.summarize(self.rows[:-1], 100)
        with self.assertRaises(ValueError):
            ev.summarize(self.rows + self.rows[:1], 100)


if __name__ == "__main__":
    unittest.main()
