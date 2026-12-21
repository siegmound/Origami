"""Test indipendenti dai pesi e dalle librerie native."""
import contextlib
import csv
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

if __package__:
    from . import speed
else:
    import speed


class Tiny:
    def __init__(self):
        self.head = self
        self.prefills = 0

    def new_kv(self, length):
        self.prefills += 1
        return np.full(length, -1)

    def step(self, token, pos, kv):
        kv[pos] = token
        if np.any(kv[:pos + 1] < 0):
            raise RuntimeError('Slot KV non inizializzato')
        return np.eye(7)[kv[:pos + 1].sum() % 7]

    def dense(self, indices):
        return np.eye(7)[indices]

    def hidden(self, ids):
        return np.eye(7)[ids[0].cumsum() % 7]


class TestSpeed(unittest.TestCase):
    def run_series(self, faults, names=('D', 'v6'), pairs=6):
        models = {n: Tiny() for n in names}
        sink = io.StringIO()
        with patch.object(speed, 'faults', side_effect=faults), \
             patch.object(speed.time, 'perf_counter_ns', side_effect=range(0, 10**12, 10**9)), \
             contextlib.redirect_stdout(io.StringIO()):
            rows = speed.measure(models, [[1, 2], [3, 5]], 4, pairs, 1, 1, sink)
        self.assertTrue(all(m.prefills == 2 for m in models.values()))
        self.assertEqual(len(rows), len(list(csv.DictReader(io.StringIO(sink.getvalue())))))
        return rows

    def test_paired(self):
        rows = self.run_series([0] * 24)
        self.assertEqual([x['variant'] for x in rows[::2]], ['D','v6','v6','D','D','v6'])
        self.assertEqual([x['prompt'] for x in rows[::2]], [0,1,0,1,0,1])
        for r in rows:
            self.assertNotIn('ids', r)
            self.assertEqual(r['tokens_s'], 4)
            if r['variant'] == 'v6':
                r['tokens_s'] = 3
        data = speed.summarize(rows)
        self.assertEqual(data['checked_repetitions'], 8)
        self.assertEqual(data['paired_ratio']['median'], .75)
        self.assertEqual(data['change_pct'], -25)
        with self.assertRaises(ValueError):
            speed.summarize(rows[:-1])

    def test_fault_excludes_both(self):
        rows = self.run_series([0, 0, 0, 1] + [1] * 8, pairs=2)
        self.assertEqual([r['used'] for r in rows], [False,False,True,True,True,True])
        self.assertEqual(speed.summarize(rows)['pairs'], 2)
        with self.assertRaises(RuntimeError):
            self.run_series(list(range(8)), pairs=1)

    def test_single(self):
        d = speed.summarize(self.run_series([0] * 12, ('v6',)))
        self.assertEqual(d['tokens_s']['v6']['median'], 4)
        self.assertNotIn('change_pct', d)

    def test_changed_ids_rejected(self):
        with patch.object(speed, 'decode', side_effect=lambda *a, **k: [object()]):
            with self.assertRaises(RuntimeError):
                self.run_series([0] * 12, ('v6',))

    def test_cli(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            (folder/'data').mkdir()
            (folder/'data'/'calibration.json').write_text('["a", "b"]')
            def encode(text, add_special_tokens):
                return SimpleNamespace(ids=[1 + int(text == 'b')] * 24)
            ref = SimpleNamespace(BASE=folder, TOKEN=SimpleNamespace(encode=encode),
                                  VOC=7, Net=lambda variant: Tiny())
            runtime = SimpleNamespace(open_model=lambda path: Tiny())
            args = ['speed.py', 'sample.oq6', '--out', str(folder)]
            with patch.dict(sys.modules, qwen=ref, runtime6=runtime), \
                 patch.dict(os.environ), patch.object(speed, 'faults', return_value=0), \
                 contextlib.redirect_stdout(io.StringIO()):
                with patch.object(sys, 'argv', args + ['--check-only']):
                    speed.main()
                with patch.object(sys, 'argv', args):
                    speed.main()
            self.assertTrue(json.loads((folder/'kv.json').read_text())['passed'])
            d = json.loads((folder/'speed.json').read_text())
            self.assertEqual(d['pairs'], 6)
            self.assertEqual(d['env']['QTHREADS'], '6')
            self.assertEqual(len((folder/'speed.csv').read_text().splitlines()), 13)

    def test_dense(self):
        prompt = [4, 3, 6, 2, 1]
        net = Tiny()
        result = speed.check_logits(net, prompt, 7, chunk=3)
        self.assertTrue(result['passed'])
        self.assertEqual(result['top_match'], len(prompt))
        net.dense = lambda idx: np.eye(7)[idx] * 1.1
        self.assertFalse(speed.check_logits(net, prompt, 7, chunk=3)['passed'])


if __name__ == '__main__':
    unittest.main()
