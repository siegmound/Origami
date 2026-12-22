"""Small offline fixtures for FAIR input discovery. No corpus required."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import panels7 as p


class Tokenizer:
    def get_vocab_size(self):
        return 100000

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return type('Tokens', (), {'ids': list(range(int(text), int(text)+160))})


def ids(n, m, start):
    return np.arange(start, start + n*m, dtype='<i4').reshape(n, m)


class Panels(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cal = ids(6, 128, 10)
        self.hist = ids(58, 65, 5000)
        self.conf = ids(128, 65, 15000)

    def load(self, override=None):
        return p.load_panels(list(self.root.iterdir()), Tokenizer(), override)

    def test_explicit_and_confirmation_only(self):
        np.save(self.root/'confirm.npy', self.conf)
        path = self.root/'override.npz'
        np.savez(path, calibration=self.cal, confirmation=self.conf+1, reserve=self.conf)
        a, meta = self.load(path)
        self.assertEqual(set(a), {'calibration', 'confirmation'})
        np.testing.assert_array_equal(a['confirmation'], self.conf+1)
        self.assertEqual(meta['confirmation']['verification'], 'explicit_ids')
        json.dumps(meta, allow_nan=False)

    def test_history_pin_and_no_reserve(self):
        np.savez(self.root/'panels.npz', history=self.hist, calibration=self.cal,
                 reserve=np.array([object()]))
        (self.root/'reserve-confirmation.json').write_text('must not open')
        with self.assertRaisesRegex(ValueError, 'differs'):
            self.load()
        with patch.object(p, 'HISTORY_SHA', p._digest(self.hist)):
            a, meta = self.load()
            self.assertEqual(set(a), {'calibration', 'history'})
            self.assertEqual(meta['history']['sha256'], p.HISTORY_SHA)
            self.assertEqual(a['history'].dtype, np.dtype('<i4'))

    def test_nested_manifest_with_named_arrays(self):
        np.save(self.root/'calib_ids.npy', self.cal.astype('i8'))
        np.save(self.root/'confirm_ids.npy', self.conf)
        path = self.root/'panels.json'
        path.write_text(json.dumps({'panels': {'confirmation': {
            'ids': self.conf.tolist(), 'ids_sha256': p._digest(self.conf)}}}))
        arrays, meta = self.load()
        self.assertIn('manifest', meta['confirmation']['verification'])
        np.testing.assert_array_equal(arrays['calibration'], self.cal)
        path.write_text(json.dumps({'confirmation': {'ids_sha256': '0'*64}}))
        with self.assertRaisesRegex(ValueError, 'digest'):
            self.load()

    def test_text_validation_split_and_named_npz(self):
        (self.root/'calibration.json').write_text(json.dumps([str(i*150) for i in range(8)]))
        np.savez(self.root/'confirmation.npz', token_ids=self.conf)
        arrays, _ = self.load()
        self.assertEqual(arrays['calibration'].shape, (6, 128))
        self.assertEqual(arrays['calibration'][0, 0], 300)
        self.assertEqual(arrays['speed'].shape, (2, 24))
        self.assertEqual(arrays['speed'][1, 0], 150)

    def test_no_blind_guess(self):
        np.save(self.root/'calibration.npy', self.cal)
        np.save(self.root/'ids.npy', self.conf)
        np.save(self.root/'reserve.npy', self.conf)
        with self.assertRaisesRegex(ValueError, 'Need'):
            self.load()

    def test_digest_identifies_cached_ids(self):
        np.save(self.root/'calibration.npy', self.cal)
        np.savez(self.root/'BF-confirmation.npz', ids=self.conf.astype('i8'))
        path=self.root/'panels.json'
        path.write_text(json.dumps({'confirmation': {'sha256': p._digest(self.conf)}}))
        arrays, meta = self.load()
        self.assertIn('manifest', meta['confirmation']['verification'])
        np.testing.assert_array_equal(arrays['confirmation'], self.conf)
        path.write_text(json.dumps({'confirmation': {'sha256': '0'*64}}))
        with self.assertRaisesRegex(ValueError,'Need'):
            self.load()

    def test_digest_identifies_history_and_record_ids(self):
        np.save(self.root/'ids.npy', self.hist.astype('i8'))
        np.save(self.root/'cal.npy', self.cal)
        records = [{'ids': row} for row in self.conf.tolist()]
        (self.root/'panels.json').write_text(json.dumps({
            'history': ['a'*64]*58, 'confirmation': records}))
        with patch.object(p, 'HISTORY_SHA', p._digest(self.hist)):
            arr, _ = self.load()
        np.testing.assert_array_equal(arr['history'], self.hist)
        np.testing.assert_array_equal(arr['confirmation'], self.conf)

    def test_invalid_inputs(self):
        np.save(self.root/'calibration.npy', self.cal)
        for value in (self.conf.astype('f'), self.conf[:127], -self.conf,
                      self.conf+100000, self.conf.astype('u8')+2**32):
            np.save(self.root/'confirmation.npy', value)
            with self.assertRaisesRegex(ValueError, 'Invalid'):
                self.load()

    def test_duplicates_and_ambiguity(self):
        np.save(self.root/'calibration.npy', self.cal)
        for replacement in (self.conf[1], self.cal[0][:65]):
            conf = self.conf.copy()
            conf[0] = replacement
            np.save(self.root/'confirm.npy', conf)
            with self.assertRaisesRegex(ValueError, 'prefix'):
                self.load()
        np.savez(self.root/'panels.npz', confirmation=self.conf)
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            self.load()

    def test_parquet_unverified_ignored(self):
        (self.root/'validation.parquet').write_bytes(b'unknown data')
        (self.root/'test.parquet').write_bytes(b'unknown data')
        with patch.object(p, '_articles', side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, 'Need'):
                self.load()

    def test_official_selection_order(self):
        records = [(str(i), str(i+10000)) for i in range(58)]
        articles = p._history(records)
        self.assertEqual(list(articles)[:3], ['1', '5', '9'])
        self.assertEqual(len(articles), 58)
        expected = np.array([Tokenizer().encode(s, False).ids[:65]
                             for s in articles.values()], dtype='<i4')
        inputs = {'test': b'test', 'validation': b'validation'}
        digests = {name: hashlib.sha256(raw).hexdigest() for name, raw in inputs.items()}
        for name, raw in inputs.items():
            (self.root/(name+'-00000-of-00001.parquet')).write_bytes(raw)
        def docs(path):
            return records if path.name.startswith('test') else [(str(i), str(i)) for i in range(8)]
        with patch.object(p, 'PARQUET', digests), patch.object(p, '_articles', docs), \
                patch.object(p, 'HISTORY_SHA', p._digest(expected)):
            arrays, metadata = self.load()
            np.testing.assert_array_equal(arrays['history'], expected)
            self.assertEqual(metadata['calibration']['verification'], 'wikitext_parquet_sha256')


if __name__ == '__main__':
    unittest.main()
