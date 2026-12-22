"""Small full pipeline with real kernels, temporary model tree and cache recovery."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from campaign import cli, execute, perform, physical, prior, verdict
from engine7 import open_net
from measure7 import interval, load_variant
from storage7 import discover, inventory, record, sha
from test_engine7 import make_fixture

class Campaign(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        make_fixture(self.root)
        self.paths={k:str(self.root/f) for k,f in [('A','A.oq6'),('BF','bf'),('D','D.oq5')]}
        rng=np.random.default_rng(42)
        self.panels={k:rng.integers(0,128,shape,dtype='i4') for k,shape in
                     [('calibration',(6,8)),('history',(3,12)),('confirmation',(4,12)),('speed',(2,8))]}
        self.meta={k:{'sha256':hashlib.sha256(v.tobytes()).hexdigest()} for k,v in self.panels.items()}
        self.cfg=dict(cpus=physical(1),threads=1,batch=2,chunk=128,pairs=4,steps=2,method='svd',materialize=True)
    def test_controlled_run(self):
        run=self.root/'output'
        before={p:sha(p) for p in inventory(self.root)}
        args=(run,7,self.paths,self.panels,self.meta,self.cfg,{})
        r=perform(*args,fixture=True)
        self.assertEqual(r['verdict']['decision'],'SYNTHETIC_ONLY')
        self.assertEqual(r['paired']['pairs'],4)
        self.assertEqual(r['stages']['fit']['chosen']['svd'],7)
        self.assertEqual((run/'V70.oq6').stat().st_size,Path(self.paths['A']).stat().st_size)
        a=open_net(self.paths['A'],'A',1)
        v=open_net(run/'V70.oq6','A',1)
        for j in range(7):
            self.assertTrue(np.array_equal(a.layers[0][j].base.dense(),v.layers[0][j].base.dense()))
        self.assertTrue(all(sha(p)==s for p,s in before.items()))
        values={p:sha(p) for p in [run/'V70.oq6',run/'articles.csv',run/'pairs.csv']}
        # Simulate lost phase receipt after atomic archive rename and partially completed scores.
        (run/'fit.json').unlink()
        (run/'V70.json').unlink()
        (run/'batches/V70-confirmation-0002.npz').unlink()
        resumed=perform(*args,fixture=True)
        self.assertEqual(resumed['comparison'],r['comparison'])
        self.assertTrue(all(sha(p)==s for p,s in values.items()))
        self.cfg['method']='ridge'
        with self.assertRaisesRegex(ValueError,'Manifest'):perform(*args,fixture=True)
        self.cfg.update(method='svd',materialize=False,pairs=0)
        overlay=perform(self.root/'overlay',7,self.paths,self.panels,self.meta,self.cfg,{},fixture=True)
        self.assertEqual(r['comparison'],overlay['comparison'])
        self.assertFalse((self.root/'overlay'/'V70.oq6').exists())

    def test_partial_speed_and_retry(self):
        run=self.root/'retry'
        args=(run,7,self.paths,self.panels,self.meta,self.cfg,{})
        def partial(d,stage,settings):
            if stage=='timing':raise OSError('timing offline')
            return execute(d,stage,settings)
        with patch('campaign.execute',side_effect=partial),patch('campaign.traceback.print_exc'):
            r=perform(*args,fixture=True)
        self.assertIn('timing',r['issues'])
        self.assertIsNone(r['paired'])
        self.assertIn('V70',r['comparison']['confirmation'])
        full=perform(*args,fixture=True)
        self.assertTrue(full['paired'])
        self.assertFalse(full['issues'])
        self.assertEqual(full['comparison'],r['comparison'])

    def test_strict_preflight(self):
        out=self.root/'private/origami-v70/svd'
        argv=['campaign.py',str(self.root),'--preflight','--require-confirmation','--sizes','32']
        with patch('sys.argv',argv),patch('campaign.discover',return_value=self.paths), \
                patch('campaign.resolve_ids') as ids,patch('campaign.traceback.print_exc'), \
                patch('campaign.perform',side_effect=AssertionError):
            ids.return_value=({'history':self.panels['history']},self.meta)
            self.assertEqual(cli(),2)
            self.assertIn('confirmation',record(out/'preflight.json')['plan']['32']['reason'])
            ids.return_value=(self.panels,self.meta)
            self.assertEqual(cli(),0)
            self.assertEqual(record(out/'preflight.json')['plan']['32']['status'],'READY')
            self.assertFalse((out/'32').exists())

    def test_discovery_ambiguity_and_report(self):
        with patch('storage7.match',return_value=True),patch('storage7.check_metadata'),patch('storage7.MODELS') as models:
            models[7].bf16_bytes=1
            self.assertEqual(discover(inventory(self.root),7,{}),self.paths)
            other=self.root/'new-A.oq6'
            other.write_bytes(Path(self.paths['A']).read_bytes())
            with self.assertRaisesRegex(ValueError,'--inputs'):discover(inventory(self.root),7,{})
        (self.root/'RAPPORTO.md').write_text('| 7B | BF16 | 42 | 16 | history | 1 | 2.71 |')
        self.assertEqual(prior(self.root)['7']['history']['BF']['ppl'],2.71)
    def test_intervals(self):
        self.assertAlmostEqual(interval(np.full(4,np.log1p(.012)))['estimate'],1.2)
        self.assertEqual(interval(np.ones(8),True)['lo'],1.)
        s={'materialized':True,'archive_bytes':40}
        c={'confirmation':{'V70':{'delta_pct':dict(lo=.2,hi=.8)}}}
        d=verdict(32,100,s,c,{'ratio_ci':dict(lo=1.,hi=2.)},{},False)
        self.assertEqual(d['decision'],'MEETS_REPLAY_THRESHOLDS')
        c['confirmation']['V70']['delta_pct']=dict(lo=.2,hi=1.2)
        self.assertEqual(verdict(32,100,s,c,{'ratio_ci':dict(lo=1.,hi=2.)},{},False)['decision'],'INCONCLUSIVE')
