"""Synthetic tests only. A host shim checks the CUDA ABI, never hardware speed."""
import ctypes
import os
from pathlib import Path
import tempfile
import subprocess
import unittest
from unittest.mock import patch
import numpy as np
from backend import CPU,CUDA,selfcheck
from diagnostics import (Local, FAMILIES, forward, paired, run_batch,
                         compare_scores, rounded)
from engine7 import open_net
from evaluate import score_head
from inputs import diagnostic, fresh, read_old, validate
from experiment import backend_run,compare,read_batch
from driver import setup
from campaign import perform,physical
from storage7 import record,sha
from test_engine7 import make_fixture


class Diagnostics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        make_fixture(cls.root)
        cls.src = cls.root/'v7'
        cls.files = {k:str(cls.root/f) for k,f in [('A','A.oq6'),('BF','bf'),('D','D.oq5')]}
        rng = np.random.default_rng(591)
        cls.panels = {k:rng.integers(0,128,shape,dtype='i4') for k,shape in
                      [('calibration',(6,16)),('history',(3,12)),('confirmation',(4,12)),('speed',(2,24))]}
        cls.ids = rng.integers(0,128,(3,65),dtype='i4')
        cls.path = cls.root/'outside.npy'
        np.save(cls.path,cls.ids)
        from inputs import digest
        meta = {k:dict(sha256=digest(v)) for k,v in cls.panels.items()}
        cfg = dict(cpus=physical(1),threads=1,batch=2,chunk=128,pairs=0,steps=2,method='svd',materialize=True)
        perform(cls.src,32,cls.files,cls.panels,meta,cfg,{},fixture=True)
        paths,_,cls.old,_,_ = read_old(cls.src,32,fixture=True)
        cls.models = {k:open_net(p,'A' if k=='V70' else k,1) for k,p in paths.items()}

    def test_exact_frozen_prefill_and_heads(self):
        for name,net in self.models.items():
            n,t,l,s = run_batch(self.models,name,self.ids,CPU())
            h = net.hidden(self.ids[:,:-1])
            ref,top = score_head(h,net.head,self.ids[:,1:],net.vocab)
            np.testing.assert_array_equal(n,ref)
            np.testing.assert_array_equal(t,top)
            np.testing.assert_allclose(l,(h@net.head.dense().T)[:8],atol=2e-6)
            self.assertEqual(s['products'],8)

    def test_rank_removal_and_no_mutation(self):
        net = self.models['A']
        orig = net.hidden(self.ids[:,:-1])
        h,_ = forward(self.models,'R0',self.ids,CPU())
        import copy
        z = [copy.copy(q) for q in net.layers[0][:7]]
        for w in z:
            w.left = None
        ref = copy.copy(net)
        ref.layers = [tuple(z)+net.layers[0][7:]]
        np.testing.assert_array_equal(h,ref.hidden(self.ids[:,:-1]))
        np.testing.assert_array_equal(orig,net.hidden(self.ids[:,:-1]))
        self.assertGreater(float(abs(orig-h).max()),0)

    def test_every_family_against_independent_replacement(self):
        import copy
        for i,k in enumerate(FAMILIES):
            net = copy.copy(self.models['A'])
            bf = self.models['BF']
            if i<7:
                row = list(net.layers[0])
                row[i] = bf.layers[0][i]
                net.layers = [tuple(row)]
            else:
                setattr(net,k,getattr(bf,k))
            h,head = forward(self.models,'restore_'+k,self.ids,CPU())
            np.testing.assert_array_equal(h,net.hidden(self.ids[:,:-1]))
            self.assertIs(head,net.head)

    def test_boundary_and_local_errors(self):
        dev = CPU()
        bank = {}
        local = Local(self.models,dev,1)
        _,_,_,s = run_batch(self.models,'BF',self.ids,dev,bank,local)
        self.assertEqual(len(local.rows),7)
        self.assertEqual(set(bank),{0,1})
        self.assertTrue(all(v['difference_sq']==0 for v in s['layer_rows']))
        bf,a = self.models['BF'],self.models['A']
        h = bf._norm(bank[1],bf.final)
        np.testing.assert_array_equal(h,bf.hidden(self.ids[:,:-1]))
        x = rounded(bf._norm(bank[0],bf.layers[0][-2]))
        ref = x @ bf.layers[0][0].dense().T
        err = a.layers[0][0].mm(x)-ref
        self.assertAlmostEqual(local.rows[0]['A'],(err.astype('d')**2).mean(),places=9)
        _,_,_,s = run_batch(self.models,'A',self.ids,dev,bank)
        self.assertGreater(s['layer_rows'][1]['difference_sq'],0)

    def test_holdout_integrity(self):
        with self.assertRaises(ValueError):
            validate(self.ids,[self.ids],128)
        with self.assertRaises(ValueError):
            validate(self.ids.astype('f'),[],128)
        with self.assertRaises(ValueError):
            diagnostic(self.root,{},self.panels,128,self.root/'reserve.npy')
        _,meta = diagnostic(self.root,{},self.panels,128)
        self.assertEqual(meta['mode'],'pilot_only')
        with self.assertRaises(ValueError):
            read_old(self.src,32)
        with self.assertRaises(ValueError):
            read_old(self.src,72,fixture=True)

    def test_new_validation_articles(self):
        from panels7 import _select
        docs = [(str(i),str(i)) for i in range(45)]
        exclude = set(int(t) for t,_ in _select(docs,8))
        class Tok:
            def encode(self,t,add_special_tokens):
                return type('Ids',(),dict(ids=[int(t)]*65))
        with patch('inputs._articles',return_value=docs):
            a = fresh(None,Tok(),{'history':np.array([[0]*65])})
        self.assertEqual(a.shape,(16,65))
        self.assertFalse(set(a[:,0]) & (exclude|{0}))

    def test_paired_sign_and_gate(self):
        n = np.full((3,4),2.)
        self.assertAlmostEqual(paired(n+np.log1p(.012),n)['delta_pct']['estimate'],1.2)
        a = dict(nll=n,ids=self.ids,top=n,logits=n)
        self.assertTrue(compare_scores(a,a)['check'])
        self.assertFalse(compare_scores(a,dict(a,logits=n+.1))['check'])
        with self.assertRaises(ValueError):
            compare_scores(a,dict(a,ids=self.ids[::-1]))

    def test_end_to_end_and_resume(self):
        out = self.root/'result'
        prev = {p:sha(p) for p in self.src.rglob('*') if p.is_file()}
        m = setup(self.root,self.src,out,32,physical(1),2,self.path,fixture=True)
        paths,panels,old,_,_ = read_old(self.src,32,fixture=True)
        panels['diagnostic'] = self.ids
        def run(name):
            # Second CPU pass intentionally exercises comparison plumbing only.
            return backend_run(out/name,CPU(),m,paths,panels,old,1,2)
        a = run('cpu')
        self.assertIn('improved',a['calibration'])
        self.assertGreater(a['factor_bytes'],0)
        self.assertIn('vs_BF_pct',a['results']['confirmation']['R0'])
        self.assertEqual(len(a['results']['diagnostic']),14)
        self.assertEqual(a['local']['count'],7)
        self.assertEqual(len(a['layers']),10)
        (out/'cpu/blocks/diagnostic/0000-A.npz').unlink()
        b = run('cpu')
        self.assertEqual(a['local'],b['local'])
        run('cuda')
        self.assertTrue(compare(out))
        self.assertEqual(len(record(out/'comparison.json')['frozen']),8)
        self.assertEqual(len(record(out/'comparison.json')['paired']),16)
        with self.assertRaisesRegex(ValueError,'Changed input'):
            setup(self.root,self.src,out,32,physical(1),3,self.path,fixture=True)
        with self.assertRaises(ValueError):
            read_batch(out/'cpu/blocks/diagnostic/0000-A.npz',self.ids[::-1],'A',128,8)
        self.assertTrue(all(sha(p)==v for p,v in prev.items()))

    def test_driver_status_cpu_and_missing_model(self):
        import driver
        import sys
        out = self.root/'started'
        src = self.root/'campaign'
        src.mkdir()
        (src/'32').symlink_to(self.src,target_is_directory=True)
        argv = ['driver.py',str(self.root),'--v70',str(src),'--out',str(out),
                '--holdout',str(self.path),'--threads','1','--gpu','off']
        def fake_setup(*args):
            return setup(*args,fixture=True)
        def fake_read(*args,**kwargs):
            kwargs['fixture'] = True
            return read_old(*args,**kwargs)
        before = os.sched_getaffinity(0)
        try:
            with patch('sys.argv',argv),patch('driver.setup',side_effect=fake_setup), \
                    patch('driver.read_old',side_effect=fake_read),patch('driver.traceback.print_exc'), \
                    patch('driver.launch',side_effect=lambda d,k,i,c:driver.child(d,k,i)):
                self.assertEqual(driver.main(),2)
                state = record(out/'status.json')
                self.assertEqual(state['32']['cpu'],'COMPLETE')
                self.assertEqual(state['32']['cuda'],'OFF')
                self.assertEqual(state['72']['cpu'],'BLOCKED')
                self.assertFalse((out/'32/cuda').exists())
        finally:
            os.sched_setaffinity(0,before)

    def test_pilot_uses_history_for_restorations(self):
        out = self.root/'pilot'
        m = setup(self.root,self.src,out,32,physical(1),4,None,fixture=True)
        paths,panels,old,_,_ = read_old(self.src,32,fixture=True)
        panels['diagnostic'] = panels['speed']
        r = backend_run(out/'cpu',CPU(),m,paths,panels,old,1,4)
        self.assertEqual(r['panel_mode'],'pilot_only')
        self.assertEqual(len(r['results']['diagnostic']),5)
        self.assertEqual(len(r['results']['history']),10)
        self.assertEqual(list(r['results']['confirmation']),['R0'])

    def test_cuda_host_abi_and_tiling(self):
        src = Path(__file__).with_name('mock_gpu.c')
        so = self.root/'mock.so'
        subprocess.run(['gcc','-fPIC','-shared','-O2',str(src),'-o',str(so)],check=True)
        mock = ctypes.CDLL(str(so))
        dev = CUDA(0,(mock,mock))
        self.addCleanup(dev.close)
        selfcheck(dev)
        dev.limit = 20000
        before = dev.counters['products']
        selfcheck(dev)
        self.assertGreater(dev.counters['products']-before,1)
        self.assertGreater(dev.counters['h2d'],0)
        self.assertGreater(dev.counters['d2h'],0)
        dev.limit = 400000
        x = self.ids[:2,:10]
        for label in ('BF','D','A','V70','R0','restore_k'):
            a = run_batch(self.models,label,x,dev)
            b = run_batch(self.models,label,x,CPU())
            np.testing.assert_allclose(a[0],b[0],atol=1.e-4)
            np.testing.assert_allclose(a[2],b[2],atol=1.e-4)
