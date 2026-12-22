"""Small, offline, single-layer check using real OQ6 and OQ5 native kernels."""
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np
from engine7 import EMBED, HEAD, NAMES, open_net


def _bf(x):
    v = x.astype('<f4').view('<u4')
    return ((v + 0x7fff + ((v >> 16) & 1)) >> 16).astype('<u2')


def _shard(path, rows):
    layout = {}
    offset = 0
    for name, value in rows:
        layout[name] = dict(dtype='BF16', shape=value.shape, data_offsets=[offset, offset+value.nbytes])
        offset += value.nbytes
    header = json.dumps(layout).encode()
    header += b' ' * (-len(header) % 8)
    with path.open('xb') as f:
        f.write(struct.pack('<Q', len(header)))
        f.write(header)
        for _, value in rows:
            f.write(value.tobytes())


def _d_file(path, cfg, arrays):
    info = dict(config=cfg, variant='D', size='toy', arrays={}, plan={})
    with path.open('xb') as f:
        for name, value in arrays.items():
            f.write(bytes(-f.tell() % 64))
            info['arrays'][name] = [f.tell(), value.dtype.str, value.shape, value.nbytes]
            f.write(value.tobytes())
        header = json.dumps(info).encode()
        f.write(header)
        f.write(struct.pack('<Q8s', len(header), b'ORIGAMI5'))


def make_fixture(root, kv_heads=1):
    """Emit root/{bf,A.oq6,D.oq5}. All tensors are generated, no corpus or model."""
    from runtime6 import Writer
    root = Path(root)
    folder = root / 'bf'
    folder.mkdir(parents=True)
    rng = np.random.default_rng(375)
    d, f, kv, vocab = 320*kv_heads, 384, 64*kv_heads, 128
    cfg = dict(model_type='qwen2', hidden_size=d, intermediate_size=f, vocab_size=vocab,
               num_hidden_layers=1, num_attention_heads=5*kv_heads, num_key_value_heads=kv_heads,
               rms_norm_eps=1e-5, rope_theta=1000000, tie_word_embeddings=False,
               use_sliding_window=False, torch_dtype='bfloat16')
    (folder / 'config.json').write_text(json.dumps(cfg))
    pre = 'model.layers.0.'
    dims = [(d, d), (kv, d), (kv, d), (d, d), (f, d), (f, d), (d, f)]
    mats = {EMBED:(vocab,d), HEAD:(vocab,d)}
    mats.update({pre + name + '.weight':shape for name, shape in zip(NAMES, dims)})
    vectors = {pre + k + '.bias':_bf(rng.normal(0,.01,m)) for k, (m,_) in zip(NAMES[:3], dims)}
    for k in ('model.norm', pre+'input_layernorm', pre+'post_attention_layernorm'):
        vectors[k+'.weight'] = _bf(rng.uniform(.9, 1.1, d))
    rows = list(vectors.items()) + [(name, _bf(rng.normal(0,.02,shape))) for name,shape in mats.items()]
    weights = {}
    for j in (0,1):
        part = f'model-{j+1:05d}-of-00002.safetensors'
        _shard(folder / part, rows[j::2])
        weights.update({k:part for k, _ in rows[j::2]})
    total_size = sum(x.nbytes for _, x in rows)
    (folder/'model.safetensors.index.json').write_text(json.dumps(
        dict(weight_map=weights, metadata=dict(total_size=total_size))))
    writer = Writer(root/'A.oq6', cfg, dict(rank=4, policy='test'))
    old = {'_tokenizer':np.frombuffer(b'{}',dtype='u1'), **vectors}
    for name, value in old.items():
        writer.add(name, value)
    for i, (name, (m,n)) in enumerate(mats.items()):
        prefix = name + '/'
        def rand(*shape):
            return rng.integers(0,256,shape,dtype='u1')
        groups = n // 64
        scales = rand(m, groups)
        gains = rng.uniform(.7,1.3,n).astype('<f2')
        common = dict(s=scales, gain=gains)
        if name not in (EMBED, HEAD):
            common.update(perm=rng.permutation(n).astype('<u2'),
                          left=rng.normal(0,.005,(m,4)).astype('<f2'),
                          right=rng.normal(0,.01,(4,n)).astype('<f2'))
        width = 4 + i%2
        signs = np.where(np.arange(256)<128, 1, -1).astype('f')
        for k, a in dict(q=rand(m,n*width//8), lut=signs * (.08/2**width), **common).items():
            old[prefix+k] = a
        grid = rand(m,groups) % 4
        tags = np.zeros((m,(groups+3)//4), dtype='u1')
        for j in range(groups):
            tags[:,j//4] |= grid[:,j] << (2*(j%4))
        offsets = np.r_[0, np.cumsum(np.array([24,32,48,64])[grid].sum(1))].astype('<u4')
        lut = np.stack([signs * (.08/2**b) for b in (3,4,6,8)])
        for k, a in dict(q=rand(int(offsets[-1])), offsets=offsets, tags=tags,
                         lut=lut, **common).items():
            writer.add(prefix+k, a)
    writer.finish()
    _d_file(root/'D.oq5', cfg, old)
    return cfg


class EngineTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = make_fixture(self.root)

    def test_batch_segmented_step(self):
        ids = np.array([[12,2,7,9,1,1,4,2],[127,0,3,7,12,16,5,8]])
        for kind,name in [('A','A.oq6'), ('BF','bf'), ('D','D.oq5')]:
            with self.subTest(kind=kind):
                model = open_net(self.root/name, kind, 1)
                self.assertEqual(model.cfg, self.cfg)
                hooks = {}
                def capture(i, label, z):
                    hooks[i,label] = z.shape
                y = model.hidden(ids,hook=capture)
                self.assertEqual(hooks, {(0,k):(16,384 if k=='down' else 320)
                                         for k in ('qkv','o','mlp','down')})
                self.assertEqual(y.dtype, np.float32)
                test_ids = ids[1]
                target = y[8:] @ model.head.dense().T
                full, parts, steps = [model.new_kv(8) for _ in range(3)]
                a = model.prefill(test_ids,full)
                b = np.concatenate([model.prefill(test_ids[i:j],parts,i) for i,j in [(0,3),(3,7),(7,8)]])
                logits = np.stack([model.step(token,pos,steps) for pos,token in enumerate(test_ids)])
                np.testing.assert_allclose(a, y[8:], atol=1e-5)
                np.testing.assert_allclose(a, b, atol=1e-5)
                np.testing.assert_allclose(target, logits, atol=1e-5)
                np.testing.assert_allclose(full, parts, atol=1e-5)
                np.testing.assert_allclose(full, steps, atol=1e-5)
                with self.assertRaises(ValueError):
                    model.step(0, 8, steps)
                with self.assertRaises(ValueError):
                    model.hidden(np.array([[128]]))

    def test_rank_coordinates(self):
        net = open_net(self.root/'A.oq6', 'A', 1)
        p = net.layers[0][6]
        x = np.random.default_rng(177).normal(size=(3,384)).astype('f')
        expected = x[:,p.order] @ (p.base.dense() + p.left @ p.right).T
        np.testing.assert_allclose(p.mm(x), expected, atol=2e-6)
        np.testing.assert_allclose(p.mv(x[0]), expected[0], atol=2e-6)
        self.assertEqual(p.base.packed.tags.shape, (320,2))
        p.left = np.zeros_like(p.left)
        np.testing.assert_allclose(p.mm(x), x[:,p.order] @ p.base.dense().T, atol=2e-6)

    def test_two_kv_groups_against_independent_fp64(self):
        # Repeat K/V per query head, explicitly mask each prefix, use FP64.
        # This catches a shared wrong epsilon, grouping or RoPE in step and batch.
        root = self.root / 'two'
        make_fixture(root, kv_heads=2)
        net = open_net(root/'bf', 'BF', 1)
        ids = np.array([4,3,7,5,0,9,10,1,6])
        t = len(ids)
        x = net.embed.dense(ids).astype('d')
        q,k,v,o,g,u,down,bq,bk,bv,n1,n2 = net.layers[0]
        def norm(rows, w):
            return rows / np.sqrt((rows**2).mean(axis=-1, keepdims=True) + 1e-5) * w
        z = norm(x,n1)
        phase = np.arange(t)[:,None,None] * 1e6 ** (-np.arange(32)/32.)
        def rot(w,b):
            y = (z @ w.dense().T + b).reshape(t,-1,64)
            a = (y[:,:,:32] + 1j*y[:,:,32:]) * np.exp(1j*phase)
            return np.concatenate([a.real,a.imag],axis=-1)
        Q = rot(q,bq)
        K = rot(k,bk).repeat(5,axis=1)
        V = (z @ v.dense().T + bv).reshape(t,2,64).repeat(5,axis=1)
        context = np.empty_like(Q)
        for i in range(t):
            scores = (Q[i]*K[:i+1]).sum(axis=-1)/8
            prob = np.exp(scores - scores.max(axis=0))
            context[i] = ((prob/prob.sum(axis=0))[:,:,None]*V[:i+1]).sum(axis=0)
        x += context.reshape(t,-1) @ o.dense().T
        z = norm(x,n2)
        gate = z @ g.dense().T
        x += (gate/(1+np.exp(-gate)) * (z @ u.dense().T)) @ down.dense().T
        expected = norm(x,net.final) @ net.head.dense().T
        kv = net.new_kv(t)
        hs = np.vstack([net.prefill(ids[:4],kv), net.prefill(ids[4:],kv,4)])
        incremental = np.stack([net.step(tok,i,kv) for i,tok in enumerate(ids)])
        np.testing.assert_allclose(hs @ net.head.dense().T, expected, atol=1e-5)
        np.testing.assert_allclose(incremental, expected, atol=1e-5)

    def test_bad_partial_tags(self):
        from runtime6 import read_index
        p = self.root/'A.oq6'
        pos = read_index(p)['arrays'][EMBED+'/tags'][0]
        with p.open('r+b') as f:
            f.seek(pos+1)
            f.write(b'\xff')
        with self.assertRaises(ValueError):
            open_net(p, 'A', 1)


if __name__ == '__main__':
    unittest.main()
