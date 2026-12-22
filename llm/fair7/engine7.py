"""Read-only Qwen2.5 Base inference for the rank-four experiment.

Same FP32 operations as base/v5/src/qwen.py, with dimensions, GQA and RMS
epsilon bound per instance. Dense prompt evaluation, native fused decoding.
"""
import ctypes as ct
from functools import lru_cache
import json
import math
from pathlib import Path
import struct
import sys

import numpy as np


NAMES = tuple('self_attn.' + c + '_proj' for c in ('q', 'k', 'v', 'o')) + (
    'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj')
EMBED, HEAD = 'model.embed_tokens.weight', 'lm_head.weight'


def _check(ok, what):
    if not ok:
        raise ValueError(f'Invalid Qwen2.5 data: {what}')


def _fp(bf16):
    x = bf16.astype('<u4')
    x <<= 16
    return x.view('<f4')


def _safetensors(folder):
    config = json.loads((folder / 'config.json').read_text())
    index = folder / 'model.safetensors.index.json'
    if index.is_file():
        weights = json.loads(index.read_text())['weight_map']
        parts = sorted(set(weights.values()))
    else:
        weights = None
        parts = sorted(p.name for p in folder.glob('model*.safetensors'))
    _check(parts, 'missing local safetensors')
    tensors = {}
    for part in parts:
        _check(Path(part).name == part and part.endswith('.safetensors'), part)
        path = folder / part
        with path.open('rb') as stream:
            length, = struct.unpack('<Q', stream.read(8))
            _check(2 <= length <= min(100_000_000, path.stat().st_size - 8), part)
            header = json.loads(stream.read(length))
        header.pop('__metadata__', None)
        data = np.memmap(path, dtype='u1', mode='r', offset=8 + length)
        end = 0
        for key, desc in sorted(header.items(), key=lambda p: p[1]['data_offsets'][0]):
            begin, stop = desc['data_offsets']
            shape = tuple(desc['shape'])
            _check(key not in tensors and (weights is None or weights.get(key) == part), key)
            _check(desc['dtype'] == 'BF16' and len(shape) in (1, 2) and min(shape) > 0
                   and type(begin) is int and type(stop) is int
                   and begin == end and stop == begin + 2 * math.prod(shape)
                   and stop <= data.size, key)
            tensors[key] = np.ndarray(shape, dtype='<u2', buffer=data, offset=begin)
            end = stop
        _check(end == data.size, part)
    _check(weights is None or set(tensors) == set(weights), 'shard index')
    return config, tensors


def _archive(path, kind):
    if kind == 'A':
        from runtime6 import read_index
        info = read_index(path)
    else:
        with path.open('rb') as stream:
            size = stream.seek(0, 2)
            stream.seek(-16, 2)
            length, magic = struct.unpack('<Q8s', stream.read(16))
            _check(magic == b'ORIGAMI5' and 2 <= length <= min(16 << 20, size-16), path)
            end = size - 16 - length
            stream.seek(end)
            info = json.loads(stream.read(length))
            _check(info['variant'] == 'D', path)
    data = np.memmap(path, dtype='u1', mode='r')
    tensors = {}
    last = 0
    for name, spec in info['arrays'].items():
        offset, dtype, shape = spec[:3]
        if kind == 'D':
            _check(dtype in ('<f4', '<f2', '<u2', '|u1') and len(shape) in (1, 2)
                   and all(type(n) is int and n > 0 for n in shape), name)
            count = math.prod(shape) * np.dtype(dtype).itemsize
            _check(len(spec) == 4 and type(offset) is int and spec[3] == count
                   and offset == (last + 63) // 64 * 64 and offset + count <= end, name)
            last = offset + count
        tensors[name] = np.ndarray(shape, dtype=dtype, buffer=data, offset=offset)
    _check(kind == 'A' or last == end, 'D payload size')
    return info['config'], tensors, data


@lru_cache(maxsize=3)
def _kernel(bits):
    # The launcher builds all three shared libraries next to decode.py.
    import decode
    lib = ct.CDLL(str(Path(decode.__file__).with_name('lookup4.so' if bits == 4 else 'lut.so')))
    I, P = ct.c_int, ct.c_void_p
    if bits == 16:
        lib.linear.argtypes = [I, I, I, P, P, P, P, I]
        lib.linear.restype = None
        return lib.linear
    mv, dense = (getattr(lib, f'{name}{bits}table') for name in ('linear', 'dense'))
    mv.argtypes = [I, I, P, P, P, P, P, I]
    dense.argtypes = [I, I, P, P, P, P, I]
    mv.restype = dense.restype = None
    return mv, dense


def _vector(x, n):
    _check(x.shape == (n,) and x.dtype == np.float32, 'matvec input')
    return np.ascontiguousarray(x)


class BF:
    def __init__(self, tensor, threads):
        self.w, self.threads = tensor, threads
        self.m, self.n = tensor.shape

    def dense(self, indices=slice(None)):
        return _fp(self.w[indices])

    def mv(self, x):
        x = _vector(x, self.n)
        y = np.empty(self.m, 'f')
        _kernel(16)(0, self.m, self.n, self.w.ctypes.data, None, x.ctypes.data,
                    y.ctypes.data, self.threads)
        return y


class TableD:
    def __init__(self, q, scales, lut, bits, threads):
        self.q, self.s, self.lut = q, scales, lut
        self.m, self.n = q.shape[0], scales.shape[1] * 64
        self.threads = threads
        self.matvec, self.unpack = _kernel(bits)

    def dense(self, indices=slice(None)):
        q, s = self.q[indices], self.s[indices]
        shape = q.shape[:-1]
        q, s = np.ascontiguousarray(q), np.ascontiguousarray(s)
        count = math.prod(shape)
        _check(count < 2**31, 'D row count')
        y = np.empty((*shape, self.n), 'f')
        if count:
            self.unpack(count, self.n, q.ctypes.data, s.ctypes.data, self.lut.ctypes.data,
                        y.ctypes.data, self.threads if count > 32 else 1)
        return y

    def mv(self, x):
        x = _vector(x, self.n)
        y = np.empty(self.m, 'f')
        self.matvec(self.m, self.n, self.q.ctypes.data, self.s.ctypes.data, self.lut.ctypes.data,
                    x.ctypes.data, y.ctypes.data, self.threads)
        return y


class Projection:
    """The correction acts on permuted inputs before the column gain."""
    def __init__(self, base, order, left, right):
        self.m, self.n = base.m, base.n
        self.base = base
        self.order = order.astype(np.intp) if order is not None else None
        if self.order is not None:
            _check(np.array_equal(np.sort(self.order), np.arange(self.n)), 'permutation')
        self.left = left.astype('f') if left is not None else None
        self.right = right.astype('f') if right is not None else None

    def mm(self, x):
        z = x if self.order is None else np.ascontiguousarray(x.T[self.order].T)
        y = z @ self.base.dense().T
        if self.left is not None:
            y += (z @ self.right.T) @ self.left.T
        return y

    def mv(self, x):
        z = x if self.order is None else x[self.order]
        y = self.base.mv(z)
        if self.left is not None:
            y += self.left @ (self.right @ z)
        return y


def _mm(x, w):
    return w.mm(x) if hasattr(w, 'mm') else x @ w.dense().T


def _silu(x):
    return x / (1 + np.exp(np.clip(-x, -80, 80)))


def _softmax(x):
    x -= x.max(axis=-1, keepdims=True)
    np.exp(x, out=x)
    x /= x.sum(axis=-1, keepdims=True)
    return x


def _rotate(x, c, s):
    a, b = np.split(x, 2, axis=-1)
    return np.concatenate((a*c - b*s, b*c + a*s), axis=-1)


class Net:
    def __init__(self, cfg, tensors, kind, threads):
        self.cfg, self.variant = cfg, kind
        self.d, self.vocab = d, vocab = cfg['hidden_size'], cfg['vocab_size']
        self.nk, heads, f = cfg['num_key_value_heads'], cfg['num_attention_heads'], cfg['intermediate_size']
        _check(cfg['model_type'] == 'qwen2' and not cfg.get('tie_word_embeddings', False)
               and not cfg.get('use_sliding_window', False) and not cfg.get('rope_scaling')
               and cfg.get('hidden_act', 'silu') == 'silu', 'unsupported architecture')
        _check(all(type(z) is int and 0 < z < 2**31 for z in
                   (d, vocab, heads, self.nk, f, cfg['num_hidden_layers']))
               and d % heads == 0 and heads % self.nk == d % 64 == f % 64 == 0,
               'projection dimensions')
        self.h, self.g = d // heads, heads // self.nk
        self.eps = np.float32(cfg['rms_norm_eps'])
        _check(self.h % 2 == 0 and 0 < self.eps < 1 and cfg['rope_theta'] > 0, 'attention')
        self.scale = self.h ** -0.5
        kv = self.nk * self.h

        def take(key, dtype, shape):
            value = tensors.pop(key)
            _check(value.dtype == np.dtype(dtype) and value.shape == shape and
                   value.flags.c_contiguous and value.flags.aligned, key)
            return value

        def matrix(key, m, n, proj=False):
            if kind == 'BF':
                return BF(take(key, '<u2', (m, n)), threads)
            from runtime6 import Scaled
            prefix = key + '/'
            groups = n // 64
            gain = take(prefix+'gain', '<f2', (n,))
            scales = take(prefix+'s', '|u1', (m, groups))
            qshape = tensors[prefix+'q'].shape
            if kind == 'A':
                from decode import Packed
                _check(len(qshape) == 1, key)
                packed = Packed(take(prefix+'q', '|u1', qshape),
                                take(prefix+'offsets', '<u4', (m+1,)),
                                take(prefix+'tags', '|u1', (m, (groups+3)//4)), scales,
                                take(prefix+'lut', '<f4', (4, 256)), threads)
            else:
                _check(len(qshape) == 2, key)
                bits = (qshape[1]*8)//n
                _check(bits in (4, 5), key)
                packed = TableD(take(prefix+'q', '|u1', (m, n*bits//8)), scales,
                                take(prefix+'lut', '<f4', (256,)), bits, threads)
            base = Scaled(packed, gain)
            if not proj:
                return base
            has_perm = kind == 'A' or prefix+'perm' in tensors
            has_rank = kind == 'A' or prefix+'left' in tensors
            return Projection(base, take(prefix+'perm', '<u2', (n,)) if has_perm else None,
                              take(prefix+'left', '<f2', (m, 4)) if has_rank else None,
                              take(prefix+'right', '<f2', (4, n)) if has_rank else None)

        self.embed = matrix(EMBED, vocab, d)
        self.head = matrix(HEAD, vocab, d)
        self.final = _fp(take('model.norm.weight', '<u2', (d,)))
        dims = ((d,d), (kv,d), (kv,d), (d,d), (f,d), (f,d), (d,f))
        self.layers = []
        for i in range(cfg['num_hidden_layers']):
            pre = f'model.layers.{i}.'
            mats = [matrix(pre+k+'.weight', *shape, True) for k, shape in zip(NAMES, dims)]
            biases = [_fp(take(pre+k+'.bias', '<u2', (m,)))
                      for k, (m, _) in zip(NAMES[:3], dims)]
            norms = [_fp(take(pre+k+'.weight', '<u2', (d,)))
                     for k in ('input_layernorm', 'post_attention_layernorm')]
            self.layers.append((*mats, *biases, *norms))
        tensors.pop('_tokenizer', None)
        _check(not tensors, f'unexpected arrays: {list(tensors)[:3]}')
        half = self.h // 2
        freq = np.power(np.float32(cfg['rope_theta']), -np.arange(half, dtype='f')/half)
        phase = np.arange(1024, dtype='f')[:, None] * freq
        self.cs = (np.cos(phase), np.sin(phase))

    def _norm(self, x, gain):
        return x * (np.mean(x*x, axis=-1, keepdims=True) + self.eps)**np.float32(-.5) * gain

    def new_kv(self, length=256):
        _check(1 <= length <= len(self.cs[0]), 'KV length')
        return np.empty((len(self.layers), 2, self.nk, length, self.h), dtype='f')

    def _cache(self, kv, pos, count):
        _check(kv.ndim == 5 and kv.shape == (len(self.layers), 2, self.nk, kv.shape[3], self.h)
               and kv.dtype == np.float32 and 0 <= pos < pos+count <= kv.shape[3] <= len(self.cs[0]),
               'KV shape/position')

    def hidden(self, ids, log=False, hook=None):
        return self._batch(np.asarray(ids), 0, None, log, hook)

    def prefill(self, ids, kv, pos=0):
        ids = np.asarray(ids)
        _check(ids.ndim == 1, 'prefill tokens')
        self._cache(kv, pos, len(ids))
        return self._batch(ids[None, :], pos, kv, False, None)

    def _batch(self, ids, pos, kv, log, hook):
        _check(ids.ndim == 2 and ids.size and ids.dtype.kind in 'iu'
               and 0 <= ids.min() and ids.max() < self.vocab, 'token IDs')
        nb, t = ids.shape
        stop = pos + t
        _check(stop <= len(self.cs[0]), 'prefix length')
        x = self.embed.dense(ids.ravel()).reshape(nb*t, self.d)
        c, s = (a[None, None, None, pos:stop, :] for a in self.cs)
        mask = np.triu(np.full((t,stop), -np.inf, dtype='f'), pos+1)
        for i, (q,k,v,o,gate,up,down,bq,bk,bv,n1,n2) in enumerate(self.layers):
            z = self._norm(x, n1)
            if hook is not None:
                hook(i, 'qkv', z)
            Q = (_mm(z,q)+bq).reshape(nb,t,self.nk,self.g,self.h).transpose(0,2,3,1,4)
            K = (_mm(z,k)+bk).reshape(nb,t,self.nk,1,self.h).transpose(0,2,3,1,4)
            V = (_mm(z,v)+bv).reshape(nb,t,self.nk,1,self.h).transpose(0,2,3,1,4)
            Q, K = _rotate(Q,c,s), _rotate(K,c,s)
            if kv is not None:
                kv[i,0,:,pos:stop,:] = K[0,:,0]
                kv[i,1,:,pos:stop,:] = V[0,:,0]
                K, V = (kv[i,j,None,:,None,:stop,:] for j in (0,1))
            a = _softmax((Q @ K.swapaxes(-1,-2)) * self.scale + mask)
            z = (a @ V).transpose(0,3,1,2,4).reshape(nb*t,self.d)
            if hook is not None:
                hook(i, 'o', z)
            x += _mm(z,o)
            z = self._norm(x, n2)
            if hook is not None:
                hook(i, 'mlp', z)
            gu = _silu(_mm(z,gate)) * _mm(z,up)
            if hook is not None:
                hook(i, 'down', gu)
            x += _mm(gu,down)
            if log and (i+1) % 8 == 0:
                print(self.variant, 'layer', i+1, flush=True)
        return self._norm(x, self.final)

    def step(self, token, pos, kv):
        self._cache(kv, pos, 1)
        _check(0 <= token < self.vocab, 'token ID')
        x = self.embed.dense(slice(token,token+1)).reshape(-1)
        c, s = (a[pos] for a in self.cs)
        for i, (q,k,v,o,gate,up,down,bq,bk,bv,n1,n2) in enumerate(self.layers):
            z = self._norm(x, n1)
            Q = _rotate((q.mv(z)+bq).reshape(self.nk,self.g,self.h), c, s)
            kv[i,0,:,pos,:] = _rotate((k.mv(z)+bk).reshape(self.nk,self.h), c, s)
            kv[i,1,:,pos,:] = (v.mv(z)+bv).reshape(self.nk,self.h)
            a = _softmax((Q @ kv[i,0,:,:pos+1,:].swapaxes(-1,-2)) * self.scale)
            x += o.mv((a @ kv[i,1,:,:pos+1,:]).reshape(-1))
            z = self._norm(x, n2)
            x += down.mv(_silu(gate.mv(z)) * up.mv(z))
        return self.head.mv(self._norm(x,self.final))


def open_net(source, kind, threads):
    _check(kind in ('BF','A','D') and sys.byteorder == 'little', 'model kind or endian')
    _check(isinstance(threads, int) and 1 <= threads <= 1024, 'thread count')
    source = Path(source)
    if kind == 'BF':
        cfg, tensors = _safetensors(source)
        data = None
    else:
        cfg, tensors, data = _archive(source, kind)
    model = Net(cfg, tensors, kind, threads)
    model.file = data
    model.size = data.size if data is not None else sum(
        p.stat().st_size for p in source.glob('model*.safetensors'))
    return model
