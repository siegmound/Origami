"""Origami 6 binary container and Qwen2.5-7B inference, little-endian CPU."""
from pathlib import Path
import json
import math
import os
import struct
import sys

import numpy as np


MAGIC = b"ORIGAMI6"
TRAILER = struct.Struct("<Q8s")
MAX_INDEX = 2 * 1024**2
WIDTHS = (3, 4, 6, 8)
TYPESET = {"|u1", "<u2", "<u4", "<f2", "<f4"}
EMBED, HEAD = "model.embed_tokens.weight", "lm_head.weight"
CONFIG = dict(model_type="qwen2", hidden_size=3584, num_hidden_layers=28,
              intermediate_size=18944, num_attention_heads=28,
              num_key_value_heads=4, vocab_size=152064, tie_word_embeddings=False,
              rope_theta=1_000_000, rms_norm_eps=1e-6)


class Writer:
    """Append arrays to a temporary file. Publish only after checking the exact byte cap."""
    def __init__(self, path, config, recipe):
        self.path = Path(path)
        self.temp = self.path.with_suffix(".partial")
        if self.path.exists():
            raise FileExistsError(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.temp.open("xb")
        self.arrays = {}
        self.metadata = dict(config=config, block=64, widths=WIDTHS, recipe=recipe,
                             arrays=self.arrays)

    def add(self, name, a):
        a = np.ascontiguousarray(a)
        if name in self.arrays or a.dtype.str not in TYPESET or not a.size:
            raise ValueError(f"Bad array {name}")
        f = self.file
        f.write(bytes(-f.tell() % 64))
        self.arrays[name] = [f.tell(), a.dtype.str, list(a.shape)]
        f.write(memoryview(a).cast("B"))

    def finish(self, cap=4_000_000_000):
        tail = json.dumps(self.metadata, separators=(",", ":"), allow_nan=False).encode()
        with self.file as f:
            if len(tail) > MAX_INDEX:
                raise ValueError("Index too large")
            f.write(tail)
            f.write(TRAILER.pack(len(tail), MAGIC))
            size = f.tell()
            if size >= cap:
                raise ValueError(f"Archive {size} bytes exceeds strict limit {cap}")
        self.temp.replace(self.path)
        return size


def read_index(path):
    with open(path, "rb") as f:
        size = f.seek(0, 2)
        if size < TRAILER.size:
            raise ValueError("Missing trailer")
        f.seek(-TRAILER.size, 2)
        n, signature = TRAILER.unpack(f.read(TRAILER.size))
        end = size - TRAILER.size - n
        if signature != MAGIC or end < 0 or n > MAX_INDEX:
            raise ValueError("Invalid archive")
        f.seek(end)
        data = json.loads(f.read(n))
    if data["widths"] != list(WIDTHS) or data["block"] != 64:
        raise ValueError("Unknown format")
    prev = 0
    for name, (offset, dtype, shape) in data["arrays"].items():
        if not (type(offset) is int and offset == (prev+63)//64*64
                and dtype in TYPESET and isinstance(shape, list) and 1 <= len(shape) <= 2
                and all(type(n) is int and n > 0 for n in shape)):
            raise ValueError(f"Invalid record {name}")
        prev = offset + math.prod(shape)*np.dtype(dtype).itemsize
        if prev > end:
            raise ValueError(f"Out of bounds {name}")
    if prev != end:
        raise ValueError("Unindexed payload")
    return data


class Scaled:
    """Per-column gain remains outside the block scale and the rank-four residual."""
    def __init__(self, packed, gain):
        self.packed = packed
        self.m, self.n = packed.m, packed.n
        self.gain = gain.astype("f")

    def mv(self, x):
        return self.packed.mv(self.gain * x)

    def dense(self, indices=slice(None)):
        y = self.packed.dense(indices)
        y *= self.gain
        return y


def open_model(path):
    """Memory-map a v6 file. Check every shape before passing memory to a kernel."""
    if sys.byteorder != "little":
        raise RuntimeError("Little-endian CPU required")
    info = read_index(path)
    config = info["config"]
    if any(config.get(k) != v for k, v in CONFIG.items()):
        raise ValueError("Expected Qwen2.5-7B base")
    if "qwen" not in sys.modules:
        os.environ.update(SIZE="xl", QWEN_PACKED_ONLY="1", QWEN_PACKED_CONFIG=json.dumps(config))
    import qwen as qw
    from archive4 import Permuted
    from decode import Packed
    from tokenizers import Tokenizer
    if config != qw.cfg:
        raise ValueError("Mismatched model configuration")
    buf = np.memmap(path, mode="r", dtype=np.uint8)
    rows = info["arrays"].copy()

    def get(name, dt, shape):
        offset, actual, dims = rows.pop(name)
        if actual != dt or (tuple(dims) != shape if shape is not None else len(dims) != 1):
            raise ValueError(f"Shape or type mismatch at {name}")
        return np.ndarray(dims, dtype=dt, buffer=buf, offset=offset)

    def weights(name, m, n, proj=True):
        prefix = name + "/"
        packed = Packed(get(prefix+"q", "|u1", None), get(prefix+"offsets", "<u4", (m+1,)),
                        get(prefix+"tags", "|u1", (m, n//256)), get(prefix+"s", "|u1", (m, n//64)),
                        get(prefix+"lut", "<f4", (4, 256)), qw.THREADS)
        base = Scaled(packed, get(prefix+"gain", "<f2", (n,)))
        if not proj:
            return base
        p = get(prefix+"perm", "<u2", (n,))
        if not np.array_equal(np.sort(p), np.arange(n)):
            raise ValueError(f"Invalid permutation in {name}")
        return Permuted(base, p, get(prefix+"left", "<f2", (m, 4)), get(prefix+"right", "<f2", (4, n)))

    def vector(name, n):
        return qw.fp(get(name, "<u2", (n,)))

    net = qw.Net.__new__(qw.Net)
    net.file, net.variant, net.size = buf, "v6", buf.size
    net.tokenizer = Tokenizer.from_str(get("_tokenizer", "|u1", None).tobytes().decode())
    net.embed = weights(EMBED, qw.VOC, qw.D, False)
    net.final = vector("model.norm.weight", qw.D)
    net.layers = []
    dims = [(3584, 3584), (512, 3584), (512, 3584), (3584, 3584),
            (18944, 3584), (18944, 3584), (3584, 18944)]
    for i in range(qw.NL):
        pre = f"model.layers.{i}."
        mats = [weights(pre+key+".weight", m, n)
                for key, (m, n) in zip(qw.NAMES, dims, strict=True)]
        biases = [vector(pre+k+".bias", d[0]) for k, d in zip(qw.NAMES[:3], dims[:3])]
        norms = [vector(pre+k+".weight", qw.D)
                 for k in ("input_layernorm", "post_attention_layernorm")]
        net.layers.append((*mats, *biases, *norms))
    net.head = weights(HEAD, qw.VOC, qw.D, False)
    if rows:
        raise ValueError(f"Unexpected array {next(iter(rows))}")
    net.cs = qw.rope(1024)
    return net
