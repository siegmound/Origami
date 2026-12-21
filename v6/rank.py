"""Global precision allocation for all 118,988,800 blocks of Qwen2.5-7B."""
import argparse
import ctypes as ct
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from runtime6 import EMBED, HEAD, WIDTHS

TOTAL = 118_988_800
FRACTIONS = (50, 30, 15, 5)  # 4.0 bits per coefficient, exclusive of metadata.


def fingerprint(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def allocate(scores, fractions=FRACTIONS):
    """Stable thresholding with evenly spaced selection inside boundary bins."""
    if scores.ndim != 1 or scores.dtype != np.uint16 or len(scores) == 0:
        raise ValueError("A nonempty array of uint16 score bins is required")
    if len(fractions) != 4 or sum(fractions) != 100 or min(fractions) < 0:
        raise ValueError("Expected four percentages summing to 100")
    cum = np.cumsum(np.bincount(scores))
    chosen = np.zeros(len(scores), dtype="u1")
    cuts = []
    limits = np.cumsum(fractions)[:-1]*len(scores)//100
    bins = np.searchsorted(cum, limits, side="right")
    for p in np.cumsum(fractions)[:-1]:
        low = int(p)*len(scores)//100
        if low == len(scores):
            continue
        b = int(np.searchsorted(cum, low, side="right"))
        before = int(cum[b-1]) if b else 0
        count = int(cum[b])-before
        keep = int(cum[b])-low
        chosen += scores > b
        if keep:
            ix = np.flatnonzero(scores == b)
            # Bresenham-style distribution, avoids favoring early layers.
            if (bins == b).sum() > 1:
                # A single ordering must be shared between coincident cuts.
                stride = max(1, int(0.61803398875 * count))
                while math.gcd(stride,count) != 1:
                    stride += 1
                ids = np.arange(keep,dtype="i8") * stride % count
            else:
                ids = (np.arange(1, count+1, dtype="i8")*keep) % count < keep
            chosen[ix[ids]] += 1
        cuts.append(dict(bin=b, ties=count, high_in_ties=keep, lower_blocks=low))
    expected = np.diff(np.cumsum([0, *fractions])*len(scores)//100)
    if not np.array_equal(np.bincount(chosen, minlength=4), expected):
        raise RuntimeError("Quota check failed")
    return chosen, cuts


def matrices(model):
    from qwen import NAMES
    yield EMBED, model.embed
    for i, layer in enumerate(model.layers):
        for suffix, w in zip(NAMES, layer[:7], strict=True):
            yield f"model.layers.{i}.{suffix}.weight", w
    yield HEAD, model.head


def score(w, key, ref, stats, native, threads):
    m, n = ref.shape
    vocab = key in (EMBED, HEAD)
    cols = np.arange(n, dtype="i") if vocab else np.ascontiguousarray(w.order, dtype="i")
    x, g = stats[key+"/x"], stats[key+"/g"]
    if key == EMBED:
        # A row selection is multiplication by a one-hot input.
        x, g = g, x
    x = np.ascontiguousarray(x[cols], dtype="f")
    g = np.ascontiguousarray(g, dtype="f")
    if (cols.shape != (n,) or not np.array_equal(np.sort(cols), np.arange(n)) or
            x.shape != (n,) or g.shape != (m,) or ref.dtype != np.uint16 or
            not ref.flags.c_contiguous or n%64):
        raise ValueError(f"Invalid source {key}")
    out = np.empty((m, n//64), dtype="u2")
    step = (1 << 23)//n
    for i in range(0, m, step):
        sl = slice(i, i+step)
        pred = w.dense(sl) if vocab else w.base.dense(sl)
        if not vocab:
            pred += w.left[sl] @ w.right
        if pred.dtype != np.float32 or not pred.flags.c_contiguous or pred.shape != ref[sl].shape:
            raise ValueError(f"Invalid reconstruction {key}")
        status = native(len(pred), n, ref[sl].ctypes.data, pred.ctypes.data, cols.ctypes.data,
                        x.ctypes.data, g[sl].ctypes.data, out[sl].ctypes.data, threads)
        if status:
            raise ValueError(f"Invalid importance scores for {key}")
    return out


def kernel():
    lib = ct.CDLL(str(Path(__file__).with_name("libimportance.so")))
    fn = lib.importance
    fn.argtypes = [ct.c_int]*2 + [ct.c_void_p]*6 + [ct.c_int]
    fn.restype = ct.c_int
    return fn


def run(stats_path, dest):
    from qwen import CACHE, Net, THREADS, raw
    t = time.monotonic()
    dest.mkdir(exist_ok=True, parents=True)
    stats = np.load(stats_path, allow_pickle=False)
    if len(stats.files) != 396:
        raise ValueError("Incomplete activation/gradient calibration")
    model = Net("D")
    native = kernel()
    scores = np.empty(TOTAL, dtype="u2")
    index, start = {}, 0
    for j, (key, w) in enumerate(matrices(model)):
        part = score(w, key, raw(key), stats, native, THREADS)
        end = start+part.size
        scores[start:end] = part.ravel()
        index[key] = [start, *part.shape]
        start = end
        if j%14 == 0 or j == 197:
            print(f"{time.monotonic()-t:.1f}s  scored {j+1}/198", flush=True)
    if start != TOTAL:
        raise ValueError("Wrong number of Qwen blocks")
    tags, cuts = allocate(scores)
    np.save(dest/"bins.npy", scores, allow_pickle=False)
    np.save(dest/"labels.npy", tags, allow_pickle=False)
    meta = dict(v5_sha256=fingerprint(CACHE/"D.oq5"), cal_sha256=fingerprint(stats_path),
                labels_sha256=fingerprint(dest/"labels.npy"), widths=WIDTHS,
                percentages=FRACTIONS, cuts=cuts, index=index)
    (dest/"plan.json").write_text(json.dumps(meta, indent=2))
    sources = {"bins_sha256":fingerprint(dest/"bins.npy"),
               "recipe_sha256":fingerprint(CACHE.parents[1]/"results"/"xl"/"D_plan.json"),
               "plan_sha256":fingerprint(dest/"plan.json")}
    (dest/"provenance.json").write_text(json.dumps(sources, indent=2))
    print("Selected blocks", np.bincount(tags).tolist(), cuts, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stats", type=Path, default=Path("base/p7/grad/cal.npz"))
    p.add_argument("--out", type=Path, default=Path("work/plan"))
    opts = p.parse_args()
    run(opts.stats, opts.out)
