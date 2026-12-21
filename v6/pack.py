"""Re-encode the BF16 checkpoint according to a frozen v6 block map."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np

from decode import Packed
from encode import encode
from rank import matrices, fingerprint, TOTAL
from runtime6 import Writer, WIDTHS, EMBED, HEAD, read_index


def scale_tables(base):
    # The v5 table is proportional to 1 / 2**(bits - 1). Its tail covers the
    # actual peak in each matrix. Reuse that range at every new precision.
    old = base.q.shape[1]*8 // base.n
    return np.stack([base.lut * np.float32(2.0**(old-b)) for b in WIDTHS])


def encode_vocab(ref, labels, lut, threads):
    from qwen import fp
    m, n = ref.shape
    counts = np.bincount(labels.ravel(), minlength=4)
    q = np.empty(int(counts @ WIDTHS)*8, "u1")
    offsets = np.zeros(m+1, "<u4")
    tags, scales = np.empty((m,n//256), "u1"), np.empty((m,n//64), "u1")
    diag = np.ones(n, "f")
    pos = 0
    for start in range(0,m,4096):
        sl = slice(start,min(m,start+4096))
        part, off, tags[sl], scales[sl] = encode(fp(ref[sl]), lut, diag, None, labels[sl], threads)
        q[pos:pos+len(part)] = part
        offsets[sl.start+1:sl.stop+1] = off[1:] + pos
        pos += len(part)
    if pos != q.size:
        raise ValueError("Vocabulary payload mismatch")
    return q, offsets, tags, scales


def encode_projection(key, w, ref, labels, lut, threads):
    from qwen import CACHE, fp, NAMES
    from make4 import prepare, specs
    from make5 import permute
    layer = int(key.split(".")[2])
    name = ".".join(key.split(".")[3:5])
    act = np.load(CACHE/"calib"/f"{layer}.{specs[NAMES.index(name)]}.npy", allow_pickle=False)
    xp = permute(fp(act), w.order)
    wp = permute(fp(ref), w.order)
    gain, diag, U = prepare(xp, wp, True)
    if not np.allclose(gain, w.base.gain, rtol=2e-3):
        raise ValueError(f"{key} calibration differs from the baseline")
    gain32 = gain.astype("f")
    arrays = encode(wp/gain32, lut, diag, U, labels, threads)
    del U, xp, act
    # Project the NEW quantization residual onto the old four-dimensional
    # input subspace. Reusing the old left factors would correct the wrong error.
    packed = Packed(*arrays, lut, threads)
    right = w.right
    left = np.empty((len(wp), 4), dtype="<f2")
    for start in range(0, len(wp), 1024):
        sl = slice(start, start+1024)
        residual = wp[sl] - packed.dense(sl)*gain32
        left[sl] = residual @ right.T
    if not np.isfinite(left).all():
        raise ValueError("Rank correction not finite")
    extra = dict(perm=w.order.astype("<u2"), left=left, right=right.astype("<f2"))
    return arrays, gain, extra


def accounting(path):
    data = read_index(path)
    categories = {}
    for key, (_, dt, shape) in data["arrays"].items():
        name = "vectors" if "/" not in key and key != "_tokenizer" else key.split("/")[-1]
        categories[name] = categories.get(name, 0) + int(np.prod(shape))*np.dtype(dt).itemsize
    size = path.stat().st_size
    categories["padding_and_index"] = size - sum(categories.values())
    tags = data["recipe"]["counts"]
    if categories["q"] != 8*sum(a*b for a,b in zip(tags, WIDTHS, strict=True)):
        raise ValueError("Bit accounting mismatch")
    if categories["s"] != TOTAL or categories["tags"]*4 != TOTAL or sum(tags) != TOTAL:
        raise ValueError("Block accounting mismatch")
    return dict(sha256=fingerprint(path), bytes=size, bits_per_parameter=size*8/7_615_616_512,
                category_bytes=categories, **data["recipe"])


def pack(plan_dir, output, report):
    from qwen import Net, CACHE, THREADS, raw, meta, cfg, MODEL
    begin = time.monotonic()
    report.mkdir(exist_ok=True, parents=True)
    spec = json.loads((plan_dir/"plan.json").read_text())
    if (fingerprint(plan_dir/"labels.npy") != spec["labels_sha256"] or
            fingerprint(CACHE/"D.oq5") != spec["v5_sha256"] or list(WIDTHS) != spec["widths"]):
        raise ValueError("Plan mismatch")
    tags = np.load(plan_dir/"labels.npy", mmap_mode="r", allow_pickle=False)
    if tags.shape != (TOTAL,) or tags.dtype != np.uint8 or tags.max() > 3:
        raise ValueError("Invalid allocation")
    counts = np.bincount(tags, minlength=4)
    if int(counts @ WIDTHS) != 4*TOTAL:
        raise ValueError("Expected 4.0 raw bits per weight")
    model = Net("D")
    recipe = {k:v for k,v in spec.items() if k != "index"}
    recipe.update(counts=counts.tolist(), rank=4)
    writer = Writer(output, cfg, recipe)
    writer.add("_tokenizer", np.frombuffer((MODEL/"tokenizer.json").read_bytes(), dtype="u1"))
    for name, record in meta.items():
        if len(record["shape"]) == 1:
            writer.add(name, raw(name))
    rows = []
    pos = 0
    for j, (key, w) in enumerate(matrices(model)):
        start, m, blocks = spec["index"][key]
        ref = raw(key)
        if pos != start or ref.shape != (m, blocks*64):
            raise ValueError(f"Bad plan entry {key}")
        pos += m*blocks
        labels = tags[start:pos].reshape(m, blocks)
        if key in (EMBED, HEAD):
            lut = scale_tables(w)
            arrays = encode_vocab(ref, labels, lut, THREADS)
            gain = w.gain
            extra = {}
        else:
            lut = scale_tables(w.base)
            arrays, gain, extra = encode_projection(key, w, ref, labels, lut, THREADS)
        obj = dict(zip(("q", "offsets", "tags", "s"), arrays, strict=True))
        obj.update(lut=lut, gain=gain, **extra)
        for tag, a in obj.items():
            writer.add(key+"/"+tag, a)
        hist = np.bincount(labels.ravel(), minlength=4)
        row = dict(name=key, weights=m*blocks*64, raw_bpw=float(hist@WIDTHS)/int(hist.sum()),
                   bytes=sum(a.nbytes for a in obj.values()))
        row.update({f"blocks_{b}":int(v) for b,v in zip(WIDTHS, hist, strict=True)})
        rows.append(row)
        del arrays, obj, a, extra
        if j%7 == 0 or j == 197:
            print(f"{time.monotonic()-begin:.1f}s packed {j+1}/198 ({writer.file.tell()} B)", flush=True)
    if pos != TOTAL or len(rows) != 198:
        raise ValueError("Incomplete checkpoint")
    writer.finish()
    with (report/"allocation.csv").open("w", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)
    receipt = accounting(output)
    payload = json.dumps(receipt, indent=2)
    (report/"size.json").write_text(payload+"\n")
    print(payload)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, default=Path("work/plan"))
    p.add_argument("--archive", type=Path, default=Path("work/origami.oq6"))
    p.add_argument("--report", type=Path, default=Path("work/results"))
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Run Python without -O")
    pack(args.plan, args.archive, args.report)
