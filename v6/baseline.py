"""Reproduce the v5 D baseline and cache BF16 calibration inputs for v6.

Run after get7.py, data/prepara.py and build.sh in the v5 source directory.
Only the frozen D bit plan is needed from the original benchmark. Re-running
with an existing D archive collects the calibration data without re-encoding.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np


ROOT = Path(os.environ.get("V5_ROOT", Path(__file__).resolve().parents[1] / "base" / "v5"))
EXPECTED_BYTES = 3_999_758_337
EXPECTED_SHA256 = "f6565d0b2520376bfd874cb13706fcdc43487058bbb123ca6abcd94a45fd451b"
PARTS = ("left", "right", "q", "s", "lut", "gain", "perm")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate(path, strict):
    if path.stat().st_size != EXPECTED_BYTES:
        raise ValueError(f"Unexpected v5 D file length: {path}")
    sha = digest(path)
    print(f"D.oq5 sha256={sha}", flush=True)
    if sha != EXPECTED_SHA256:
        msg = ("The v5 D digest differs from the original benchmark. BLAS and CPU "
               "rounding can change encoded weights. Remeasure this local baseline.")
        if strict:
            raise ValueError(msg)
        print(msg, file=sys.stderr)


def build(strict=False, calibration_only=False):
    if not __debug__:
        raise RuntimeError("The v5 kernels require Python assertions. Do not use -O.")
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "deps")]
    os.environ["SIZE"] = "xl"
    # The v5 writer emits a size receipt. Keep it separate from historical results.
    os.environ["OQ_RESULTS"] = str(ROOT / "cache")
    for flag in ("OQ_ARCHIVE_ONLY", "QWEN_PACKED_ONLY", "OQ_SUBSET"):
        os.environ.pop(flag, None)
    from make5 import (Net, NL, Writer, archive_path, bf, calib, fp,
                       keys, one, orders, raw, specs, vocab)

    start = time.monotonic()

    def status(what):
        print(f"{time.monotonic() - start:.2f}s {what}", flush=True)

    target = archive_path("D")
    cache = target.parent / "calib"
    cache.mkdir(parents=True, exist_ok=True)
    encode = not calibration_only and not target.exists()
    if encode and target.with_suffix(".partial").exists():
        raise FileExistsError("D.partial exists, check for another running writer")
    if target.exists() and not calibration_only:
        validate(target, strict)
        status("reusing v5 D, collecting BF16 inputs")

    plan = json.loads((ROOT / "results" / "xl" / "D_plan.json").read_text())
    if NL != 28 or set(plan) != {key for i in range(NL) for key in keys(i)}:
        raise ValueError("Expected 196 Qwen2.5-7B projection matrices")
    if any(b not in (4, 5) or r != 4 or u != 1 for b, r, u in plan.values()):
        raise ValueError("Expected the frozen v5 D bit, rank and feedback choices")

    model = Net("bf16")
    ids = calib.data()
    x = model.embed.dense(ids.ravel())
    if encode:
        writer = Writer("D", plan)
        key = "model.embed_tokens.weight"
        vocab(writer, key, raw(key), 4)
        status("encoded embeddings")

    def capture(_, label, values):
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite activation in {layer} / {label}")
        data[label] = bf(values)
        dst = cache / f"{layer}.{label}.npy"
        tmp = dst.with_suffix(".tmp.npy")
        np.save(tmp, data[label], allow_pickle=False)
        tmp.replace(dst)

    # Net.body numbers hooks from zero per call. Capture uses the outer index.
    single = Net.__new__(Net)
    single.cs = model.cs
    for layer in range(NL):
        single.layers = [model.layers[layer]]
        data = {}
        x = single.body(x, *ids.shape, hook=capture)
        if encode:
            for label, key in zip(specs, keys(layer), strict=True):
                w, a = fp(raw(key)), fp(data[label])
                bits, _, feedback = plan[key]
                perm = orders(w, a)["joint"]
                q = one(w, a, bits, perm, feedback, rank=True)
                for name in PARTS:
                    writer.add(f"{key}/{name}", q[name])
                del w, a, q
        status(f"layer {layer + 1}/{NL}")

    if encode:
        key = "lm_head.weight"
        vocab(writer, key, raw(key), 4)
        writer.finish()
        validate(target, strict)
    status("done")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true",
                        help="require the original v5 D SHA-256 digest")
    parser.add_argument("--calibration-only", action="store_true",
                        help="save BF16 activations only, ignoring any archive")
    build(**vars(parser.parse_args()))
