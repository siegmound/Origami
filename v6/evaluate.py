"""Teacher-forced WikiText-2 evaluation for the Qwen2.5-7B Origami experiments.

One row of input per article. The first 64 tokens predict tokens 2 through 65.
Rerunning statistics from articles.csv needs only NumPy, without model weights.
"""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import sys
import time

import numpy as np


SEED = 20261221
REPLICATES = 50_000
IDS_SHA256 = "54b5dfffc92e6a4eb5a2c874fa6fff753a12963077ee9d817eb99e4e08f593ac"
COHORTS = {
    "all": (0, (16, 16, 26)),
    "prev": (0, (16, 16)),
    "extra": (32, (26,)),
    "test": (0, (16,)),
    "holdout": (16, (16,)),
}


def benchmark_ids(root):
    """Match the article order used in v5 D and the 58-article profile."""
    from tokenizers import Tokenizer
    sys.path.insert(0, str(root / "data"))
    import prepara

    digest = prepara.SPLITS[0][3]
    eligible = dict(prepara.select("test", 58, digest))
    first = dict(prepara.select("test", 16, digest))
    second = dict(prepara.select("test", 16, digest, exclude=first))
    articles = {**first, **second, **eligible}  # duplicate keys keep their first position
    tokenizer = Tokenizer.from_file(str(root / "model7" / "tokenizer.json"))
    ids = np.asarray([tokenizer.encode(t, add_special_tokens=False).ids[:65]
                      for t in articles.values()], dtype="<i4")
    if ids.shape != (58, 65) or hashlib.sha256(ids.tobytes()).hexdigest() != IDS_SHA256:
        raise ValueError("Unexpected article order, text, or tokenizer")
    return ids


def score_head(hidden, head, targets, vocab, chunk=4096):
    """Stream vocabulary blocks, with FP64 summation and stable log-normalization."""
    y = targets.ravel()
    if not (chunk > 0 and len(hidden) == len(y) and 0 <= y.min() and y.max() < vocab):
        raise ValueError("Invalid output shape, chunk or token")
    rows = np.arange(len(y))
    log_z = np.full(len(y), -np.inf)
    best = np.full(len(y), -np.inf)
    gold = np.empty(len(y), dtype=np.float64)
    top = np.empty(len(y), dtype=np.int32)
    for start in range(0, vocab, chunk):
        end = min(start + chunk, vocab)
        logits = hidden @ head.dense(slice(start, end)).T
        ix = np.flatnonzero((y >= start) & (y < end))
        gold[ix] = logits[ix, y[ix] - start]
        arg = logits.argmax(axis=1)
        high = logits[rows, arg]
        better = high > best
        top[better] = arg[better] + start
        best[better] = high[better]
        logits -= high[:, None]
        np.exp(logits, out=logits)
        log_z = np.logaddexp(log_z, high + np.log(logits.sum(axis=1, dtype=np.float64)))
    return (log_z - gold).reshape(targets.shape), top.reshape(targets.shape)


def predict(net, ids, vocab, batch):
    if batch < 1:
        raise ValueError("Batch size must be positive")
    nll = np.empty_like(ids[:, 1:], dtype=np.float64)
    top = np.empty_like(ids[:, 1:], dtype=np.int32)
    start = time.perf_counter()
    for i in range(0, len(ids), batch):
        sl = slice(i, i + batch)
        hidden = net.hidden(ids[sl, :-1], log=True)
        nll[sl], top[sl] = score_head(hidden, net.head, ids[sl, 1:], vocab)
        print(f"{min(i + batch, len(ids))}/{len(ids)} articles, "
              f"{time.perf_counter() - start:.1f} s", flush=True)
    return nll, top


def references(folder, targets):
    """Load v5 profile results only with matching stored per-token hit indicators."""
    with (np.load(folder / "pred.npz") as p, np.load(folder / "top1.npz") as t,
          np.load(folder / "correct.npz") as c):
        result = {}
        for name in ("BF", "D"):
            if not np.array_equal(c[name], t[name] == targets):
                raise ValueError(f"{name} reference targets or order do not match")
            result[name] = p[name], t[name]
        return result


def articles(predictions, targets):
    rows = []
    bf, top_bf = predictions["BF"]
    for name, (nll, top) in predictions.items():
        if (nll.shape != targets.shape or top.shape != targets.shape or
                not np.isfinite(nll).all() or nll.min() < -1e-6):
            raise ValueError(f"Inconsistent predictions for {name}")
        for i in range(len(nll)):
            rows.append(dict(variant=name, article=i+1, mean_nll=nll[i].mean(),
                             positive_excess=np.maximum(nll[i]-bf[i], 0).mean(),
                             hits=int((top[i] == targets[i]).sum()),
                             agree_bf=int((top[i] == top_bf[i]).sum())))
    return rows


def draws(sizes, replicates):
    rng = np.random.default_rng(SEED)
    parts = [rng.multinomial(n, np.full(n, 1/n), size=replicates) for n in sizes]
    return np.concatenate(parts, axis=1) / sum(sizes)


def recovered(excess, baseline, boot_excess, boot_baseline):
    """Compute NLL recovery, guarding against small or reversed denominators."""
    if baseline <= 0:
        return None, None, None
    estimate = 100 * (baseline - excess) / baseline
    bad = boot_baseline <= 0
    if bad.mean() >= .025:
        return estimate, None, None
    score = 100 * (1 - boot_excess / np.where(bad, 1., boot_baseline))
    # Count unstable replicates against each endpoint instead of discarding them.
    lo = np.quantile(np.where(bad, -np.inf, score), .025, method="lower")
    hi = np.quantile(np.where(bad, np.inf, score), .975, method="higher")
    return estimate, lo, hi


def summarize(rows, replicates=REPLICATES):
    """Stratified paired article bootstrap. Preserve sample sizes in v5/p7 splits."""
    data = {}
    for row in rows:
        record = data.setdefault(row["variant"], np.full((58, 4), np.nan))
        i = int(row["article"]) - 1
        if not 0 <= i < 58 or not np.isnan(record[i, 0]):
            raise ValueError("Invalid or duplicate article")
        record[i] = [row[k] for k in ("mean_nll", "positive_excess", "hits", "agree_bf")]
    if not {"BF", "D"} <= data.keys():
        raise ValueError("Both BF and D baselines are required")
    for key, a in data.items():
        counts = a[:, 2:]
        if (not np.isfinite(a).all() or a.min() < 0 or counts.max() > 64
                or not np.array_equal(counts, np.floor(counts))):
            raise ValueError(f"Missing or invalid per-article data for {key}")

    summary = []
    for cohort, (offset, sizes) in COHORTS.items():
        n = sum(sizes)
        sl = slice(offset, offset+n)
        weights = draws(sizes, replicates)
        bf = data["BF"][sl, 0]
        d = data["D"][sl, 0] - bf
        boot_d = np.einsum("ij,j->i", weights, d)
        for key, values in data.items():
            nll, positive, hits, agreement = values[sl].T
            excess = nll - bf
            boot = np.einsum("ij,j->i", weights, excess)
            rec, lo, hi = recovered(excess.mean(), d.mean(), boot, boot_d)
            delta = 100 * np.expm1(excess.mean())
            dl, dh = 100 * np.expm1(np.quantile(boot, [.025, .975]))
            rl, rh = 100 * np.expm1(np.quantile(boot - boot_d, [.025, .975]))
            summary.append(dict(
                cohort=cohort, variant=key, tokens=64*n, ppl=np.exp(nll.mean()),
                delta_ppl_pct=delta, delta_lo=dl, delta_hi=dh,
                vs_d_pct=100*np.expm1((excess-d).mean()), vs_d_lo=rl, vs_d_hi=rh,
                recovered_pct=rec, recovered_lo=lo, recovered_hi=hi,
                correct=int(hits.sum()), top1_pct=100*hits.mean()/64,
                agreement_bf_pct=100*agreement.mean()/64,
                positive_excess=positive.mean(), better_than_d=int((excess < d).sum())))
    return summary


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    if not __debug__:
        raise RuntimeError("The reference kernels require Python assertions, disable -O")
    if not args.archive.is_file():
        raise FileNotFoundError(args.archive)
    os.environ["SIZE"] = "xl"
    for key in ("QWEN_PACKED_ONLY", "OQ_SUBSET"):
        os.environ.pop(key, None)
    if args.reference:
        os.environ["OQ_ARCHIVE_ONLY"] = "1"
    else:
        os.environ.pop("OQ_ARCHIVE_ONLY", None)
    root = Path(os.getenv("V5_ROOT", Path(__file__).resolve().parents[1] / "base/v5"))
    sys.path[:0] = [str(root/"src"), str(root/"deps")]
    import qwen
    from runtime6 import open_model

    ids = benchmark_ids(root)
    targets = ids[:, 1:]
    if args.reference:
        scores = references(args.reference, targets)
    else:
        scores = {}
        for label, model in [("BF", "bf16"), ("D", "D")]:
            print("Reference", label, flush=True)
            scores[label] = predict(qwen.Net(model), ids, qwen.VOC, args.batch)
    print("Candidate", args.archive.name, flush=True)
    scores[args.label] = predict(open_model(args.archive), ids, qwen.VOC, args.batch)
    rows = articles(scores, targets)
    for fn, arrays in [
        ("pred", {k: v[0] for k, v in scores.items()}),
        ("top1", {k: v[1] for k, v in scores.items()}),
        ("correct", {k: v[1] == targets for k, v in scores.items()})
    ]:
        np.savez_compressed(args.out / f"{fn}.npz", **arrays)
    write_csv(args.out / "articles.csv", rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, help="OQ6 archive")
    parser.add_argument("--out", type=Path, required=True, help="Results directory")
    parser.add_argument("--batch", type=int, default=58, help="Articles per forward pass")
    parser.add_argument("--label", default="v6")
    parser.add_argument("--reference", type=Path, help="Directory with BF/D token results")
    parser.add_argument("--summarize", type=Path, help="Recompute summary from articles.csv")
    args = parser.parse_args()
    if bool(args.archive) == bool(args.summarize) or args.batch < 1:
        parser.error("Provide either an archive or --summarize and a positive batch size")
    if (args.label in ("BF", "D") or not args.label.replace("-", "").replace("_", "").isalnum()
            or args.label[0] == "-"):
        parser.error("Invalid candidate label")
    args.out.mkdir(exist_ok=True, parents=True)
    if args.summarize:
        with args.summarize.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    else:
        if args.reference and args.reference.resolve() == args.out.resolve():
            parser.error("Reference and output directories must differ")
        rows = run(args)
    summary = summarize(rows)
    write_csv(args.out / "summary.csv", summary)
    for r in summary:
        if r["cohort"] == "all":
            print(f"{r['variant']}: PPL {r['ppl']:.5f}, ΔPPL vs BF {r['delta_ppl_pct']:+.3f}%, "
                  f"95% CI [{r['delta_lo']:+.3f}%, {r['delta_hi']:+.3f}%]")


if __name__ == "__main__":
    main()
