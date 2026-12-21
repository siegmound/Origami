"""Alternative to fixed quotas. Greedy marginal loss reduction per additional bit."""
import argparse
import json
from pathlib import Path
import numpy as np
from runtime6 import WIDTHS, EMBED, HEAD
from rank import fingerprint


def marginal(bins):
    """Allocate exactly 4 bits/weight on average, with groups ordered by value per bit.

    bins contains the (truncated) nonnegative FP32 loss at a 4-bit equivalent.
    The local distortion model at b bits is loss4 * 4**(4-b). Upgrades cost
    1, 2 and 2 bits per weight. The descending slopes ensure precedence.
    """
    if bins.ndim != 1 or bins.dtype != np.uint16 or not bins.size or bins.max() >= 0x7f80:
        raise ValueError("Invalid 4-bit loss bins")
    hist = np.bincount(bins)
    occupied = np.flatnonzero(hist)
    values = (occupied.astype("u4") << 16).view("f4").astype("f8")
    slopes = np.array([3., 15./32, 15./512])[:,None] * values
    cost = np.diff(WIDTHS)
    # Stable ties are resolved by ascending upgrade level, then ascending bin.
    order = np.argsort(-slopes.ravel(),kind="stable")
    tier, col = np.unravel_index(order, slopes.shape)
    bucket = occupied[col]
    spent = (hist[bucket]*cost[tier]).cumsum()
    split = int(np.searchsorted(spent, bins.size))
    remaining = bins.size - (int(spent[split-1]) if split else 0)
    take, spare = divmod(remaining, int(cost[tier[split]]))
    full = np.bincount(bucket[:split],minlength=len(hist)).astype("u1")
    labels = full[bins]
    boundary = bucket[split]
    # Evenly distribute promotions in the boundary bin.
    if take == hist[boundary]:
        labels[bins == boundary] += 1
    elif take:
        choices = np.flatnonzero(bins == boundary)
        ids = (np.arange(1,len(choices)+1,dtype="i8")*take) % len(choices) < take
        labels[choices[ids]] += 1
    if spare:
        # A two-bit promotion cannot use the last bit. Take the best
        # remaining one-bit promotion. This makes the scheme a heuristic.
        best = int(occupied[full[occupied] == 0].max())
        labels[int(np.argmax(bins == best))] = 1
    if labels.max() > 3 or np.bincount(labels,minlength=4) @ WIDTHS != 4*len(bins):
        raise RuntimeError("Invalid marginal allocation")
    return labels


def run(plan, output, recipe):
    sources = json.loads((plan/"provenance.json").read_text())
    if (fingerprint(plan/"bins.npy") != sources["bins_sha256"] or
            fingerprint(plan/"plan.json") != sources["plan_sha256"] or
            fingerprint(recipe) != sources["recipe_sha256"]):
        raise ValueError("Stale block scores or baseline plan")
    old = json.loads(recipe.read_text())
    spec = json.loads((plan/"plan.json").read_text())
    bins = np.load(plan/"bins.npy", allow_pickle=False)
    if bins.shape != (118_988_800,) or bins.dtype != np.uint16:
        raise ValueError("Wrong block count")
    # Keep both vocabulary matrices at 4 bits. Six calibration texts miss
    # most token IDs. Near-zero gradients here can underestimate future usage.
    start = int(np.prod(spec["index"][EMBED][1:]))
    stop = spec["index"][HEAD][0]
    for name, (i,m,g) in spec["index"].items():
        if name in (HEAD, EMBED):
            continue
        if old[name][0] == 5:
            # At equal quantizer quality, a 5-bit group already exhibits
            # ~1/4 of its 4-bit distortion. Scale up before comparing.
            x = bins[i:i+m*g]
            scaled = ((x.astype("u4") << 16).view("f4")*np.float32(4))
            x[:] = scaled.view("u4") >> 16
    labels = np.ones(bins.size,"u1")
    labels[start:stop] = marginal(bins[start:stop])
    output.mkdir(exist_ok=True,parents=True)
    np.save(output/"labels.npy",labels,allow_pickle=False)
    del spec["cuts"], spec["percentages"]
    spec.update(labels_sha256=fingerprint(output/"labels.npy"), policy="marginal",
                vocabulary_bits=4, loss_model="S4 * 4**(4-b)")
    (output/"plan.json").write_text(json.dumps(spec,indent=2))
    print("Selected blocks", np.bincount(labels,minlength=4).tolist(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, default=Path("work/plan"))
    p.add_argument("--out", type=Path, default=Path("work/marginal"))
    p.add_argument("--recipe", type=Path, default=Path("base/v5/results/xl/D_plan.json"))
    args = p.parse_args()
    run(args.plan, args.out, args.recipe)
