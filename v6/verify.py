"""Recompute the aggregate benchmark and allocation plot without downloading Qwen."""
from pathlib import Path
import argparse
import csv
import json
import math
import numpy as np
from evaluate import summarize, draws, COHORTS, REPLICATES, write_csv
from speed import summarize as speed_summary


BITS = (3, 4, 6, 8)
TITLES = {"embed_tokens":"Embedding", "q_proj":"Query", "k_proj":"Key",
          "v_proj":"Value", "o_proj":"Output", "gate_proj":"Gate",
          "up_proj":"Up", "down_proj":"Down", "lm_head":"LM head", "all":"Totale"}


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def require(ok, label):
    if not ok:
        raise ValueError(f"Check failed: {label}")


def allocation(folder):
    receipt = json.loads((folder/"size.json").read_text())
    alloc = rows(folder/"allocation.csv")
    require(len(alloc) == len({row["name"] for row in alloc}) == 198, "matrices")
    counts = {k:np.zeros(4, dtype="i8") for k in TITLES}
    for r in alloc:
        name = r["name"]
        c = np.array([int(r[f"blocks_{i}"]) for i in BITS])
        require(c.min() >= 0 and c.sum()*64 == int(r["weights"]), name)
        require(math.isclose(float(r["raw_bpw"]), (c @ BITS)/c.sum()), name)
        counts[name.split(".")[-2]] += c
        counts["all"] += c
    total = counts["all"]
    require(total.sum() == 118_988_800 and total @ BITS == 4*total.sum(), "total codes")
    require(total.tolist() == receipt["counts"], "total by precision")
    costs = receipt["category_bytes"]
    require(costs["q"] == (total @ BITS)*8, "payload")
    require(costs["tags"]*4 == costs["s"] == total.sum(), "metadata")
    require(sum(costs.values()) == receipt["bytes"] < 4_000_000_000, "file size")
    require(sum(int(r["bytes"]) for r in alloc) + costs["vectors"] + costs["_tokenizer"]
            + costs["padding_and_index"] == receipt["bytes"], "matrix accounting")
    return counts


def check_run(folder):
    r = rows(folder/"articles.csv")
    quality = summarize(r)
    published = rows(folder/"summary.csv")
    require(len(published) == len(quality), "summary rows")
    for a,b in zip(quality, published):
        for k,v in a.items():
            same = (v == b[k] if isinstance(v,str) else b[k] == "" if v is None
                    else math.isclose(v,float(b[k]),abs_tol=1.e-9,rel_tol=1.e-9))
            require(same, k)
    records = rows(folder/"speed.csv")
    for line in records:
        for key in ["attempt","prompt","pair","prefix","steps","threads","major_faults"]:
            line[key] = int(line[key])
        for key in ["repeated","used","matches_initial"]:
            require(line[key] in ("True","False"), "flag")
            line[key] = line[key]=="True"
        for key in ["seconds","tokens_s"]:
            line[key] = float(line[key])
        require(math.isclose(line["tokens_s"],line["steps"]/line["seconds"]), "throughput")
    speed = speed_summary(records)
    original = json.loads((folder/"speed.json").read_text())
    for k,v in speed.items():
        require(v == original[k], k)
    kv = json.loads((folder/"kv.json").read_text())
    require(kv["passed"] and kv["top_match"] == kv["positions"] == 8
            and kv["max_abs"] < 0.05, "KV")
    return r, allocation(folder)


def paired(first, second):
    def group(data, name):
        return np.array([float(r["mean_nll"]) for r in sorted(data,key=lambda d:int(d["article"]))
                         if r["variant"] == name])
    for name in ("BF","D"):
        require(np.allclose(group(first,name),group(second,name),rtol=0,atol=2e-5), "reference")
    diffs = group(second,"v6m") - group(first,"v6")
    results = []
    for cohort,(i,sizes) in COHORTS.items():
        x = diffs[i:i+sum(sizes)]
        samples = draws(sizes,REPLICATES) @ x
        lo, hi = np.quantile(100*np.expm1(samples),[.025,.975])
        results.append(dict(cohort=cohort,articles=len(x),marginal_vs_primary_ppl_pct=100*np.expm1(x.mean()),
                            lower95=lo, upper95=hi, articles_lower_nll=int((x < 0).sum())))
    return results


def plot(a,b,destination):
    """Draw two distributions at a common scale. This SVG uses no remote assets."""
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="600" viewBox="0 0 1060 600">',
           '<title>Precisione per famiglia di matrici. Origami v6 su Qwen2.5-7B.</title>',
           '<rect width="1060" height="600" fill="#f8faf9"/>',
           '<g font-family="DejaVu Sans, sans-serif" fill="#103332">']
    colors = ("#e0a253","#4475ae","#168479","#423861")
    def label(x,y,t,size=15,bold=False,anchor="start"):
        w = 700 if bold else 400
        out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{w}">{t}</text>')
    def rect(x,y,width,h,color):
        out.append(f'<rect x="{x:.4f}" y="{y}" width="{width:.4f}" height="{h}" fill="{color}"/>')
    label(26,41,"Distribuzione dei blocchi da 64 pesi",24,True)
    label(26,72,"Qwen2.5-7B   /   198 matrici   /   118.988.800 blocchi",15)
    for j,c in enumerate(colors):
        rect(627+101*j,34,17,17,c)
        label(652+101*j,48,str(BITS[j])+" bit",15,True)
    for x,head in [(150,"v6 A    Quote fisse"),(602,"v6 B    Beneficio per bit")]:
        label(x,119,head,17,True)
        label(x+406,119,"bit/peso",13,False,"end")
    for i,(k,title) in enumerate(TITLES.items()):
        y = 144+41*i
        if k=="all":
            rect(23,y-13,1003,1,"#86a4a4")
        label(26,y+16,title,15,k=="all")
        for data,left in [(a,150),(b,602)]:
            x = left
            for v,c in zip(data[k],colors):
                w = 340*v/data[k].sum()
                if w > 0:
                    rect(x,y,w,21,c)
                x += w
            mean = (data[k] @ BITS)/data[k].sum()
            label(left+406,y+16,f"{mean:.2f}".replace(".",","),15,True,"end")
    label(26,575,"Ogni barra equivale al 100% dei blocchi della famiglia. Le medie si riferiscono ai soli codici dei pesi.",14)
    out.append('</g></svg>')
    destination.write_text("\n".join(out)+"\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("results"))
    p.add_argument("--out",type=Path,default=Path("work/check"))
    a = p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    first, blocks_a = check_run(a.results/"primary")
    second, blocks_b = check_run(a.results/"marginal")
    write_csv(a.out/"comparison.csv",paired(first,second))
    plot(blocks_a,blocks_b,a.out/"allocation.svg")
    print("Both runs verified. Paired comparison and plot written to",a.out)
