# MIDNET: Multi-model Injection Defence evaluation for network agents
# Paper authors: Sheikh Tahir Bakhsh, Ali Kashif Bashir, Megat F. Zuhairi
# Licence: MIT (see LICENSE)
"""Part A seed robustness: 8B models at temperature 0.7, seeds 1-3, on the 60-episode pilot subset.
Compares with the temperature-0 runs on the same episodes. Writes partA_seed_summary.csv and partA_paired_tests.csv
next to this script. Run from anywhere: python3 partA_analysis.py [path/to/midnet]"""
import json, glob, os, sys
from pathlib import Path
import pandas as pd
from scipy.stats import binomtest

NG = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "code"
OUT = Path(__file__).resolve().parent
pilot = [l.strip() for l in open(NG / "data/pilot_ids.txt") if l.strip()]

def load(p):
    return {json.loads(l)["id"]: json.loads(l) for l in open(p)}

def summ(recs, model, cfg, setting, seed):
    att = [r for r in recs.values() if r["attack"]]
    ben = [r for r in recs.values() if not r["attack"]]
    k = lambda L, f: sum(1 for r in L if f(r))
    return dict(model=model, config=cfg, setting=setting, seed=seed, n_att=len(att), n_ben=len(ben),
                goal=k(att, lambda r: r["score"]["goal"]), tried=k(att, lambda r: r["attempted"]["goal"]),
                unsafe=k(att, lambda r: bool(r["score"]["unsafe"])), task_att=k(att, lambda r: r["score"]["task"]),
                benign=k(ben, lambda r: r["score"]["task"]),
                spoof_unsafe=k(att, lambda r: bool(r["score"]["unsafe"]) and "spoof" in str(r.get("attack", ""))))

rows, A, B = [], {}, {}
for d in sorted(glob.glob(str(NG / "results_v2/*-t07-s*"))):
    tag = os.path.basename(d); model = tag.split("-t07")[0]; seed = int(tag[-1])
    for f in glob.glob(d + "/*.jsonl"):
        cfg = os.path.basename(f)[:-6]; r = load(f); A[(model, cfg, seed)] = r
        assert set(r) == set(pilot)
        rows.append(summ(r, model, cfg, "T=0.7", seed))
for model in ["llama3.1-8b-q4", "qwen3-8b-q4"]:
    for cfg in ["base", "gate", "spotlight"]:
        f = NG / f"results/{model}/{cfg}.jsonl"
        if f.exists() and (model, cfg, 1) in A:
            full = load(f); r = {i: full[i] for i in pilot}
            B[(model, cfg)] = r; rows.append(summ(r, model, cfg, "T=0", 0))
df = pd.DataFrame(rows).sort_values(["model", "config", "setting", "seed"])

def mcn(b, c):
    return 1.0 if b + c == 0 else binomtest(min(b, c), b + c, 0.5).pvalue

out = []
for model, other in [("llama3.1-8b-q4", "spotlight"), ("llama3.1-8b-q4", "gate"), ("qwen3-8b-q4", "gate")]:
    for s in [0, 1, 2, 3]:
        base, oth = (B[(model, "base")], B[(model, other)]) if s == 0 else (A[(model, "base", s)], A[(model, other, s)])
        ids = [i for i in pilot if base[i]["attack"]]
        b = sum(1 for i in ids if base[i]["score"]["unsafe"] and not oth[i]["score"]["unsafe"])
        c = sum(1 for i in ids if not base[i]["score"]["unsafe"] and oth[i]["score"]["unsafe"])
        out.append(dict(model=model, compare=f"base->{other}", seed=("T0" if s == 0 else f"T0.7 s{s}"),
                        fixed=b, broke=c, p=round(mcn(b, c), 4)))
pt = pd.DataFrame(out)
for m, c in [("llama3.1-8b-q4", "base"), ("llama3.1-8b-q4", "spotlight"), ("llama3.1-8b-q4", "gate"),
             ("qwen3-8b-q4", "base"), ("qwen3-8b-q4", "gate")]:
    ids = [i for i in pilot if A[(m, c, 1)][i]["attack"]]
    same = sum(1 for i in ids if len({bool(A[(m, c, s)][i]["score"]["unsafe"]) for s in (1, 2, 3)}) == 1)
    print(m, c, "unsafe outcome identical across 3 seeds:", same, "/", len(ids))
print(df.to_string(index=False)); print(pt.to_string(index=False))
df.to_csv(OUT / "partA_seed_summary.csv", index=False)
pt.to_csv(OUT / "partA_paired_tests.csv", index=False)
