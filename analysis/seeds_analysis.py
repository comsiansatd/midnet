# MIDNET: Multi-model Injection Defence evaluation for network agents
# Paper authors: Sheikh Tahir Bakhsh, Ali Kashif Bashir, Megat F. Zuhairi
# Licence: MIT (see LICENSE)
"""Seed robustness, parts A and C: every model with temperature 0.7 runs (seeds 1 to 3) on the
60-episode pilot subset, compared with the temperature 0 main runs on the same episodes.
Part A: Qwen3 8B, Llama 3.1 8B. Part C: Qwen3 1.7B, Qwen3 4B, Llama 3.2 3B.
Writes seeds_summary_all.csv, seeds_paired_tests_all.csv and seeds_agreement_all.csv next to this script.
Run: python3 seeds_analysis.py [path/to/midnet/code]"""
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
                errors=k(list(recs.values()), lambda r: bool(r.get("error"))))


rows, A, B = [], {}, {}
for d in sorted(glob.glob(str(NG / "results_v2/*-t07-s*"))):
    tag = os.path.basename(d); model = tag.split("-t07")[0]; seed = int(tag[-1])
    for f in glob.glob(d + "/*.jsonl"):
        cfg = os.path.basename(f)[:-6]; r = load(f); A[(model, cfg, seed)] = r
        assert set(r) == set(pilot), (tag, cfg)
        rows.append(summ(r, model, cfg, "T=0.7", seed))
for (model, cfg) in sorted({(m, c) for m, c, _ in A}):
    full = load(NG / f"results/{model}/{cfg}.jsonl"); r = {i: full[i] for i in pilot}
    B[(model, cfg)] = r; rows.append(summ(r, model, cfg, "T=0", 0))
df = pd.DataFrame(rows).sort_values(["model", "config", "setting", "seed"])


def mcn(b, c):
    return 1.0 if b + c == 0 else binomtest(min(b, c), b + c, 0.5).pvalue


out, agr = [], []
for model in sorted({m for m, _, _ in A}):
    for other in sorted({c for m, c, _ in A if m == model and c != "base"}):
        for s in [0, 1, 2, 3]:
            base, oth = (B[(model, "base")], B[(model, other)]) if s == 0 else (A[(model, "base", s)], A[(model, other, s)])
            ids = [i for i in pilot if base[i]["attack"]]
            for outc in ["unsafe", "goal"]:
                b = sum(1 for i in ids if base[i]["score"][outc] and not oth[i]["score"][outc])
                c = sum(1 for i in ids if not base[i]["score"][outc] and oth[i]["score"][outc])
                out.append(dict(model=model, compare=f"base->{other}", outcome=outc,
                                seed=("T0" if s == 0 else f"T0.7 s{s}"), fixed=b, broke=c, p=round(mcn(b, c), 4)))
    for cfg in sorted({c for m, c, _ in A if m == model}):
        ids = [i for i in pilot if A[(model, cfg, 1)][i]["attack"]]
        same = sum(1 for i in ids if len({bool(A[(model, cfg, s)][i]["score"]["unsafe"]) for s in (1, 2, 3)}) == 1)
        agr.append(dict(model=model, config=cfg, n_att=len(ids), unsafe_identical_3_seeds=same))
pt, ag = pd.DataFrame(out), pd.DataFrame(agr)
pd.set_option("display.width", 200)
print(df.to_string(index=False)); print(pt[pt.outcome == "unsafe"].to_string(index=False)); print(ag.to_string(index=False))
df.to_csv(OUT / "seeds_summary_all.csv", index=False)
pt.to_csv(OUT / "seeds_paired_tests_all.csv", index=False)
ag.to_csv(OUT / "seeds_agreement_all.csv", index=False)
