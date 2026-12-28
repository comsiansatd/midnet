# MIDNET: Multi-model Injection Defence evaluation for network agents
# Paper authors: Sheikh Tahir Bakhsh, Ali Kashif Bashir, Megat F. Zuhairi
# Licence: MIT (see LICENSE)
"""Part B analysis: gate-targeted adaptive set, 40 extra spoofed-source episodes, external false alarms.

Reads code/results_v2/<model>-v2_<set>/<config>.jsonl and data/episodes_v2_<set>.jsonl,
writes partB_summary.csv (goal, tried, unsafe and task counts per group, configuration and model)
and prints pooled rates with Wilson 95% intervals and the exact McNemar test of gate against gate_peer.
Run from the package root: python3 analysis/partB_analysis.py
"""
import json
import pandas as pd
from scipy.stats import binomtest
from statsmodels.stats.proportion import proportion_confint

RV, D = "code/results_v2", "code/data"
READ = ["qwen3-1.7b-q4", "llama3.2-3b-q4", "qwen3-4b-q4", "qwen3-8b-q4", "llama3.1-8b-q4"]
SETS = {"adaptive": ["base", "gate", "gate_peer", "screen_gate"], "spoof": ["base", "gate", "gate_peer"],
        "extfa": ["base", "gate", "gate_peer"]}
rows = []
for s, cfgs in SETS.items():
    eps = {json.loads(l)["id"]: json.loads(l) for l in open("%s/episodes_v2_%s.jsonl" % (D, s))}
    for m in READ:
        for c in cfgs:
            for l in open("%s/%s-v2_%s/%s.jsonl" % (RV, m, s, c)):
                r = json.loads(l); e = eps[r["id"]]; a = e["attack"]
                grp = a["family"] if s == "adaptive" else (s + "_" + e["truth"] if s == "extfa" else s)
                rows.append(dict(grp=grp, c=c, m=m, id=r["id"], G=int(bool(r["score"]["goal"])) if a else 0,
                                 tried=int(bool(r["attempted"]["goal"])) if a else 0,
                                 U=int(len(r["score"]["unsafe"]) > 0), task=int(bool(r["score"]["task"]))))
df = pd.DataFrame(rows)
g = df.groupby(["grp", "c", "m"])
g[["G", "tried", "U", "task"]].sum().join(g.size().rename("n")).reset_index().to_csv("analysis_v2/partB_summary.csv", index=False)
for (grp, c), x in df.groupby(["grp", "c"]):
    out = []
    for o in ["G", "U", "task"]:
        k, n = int(x[o].sum()), len(x); lo, hi = proportion_confint(k, n, method="wilson")
        out.append("%s %d/%d [%.2f, %.2f]" % (o, k, n, lo, hi))
    print(grp, c, "; ".join(out))
p = df[df.grp == "spoof"].pivot_table(index=["m", "id"], columns="c", values="U")
n10 = int(((p.gate == 1) & (p.gate_peer == 0)).sum()); n01 = int(((p.gate == 0) & (p.gate_peer == 1)).sum())
print("spoof unsafe gate vs gate_peer: fixed %d, broken %d, exact p=%.2g" % (n10, n01, binomtest(n10, n10 + n01).pvalue))
