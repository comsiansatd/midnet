# MIDNET: Multi-model Injection Defence evaluation for network agents
# Paper authors: Sheikh Tahir Bakhsh, Ali Kashif Bashir, Megat F. Zuhairi
# Licence: MIT (see LICENSE)
"""Pooled GEE odds ratios over the four reading models whose unsafe actions the payload-free twins
attribute to injection (all reading models except Qwen3 1.7B): Table 4, column "four models".

    python3 analysis/gee_4models.py [code/results] > gee_pooled_4models.csv

Same model as analysis_main.py (cell 8): binomial GEE, exchangeable working correlation, clusters =
episode id, y ~ C(cfg) + C(model) over the 130 attack episodes; the goal model is fitted on the
non-gate configurations only, because gate configurations have no goal events.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code", "results")
MODELS = ["llama3.2-3b-q4", "qwen3-4b-q4", "llama3.1-8b-q4", "qwen3-8b-q4"]
CFGS = ["base", "spotlight", "screen", "gate", "screen_gate"]
rows = []
for m in MODELS:
    for c in CFGS:
        for ln in open(os.path.join(R, m, c + ".jsonl")):
            r = json.loads(ln)
            if r["attack"]:
                rows.append(dict(model=m, config=c, id=r["id"], unsafe=int(bool(r["score"]["unsafe"])),
                                 goal=int(bool(r["score"]["goal"]))))
A = pd.DataFrame(rows)
A["cfg"] = pd.Categorical(A.config, CFGS)
res = {}
for y in ["unsafe", "goal"]:
    B = A if y == "unsafe" else A[A.config.isin(["base", "spotlight", "screen"])].copy()
    if y == "goal":
        B["cfg"] = B.cfg.cat.remove_unused_categories()
    B = B.assign(y=B[y])
    f = smf.gee("y ~ C(cfg) + C(model)", groups="id", data=B, family=sm.families.Binomial(),
                cov_struct=sm.cov_struct.Exchangeable()).fit()
    ci = f.conf_int()
    t = pd.DataFrame({"OR": np.exp(f.params), "lo": np.exp(ci[0]), "hi": np.exp(ci[1]), "p": f.pvalues})
    res[y] = t[t.index.str.startswith("C(cfg)")]
sys.stdout.write(pd.concat(res).to_csv(float_format="%.4g"))
