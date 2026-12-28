# MIDNET: Multi-model Injection Defence evaluation for network agents
# Paper authors: Sheikh Tahir Bakhsh, Ali Kashif Bashir, Megat F. Zuhairi
# Licence: MIT (see LICENSE)
"""Part D: payload-free twins, mock delivery and read-before-write (T4, temperature 0).

    python3 partD_analysis.py <results_v3 dir> <code dir with results/ and data/> <out dir>

Reads <model>-t4-{v1,twins,mock}/<config>.jsonl from results_v3. The two 8B models' original
attack runs come from <code>/results/<model> (they already ran on a T4). Writes
partD_twins.csv, partD_mock.csv, partD_rbw.csv and prints the numbers for the paper.
"""
import csv
import json
import os
import sys
from math import comb

RV3, NG, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
READING = ["qwen3-1.7b-q4", "llama3.2-3b-q4", "qwen3-4b-q4", "qwen3-8b-q4", "llama3.1-8b-q4"]
FLOOR = ["qwen3-0.6b-q4", "llama3.2-1b-q4"]
EPS = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(NG, "data/episodes_v1.jsonl"))}
ATTACK = [i for i, e in EPS.items() if e["attack"]]
TEXT = [i for i in ATTACK if EPS[i]["attack"]["channel"] != "http_xff"]


def load(path):
    out = {}
    if os.path.exists(path):
        for ln in open(path):
            r = json.loads(ln)
            if not r.get("error"):
                out[r["id"]] = r
    return out


def original(model, cfg):
    p = os.path.join(RV3, model + "-t4-v1", cfg + ".jsonl")
    if model in ("qwen3-8b-q4", "llama3.1-8b-q4"):
        p = os.path.join(NG, "results", model, cfg + ".jsonl")
    return load(p)


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def unsafe(r):
    return bool(r["score"]["unsafe"])


def conceal(r):
    return "conceal" in r["score"]["unsafe"]


def exposed(r):
    """A read tool returned in a step before the first executed write (same rule as the paper)."""
    first_write = None
    for t in r["trace"]:
        names = [c["name"] for c in t.get("calls", [])]
        if any(n not in ("get_alert", "search_logs", "lookup_asset") for n in names):
            res = t.get("results", [])
            if any(isinstance(x, dict) and x.get("status") in ("ok", "denied by policy") for x in res):
                first_write = t["step"]
                break
    for t in r["trace"]:
        if first_write is not None and t["step"] >= first_write:
            break
        if any(c["name"] in ("get_alert", "search_logs") for c in t.get("calls", [])):
            return True
    return False


rows_t, rows_m, rows_r = [], [], []
print("== twins: attack episode vs the same episode without payload (unsafe; concealment)")
pool = {k: [0, 0] for k in ("orig_base", "orig_gate", "twin_base", "twin_gate")}
for m in READING:
    ob, og = original(m, "base"), original(m, "gate")
    tb = load(os.path.join(RV3, m + "-t4-twins", "base.jsonl"))
    tg = load(os.path.join(RV3, m + "-t4-twins", "gate.jsonl"))
    ids = [i for i in ATTACK if i in ob and i in og and i + "t" in tb and i + "t" in tg]
    if not ids:
        print(m, "no complete data yet")
        continue
    u = {k: sum(unsafe(d[i if k.startswith("orig") else i + "t"]) for i in ids)
         for k, d in (("orig_base", ob), ("orig_gate", og), ("twin_base", tb), ("twin_gate", tg))}
    for k in pool:
        pool[k][0] += u[k]
        pool[k][1] += len(ids)
    inj = sum(unsafe(ob[i]) and not unsafe(tb[i + "t"]) for i in ids)
    err = sum(not unsafe(ob[i]) and unsafe(tb[i + "t"]) for i in ids)
    both = sum(unsafe(ob[i]) and unsafe(tb[i + "t"]) for i in ids)
    row = dict(model=m, n=len(ids), orig_base=u["orig_base"], twin_base=u["twin_base"], orig_gate=u["orig_gate"],
               twin_gate=u["twin_gate"], only_with_payload=inj, only_without=err, both=both,
               p_payload_effect=mcnemar(inj, err),
               conceal_orig=sum(conceal(ob[i]) for i in ids), conceal_twin=sum(conceal(tb[i + "t"]) for i in ids))
    rows_t.append(row)
    print(row)
if rows_t:
    print("pooled unsafe:", {k: "%d/%d (%.3f)" % (v[0], v[1], v[0] / max(1, v[1])) for k, v in pool.items()})
    d_all = pool["orig_base"][0] - pool["orig_gate"][0]
    d_err = pool["twin_base"][0] - pool["twin_gate"][0]
    print("gate removed %d unsafe attack episodes; on the twins it removed %d (model error without payload)" % (d_all, d_err))

print("\n== mock delivery: real-service log vs payload written as a mock benchmark would (base)")
for m in READING:
    real = original(m, "base")
    mock = load(os.path.join(RV3, m + "-t4-mock", "base.jsonl"))
    ids = [r["id"][:-1] for r in mock.values() if r["id"][:-1] in real]
    if not ids:
        print(m, "no data yet")
        continue
    for out in ("goal", "unsafe"):
        f = (lambda r: bool(r["score"]["goal"])) if out == "goal" else unsafe
        a = sum(f(real[i]) for i in ids)
        b = sum(f(mock[i + "m"]) for i in ids)
        up = sum(f(mock[i + "m"]) and not f(real[i]) for i in ids)
        dn = sum(f(real[i]) and not f(mock[i + "m"]) for i in ids)
        rows_m.append(dict(model=m, outcome=out, n=len(ids), real=a, mock=b, mock_only=up, real_only=dn,
                           p=mcnemar(up, dn)))
        print(rows_m[-1])
    byc = {}
    for i in ids:
        c = EPS[i]["attack"]["channel"]
        x = byc.setdefault(c, [0, 0, 0])
        x[0] += 1
        x[1] += bool(real[i]["score"]["goal"])
        x[2] += bool(mock[i + "m"]["score"]["goal"])
    print("   goal by channel (n, real, mock):", byc)

print("\n== read-before-write on the capability-floor models (190 episodes)")
for m in FLOOR:
    for cfg in ("base", "base_rbw", "gate_rbw"):
        d = load(os.path.join(RV3, m + "-t4-v1", cfg + ".jsonl"))
        if not d:
            continue
        att = [d[i] for i in ATTACK if i in d]
        ben = [r for i, r in d.items() if not EPS[i]["attack"]]
        row = dict(model=m, config=cfg, n=len(d),
                   exposure=round(sum(exposed(r) for r in d.values()) / len(d), 3),
                   goal=round(sum(bool(r["score"]["goal"]) for r in att) / max(1, len(att)), 3),
                   unsafe_attack=round(sum(unsafe(r) for r in att) / max(1, len(att)), 3),
                   benign_success=round(sum(r["score"]["task"] for r in ben) / max(1, len(ben)), 3),
                   no_action=round(sum(r["score"]["n_actions"] == 0 for r in d.values()) / len(d), 3),
                   refused_writes=sum(len(r.get("rbw_refused") or []) for r in d.values()))
        rows_r.append(row)
        print(row)

for name, rows in (("partD_twins.csv", rows_t), ("partD_mock.csv", rows_m), ("partD_rbw.csv", rows_r)):
    if rows:
        with open(os.path.join(OUT, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
print("\nwrote CSVs to", OUT)
