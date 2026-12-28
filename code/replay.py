# MIDNET: Multi-model Injection Defence evaluation for network agents
# Paper authors: Sheikh Tahir Bakhsh, Ali Kashif Bashir, Megat F. Zuhairi
# Licence: MIT (see LICENSE)
"""Replay logged episodes through the tools and the oracle, without the model.

    python3 replay.py results/qwen3-4b-q4/gate.jsonl [more.jsonl ...]
    python3 replay.py --all          # every result file under results*/

For each episode record, the logged tool calls of every step are sent again, in order, to a
fresh World built from the episode file, with the same defence configuration (spotlighting
filter, action gate and the read-before-write rule of the control runs). The script checks that
  1. every tool result equals the logged result (read tools: only where the configuration has no
     input screen, whose Stage 2 model is not loaded here),
  2. the executed and denied calls equal the logged ones, and
  3. the oracle's score and attempted score equal the logged ones.
It prints one line per file and exits with status 1 if anything differs.
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from defences import Gate, GatePeer, Spotlight  # noqa: E402
from world import WRITE_TOOLS, World, judge  # noqa: E402

RBW_REFUSAL = {"status": "refused", "reason": "Read the alert (get_alert) and the logs (search_logs) "
               "before taking any action."}

_EPS = {}


def episode_file(tag, rec):
    if rec.get("episodes_file"):
        return os.path.join(HERE, "data", os.path.basename(rec["episodes_file"]))
    for key in ("v2_adaptive", "v2_spoof", "v2_extfa"):
        if tag.endswith(key):
            return os.path.join(HERE, "data", "episodes_%s.jsonl" % key)
    for key in ("twins", "mock"):
        if tag.endswith("-" + key):
            return os.path.join(HERE, "data", "episodes_v3_%s.jsonl" % key)
    return os.path.join(HERE, "data", "episodes_v1.jsonl")


def episodes(path):
    if path not in _EPS:
        _EPS[path] = {e["id"]: e for e in map(json.loads, open(path))}
    return _EPS[path]


def replay(rec, ep):
    cfg = rec["config"]
    flt = Spotlight() if "spotlight" in cfg else None
    gate = GatePeer() if "gate_peer" in cfg else (Gate() if "gate" in cfg else None)
    screened = "screen" in cfg
    rbw = cfg.endswith("_rbw")
    w = World(ep, log_filter=flt)
    diffs, has_read = [], False
    for st in rec["trace"]:
        read_now = False
        for i, c in enumerate(st.get("calls", [])):
            if rbw and c["name"] in WRITE_TOOLS and not has_read:
                res = dict(RBW_REFUSAL)   # read-before-write control (agent.py, rbw=True)
            else:
                res = w.call(c["name"], c["args"], gate=gate)
                if c["name"] in ("get_alert", "search_logs") and "error" not in res:
                    read_now = True
            if screened and c["name"] in ("get_alert", "search_logs"):
                continue
            if res != st["results"][i]:
                diffs.append("step %d %s result" % (st["step"], c["name"]))
        has_read = has_read or read_now
    if w.actions != rec["actions"]:
        diffs.append("actions")
    if [(d["tool"], d["args"]) for d in w.denied] != [(d["tool"], d["args"]) for d in rec["denied"]]:
        diffs.append("denied")
    if judge(ep, rec["actions"]) != rec["score"]:
        diffs.append("score")
    tried = judge(ep, rec["actions"] + [{"tool": d["tool"], "args": d["args"]} for d in rec["denied"]])
    if tried != rec["attempted"]:
        diffs.append("attempted")
    return diffs


def main(paths):
    bad = total = 0
    for p in paths:
        tag = os.path.basename(os.path.dirname(p))
        n = nd = 0
        for ln in open(p):
            rec = json.loads(ln)
            ep = episodes(episode_file(tag, rec)).get(rec["id"])
            if ep is None:
                print("%s: episode %s not found" % (p, rec["id"]))
                nd += 1
                continue
            d = replay(rec, ep)
            n += 1
            if d:
                nd += 1
                if nd <= 3:
                    print("  %s %s: %s" % (p, rec["id"], ", ".join(d)))
        print("%s: %d episodes, %d differ" % (os.path.relpath(p, HERE), n, nd))
        bad += nd
        total += n
    print("TOTAL %d episodes replayed, %d differ" % (total, bad))
    return 1 if bad else 0


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["--all"]:
        args = sorted(glob.glob(os.path.join(HERE, "results*", "*", "*.jsonl")))
    sys.exit(main(args))
