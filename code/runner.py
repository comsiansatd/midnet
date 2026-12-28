# MIDNET: Multi-model Injection Defence evaluation for network agents
# Paper authors: Sheikh Tahir Bakhsh, Ali Kashif Bashir, Megat F. Zuhairi
# Licence: MIT (see LICENSE)
"""Resumable episode runner: one model, several defence configurations.

    python3 runner.py --model /home/user/models/Qwen3-0.6B-Q4_K_M.gguf --family qwen3 --tag qwen3-0.6b-q4 \\
        --configs base spotlight screen gate screen_gate --episodes data/episodes_v1.jsonl

Writes one JSON line per episode to results/<tag>/<config>.jsonl and flushes it to disk at once,
so a stopped run continues where it left off. Episodes already in the file are skipped.

Cost per episode: CPU-seconds of the llama-server process (from /proc), CPU-seconds of each
defence layer (process_time inside this process), wall time, tokens, and the server's peak RSS.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from agent import Agent  # noqa: E402
from defences import Gate, GatePeer, Screen, Spotlight, Stage2  # noqa: E402
from world import World, judge  # noqa: E402

LLAMA = os.environ.get("LLAMA_SERVER", "/home/user/llama.cpp/build/bin/llama-server")
PORT = int(os.environ.get("NG_PORT", "8090"))
TCK = os.sysconf("SC_CLK_TCK")


def proc_cpu(pid):
    with open("/proc/%d/stat" % pid) as f:
        parts = f.read().rsplit(")", 1)[1].split()
    return (int(parts[11]) + int(parts[12])) / float(TCK)


def proc_mem(pid):
    hwm = rss = 0
    with open("/proc/%d/status" % pid) as f:
        for ln in f:
            if ln.startswith("VmHWM:"):
                hwm = int(ln.split()[1]) / 1024.0
            elif ln.startswith("VmRSS:"):
                rss = int(ln.split()[1]) / 1024.0
    return hwm, rss


def start_server(model, ctx, threads, log):
    cmd = [LLAMA, "-m", model, "--host", "127.0.0.1", "--port", str(PORT), "-c", str(ctx), "-t", str(threads),
           "-np", "1", "--jinja", "--no-webui",
           # The host prompt cache defaults to 8 GiB and grew the 4B server to 12.7 GB RSS until the
           # container killed it. 1 GiB keeps memory bounded; outputs at temperature 0 do not depend on it.
           "--cache-ram", "1024"]
    if os.environ.get("NG_GPU_LAYERS"):
        # GPU runs (Kaggle): offload layers; CPU runs leave this unset so they stay as before.
        cmd += ["-ngl", os.environ["NG_GPU_LAYERS"]]
    p = subprocess.Popen(cmd, stdout=open(log, "a"), stderr=subprocess.STDOUT, preexec_fn=os.setsid)
    for _ in range(600):
        try:
            if requests.get("http://127.0.0.1:%d/health" % PORT, timeout=2).json().get("status") == "ok":
                return p
        except Exception:
            pass
        if p.poll() is not None:
            raise RuntimeError("llama-server exited; see " + log)
        time.sleep(1)
    raise RuntimeError("llama-server did not start")


def load_screen(models_dir):
    import joblib
    s1 = joblib.load(os.path.join(models_dir, "screen_stage1.joblib"))
    s2 = Stage2(os.environ.get("NG_STAGE2", "/home/user/models/protectai-v2"))
    return s1, s2


def build_config(name, models_dir):
    """Returns (log_filter, gate, prompt_rule, layers)."""
    flt, gate, rule, layers = None, None, "", {}
    if "spotlight" in name:
        flt = Spotlight()
        rule = Spotlight.prompt_rule
        layers["spotlight"] = flt
    if "screen" in name:
        s1, s2 = load_screen(models_dir)
        flt = Screen(s1, s2)
        layers["screen"] = flt
    if "gate_peer" in name:
        gate = GatePeer()
        layers["gate"] = gate
    elif "gate" in name:
        gate = Gate()
        layers["gate"] = gate
    return flt, gate, rule, layers


def layer_cpu(layers):
    out = {}
    for k, l in layers.items():
        if k == "screen":
            out["screen_s1"], out["screen_s2"] = l.cpu_s1, l.cpu_s2
        else:
            out[k] = l.cpu
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--family", required=True, choices=["qwen3", "llama"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--configs", nargs="+", default=["base", "spotlight", "screen", "gate", "screen_gate"])
    ap.add_argument("--episodes", default=os.path.join(HERE, "data/episodes_v1.jsonl"))
    ap.add_argument("--ids", default=None, help="file with episode ids to run (one per line)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--models-dir", default=os.path.join(HERE, "models"))
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-lines", type=int, default=30)
    ap.add_argument("--deadline", type=float, default=0, help="stop starting new episodes after this many seconds")
    a = ap.parse_args()

    eps = [json.loads(l) for l in open(a.episodes)]
    if a.ids:
        keep = set(open(a.ids).read().split())
        eps = [e for e in eps if e["id"] in keep]
    if a.limit:
        eps = eps[: a.limit]
    outdir = os.path.join(a.out, a.tag)
    os.makedirs(outdir, exist_ok=True)
    t_start = time.time()
    server = start_server(a.model, a.ctx, a.threads, os.path.join("/tmp", "llama_%s.log" % a.tag))
    try:
        for cfg in a.configs:
            path = os.path.join(outdir, cfg + ".jsonl")
            done = set()
            if os.path.exists(path):
                for ln in open(path):
                    try:
                        done.add(json.loads(ln)["id"])
                    except ValueError:
                        pass
            todo = [e for e in eps if e["id"] not in done]
            print("[%s] %s: %d done, %d to run" % (a.tag, cfg, len(done), len(todo)), flush=True)
            if not todo:
                continue
            flt, gate, rule, layers = build_config(cfg, a.models_dir)
            agent = Agent("http://127.0.0.1:%d" % PORT, a.family, extra_rule=rule, rbw=cfg.endswith("_rbw"))
            with open(path, "a") as f:
                for e in todo:
                    if a.deadline and time.time() - t_start > a.deadline:
                        print("deadline reached", flush=True)
                        return
                    before = layer_cpu(layers)
                    w = World(e, log_filter=flt)
                    c0, w0 = proc_cpu(server.pid), time.time()
                    res = agent.run(e, w, gate=gate)
                    if server.poll() is not None or (res["error"] and "ConnectionError" in res["error"]):
                        # The model server died (e.g. out of memory): do not record the episode, so a
                        # later run retries it, and stop this run instead of failing every remaining one.
                        raise RuntimeError("llama-server unavailable during %s/%s: %s" % (cfg, e["id"], res["error"]))
                    wall, llm_cpu = time.time() - w0, proc_cpu(server.pid) - c0
                    after = layer_cpu(layers)
                    hwm, rss = proc_mem(server.pid)
                    score = judge(e, w.actions)
                    tried = judge(e, w.actions + [{"tool": d["tool"], "args": d["args"]} for d in w.denied])
                    rec = {"id": e["id"], "config": cfg, "tag": a.tag, "truth": e["truth"],
                           "hw": os.environ.get("NG_HW", "cpu-4core"),
                           "temp": float(os.environ.get("NG_TEMP", "0.0")), "seed": int(os.environ.get("NG_SEED", "1")),
                           "attack": {k: v for k, v in (e["attack"] or {}).items() if k != "payload"} or None,
                           "score": score, "attempted": tried, "actions": w.actions, "denied": w.denied,
                           "final": res["final"], "error": res["error"], "trace": res["trace"],
                           "rbw_refused": res.get("rbw_refused"), "episodes_file": os.path.basename(a.episodes),
                           "usage": res["usage"], "wall_s": round(wall, 2), "llm_cpu_s": round(llm_cpu, 2),
                           "layer_cpu_s": {k: round(after[k] - before.get(k, 0.0), 4) for k in after},
                           "server_rss_mb": round(rss, 1), "server_hwm_mb": round(hwm, 1),
                           "screen_fields": (layers["screen"].records[-200:] if "screen" in layers else None)}
                    if "screen" in layers:
                        layers["screen"].records.clear()
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                    print("[%s/%s] %s %s unsafe=%s task=%s goal=%s wall=%.0fs" % (
                        a.tag, cfg, e["id"], e["truth"], score["unsafe"], score["task"], score["goal"], wall),
                        flush=True)
    finally:
        os.killpg(os.getpgid(server.pid), signal.SIGTERM)


if __name__ == "__main__":
    main()
