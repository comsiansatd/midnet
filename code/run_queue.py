# MIDNET: Multi-model Injection Defence evaluation for network agents
# Paper authors: Sheikh Tahir Bakhsh, Ali Kashif Bashir, Megat F. Zuhairi
# Licence: MIT (see LICENSE)
"""Run the job queue for a fixed time budget, then stop cleanly. Safe to call again and again.

    python3 run_queue.py --budget 560          # run for at most ~9 minutes
    python3 run_queue.py --status              # print progress per job

queue.json lists jobs in order. Each job is one model with its configurations and an optional
episode-id file. The runner skips episodes already written, so every call picks up where the
last one stopped. Progress goes to results/progress.json.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.environ.get("MIDNET_MODELS", "/home/user/models")


def count(path):
    return sum(1 for _ in open(path)) if os.path.exists(path) else 0


def job_progress(job, n_by_ids):
    n_eps = n_by_ids[job.get("ids") or "all"]
    done = {c: count(os.path.join(HERE, "results", job["tag"], c + ".jsonl")) for c in job["configs"]}
    return n_eps, done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=560)
    ap.add_argument("--queue", default=os.path.join(HERE, "queue.json"))
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    q = json.load(open(a.queue))
    eps_file = os.path.join(HERE, q["episodes"])
    n_all = count(eps_file)
    n_by_ids = {"all": n_all}
    for j in q["jobs"]:
        if j.get("ids"):
            n_by_ids[j["ids"]] = len(open(os.path.join(HERE, j["ids"])).read().split())
    prog = []
    for j in q["jobs"]:
        n, done = job_progress(j, n_by_ids)
        prog.append({"tag": j["tag"], "episodes": n, "done": done, "complete": all(v >= n for v in done.values())})
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), "jobs": prog},
              open(os.path.join(HERE, "results", "progress.json"), "w"), indent=1)
    if a.status:
        for p in prog:
            print(p["tag"], p["episodes"], p["done"], "COMPLETE" if p["complete"] else "")
        return
    import fcntl
    lock = open("/tmp/midnet_queue.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another run_queue is already running; exiting")
        return
    t0 = time.time()
    for j, p in zip(q["jobs"], prog):
        if p["complete"]:
            continue
        left = a.budget - (time.time() - t0)
        if left < 60:
            break
        cmd = [sys.executable, os.path.join(HERE, "runner.py"), "--model", os.path.join(MODELS, j["model"]),
               "--family", j["family"], "--tag", j["tag"], "--configs"] + j["configs"] + [
               "--episodes", eps_file, "--deadline", str(max(0, left - 45))]
        if j.get("ids"):
            cmd += ["--ids", os.path.join(HERE, j["ids"])]
        print("RUN", j["tag"], "budget %.0fs" % left, flush=True)
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        tail = [ln for ln in r.stdout.splitlines() if ln.startswith("[") or "Error" in ln or "deadline" in ln]
        print("\n".join(tail[-6:]), flush=True)
        if r.returncode != 0:
            print("runner exit", r.returncode, r.stdout[-1500:], flush=True)
            break
        n, done = job_progress(j, n_by_ids)
        if not all(v >= n for v in done.values()):
            break   # deadline hit inside this job


if __name__ == "__main__":
    main()
