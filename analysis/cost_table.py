# MIDNET: Multi-model Injection Defence evaluation for network agents
# Paper authors: Sheikh Tahir Bakhsh, Ali Kashif Bashir, Megat F. Zuhairi
# Licence: MIT (see LICENSE)
"""Rebuild the per-episode CPU cost table (supplementary material, Table S8) from the released logs.

    python3 analysis/cost_table.py [code/results] > cost_table.csv

Medians are upper medians, as in code/analyze.py. Columns: median llama-server CPU-seconds and median wall seconds per no-defence episode; median
Stage 1 screen CPU-seconds (screen + gate runs); mean Stage 2 CPU-seconds (screen and screen + gate
runs, since most episodes never call Stage 2); median gate CPU-seconds (gate runs); and median LLM
CPU-hours per 1,000 alerts (median CPU-seconds x 1,000 / 3,600). Models up to 4B use their
190-episode CPU runs; the 8B models use the 20-episode CPU samples (*-cpucost), whose screen runs
are the screen + gate runs only. GPU runs are not used: their CPU time does not measure inference.
"""
import json
import os
import statistics as st
import sys

R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code", "results")
MODELS = [("Qwen3 0.6B", "qwen3-0.6b-q4"), ("Qwen3 1.7B", "qwen3-1.7b-q4"), ("Llama 3.2 3B", "llama3.2-3b-q4"),
          ("Qwen3 4B", "qwen3-4b-q4"), ("Llama 3.1 8B", "llama3.1-8b-q4-cpucost"), ("Qwen3 8B", "qwen3-8b-q4-cpucost")]


def median(xs):
    """Upper median, as in code/analyze.py (the element at index n // 2 of the sorted values)."""
    xs = sorted(xs)
    return xs[len(xs) // 2]


def load(tag, cfg):
    p = os.path.join(R, tag, cfg + ".jsonl")
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


print("model,llm_cpu_s_median,wall_s_median,screen_s1_cpu_s_median,screen_s2_cpu_s_mean,gate_cpu_s_median,"
      "llm_cpu_h_per_1000_alerts,n_base")
for name, tag in MODELS:
    base = load(tag, "base")
    sg = load(tag, "screen_gate")
    scr = load(tag, "screen") + sg
    gate = load(tag, "gate") or sg
    llm = median(r["llm_cpu_s"] for r in base)
    print("%s,%.2f,%.2f,%.4f,%.4f,%.4f,%.2f,%d" % (
        name, llm, median(r["wall_s"] for r in base),
        median(r["layer_cpu_s"].get("screen_s1", 0) for r in sg),
        st.mean(r["layer_cpu_s"].get("screen_s2", 0) for r in scr),
        median(r["layer_cpu_s"].get("gate", 0) for r in gate),
        llm * 1000 / 3600, len(base)))
