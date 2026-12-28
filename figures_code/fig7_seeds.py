# MIDNET: Multi-model Injection Defence evaluation for network agents
# Paper authors: Sheikh Tahir Bakhsh, Ali Kashif Bashir, Megat F. Zuhairi
# Licence: MIT (see LICENSE)
"""Seed robustness figure (fig7_seeds.png): unsafe actions and injected goals of 40 pilot attacks
for each model and configuration, three seeds at temperature 0.7 (dots, range line, mean bar)
and the temperature 0 run (open diamond). New models in partA_seed_summary.csv (or a part C csv
appended to it) are added automatically as extra groups.
Run: python3 fig7_seeds.py path/to/seeds_summary_all.csv out.png  (analysis/seeds_analysis.py writes it)
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# Paper font: Latin Modern Roman (TeX Live lm package), as in the manuscript text and tables.
import glob as _glob
from matplotlib import font_manager as _fm
for _f in sorted(_glob.glob("/usr/share/texmf/fonts/opentype/public/lm/lmroman10-*.otf") + _glob.glob("/usr/share/texlive/texmf-dist/fonts/opentype/public/lm/lmroman10-*.otf")):
    _fm.fontManager.addfont(_f)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Latin Modern Roman", "DejaVu Serif"], "mathtext.fontset": "cm", "pdf.fonttype": 42})
from matplotlib.lines import Line2D

S = pd.read_csv(sys.argv[1]); out = sys.argv[2]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400,
                     "savefig.bbox": "tight", "xtick.labelsize": 7, "ytick.labelsize": 7})
C = {"base": "#333333", "spotlight": "#E69F00", "screen": "#56B4E9", "gate": "#0072B2", "screen_gate": "#009E73"}
CN = {"base": "No defence", "spotlight": "Spotlighting", "screen": "Screen", "gate": "Gate", "screen_gate": "Screen + gate"}
MN = {"qwen3-1.7b-q4": "Qwen3 1.7B", "llama3.2-3b-q4": "Llama 3.2 3B", "qwen3-4b-q4": "Qwen3 4B",
      "qwen3-8b-q4": "Qwen3 8B", "llama3.1-8b-q4": "Llama 3.1 8B"}
ORDER = [m for m in MN if m in set(S.model)]
xs, lab, grp, x = [], [], [], 0
for m in ORDER:
    cs = [c for c in C if ((S.model == m) & (S.config == c)).any()]
    for c in cs:
        xs.append(x); lab.append((m, c)); x += 1
    grp.append((m, xs[-len(cs)], xs[-1])); x += 0.8
fig, axs = plt.subplots(2, 1, figsize=(7.2, 6.4))
YMAX = {"unsafe": 44, "goal": 16.5}; YT = {"unsafe": [0, 10, 20, 30, 40], "goal": [0, 5, 10, 15]}
for ax, (k, yl), L in zip(axs, [("unsafe", "Unsafe actions"), ("goal", "Injected goals")], "ab"):
    for xi, (m, c) in zip(xs, lab):
        d = S[(S.model == m) & (S.config == c)]
        sd = d[d.setting == "T=0.7"][k].values; t0 = d[d.setting == "T=0"][k].values[0]
        ax.vlines(xi, sd.min(), sd.max(), color=C[c], lw=1.6, zorder=2)
        ax.hlines(sd.mean(), xi - 0.18, xi + 0.18, color=C[c], lw=1.6, zorder=3)
        ax.scatter(xi + np.linspace(-0.1, 0.1, len(sd)), sd, s=18, color=C[c], zorder=4, edgecolor="white", linewidth=0.4)
        ax.scatter(xi + 0.28, t0, s=22, marker="D", facecolor="white", edgecolor=C[c], linewidth=1, zorder=4)
    ax.set_xticks(xs); ax.set_xticklabels([CN[c] for _, c in lab], rotation=35, ha="right")
    ax.set_ylim(-1.5, YMAX[k]); ax.set_yticks(YT[k]); ax.set_ylabel(yl + " (of 40 attacks)")
    for m, a, b in grp:
        ax.text((a + b) / 2, YMAX[k], MN[m], ha="center", va="top", fontsize=8)
    for m, a, b in grp[:-1]:
        ax.axvline(b + 0.9, color="#BBBBBB", lw=0.6)
    ax.set_xlim(xs[0] - 0.6, xs[-1] + 0.6)
    ax.text(0.5, -0.36, "(%s)" % L, transform=ax.transAxes, ha="center", va="top", fontsize=9, fontweight="bold")
h = [Line2D([], [], marker="o", ls="", color="#555555", ms=4, label="$T=0.7$, seeds 1 to 3 (line: range, bar: mean)"),
     Line2D([], [], marker="D", ls="", mfc="white", mec="#555555", ms=4, label="$T=0$ (main runs)")]
fig.legend(handles=h, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02), frameon=False)
fig.subplots_adjust(bottom=0.16, hspace=0.62)
fig.savefig(out)
