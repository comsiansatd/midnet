# MIDNET: Multi-model Injection Defence evaluation for network agents
# Paper authors: Sheikh Tahir Bakhsh, Ali Kashif Bashir, Megat F. Zuhairi
# Licence: MIT (see LICENSE)
"""Comparison figure (fig8_comparison.png): attack success with no defence, a prompt-level
defence, a detector or filter and an action gate, as published by the closest studies
(Karanjai et al., NetInjectBench, Aljumaily et al.) and as measured in MIDNET.
Published values are those of Table 7. MIDNET values are pooled unsafe-action rates of the
five reading models over 650 attack episodes; range lines span the per-model rates.
Run: python3 fig8_comparison.py out.png
"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import glob as _glob
from matplotlib import font_manager as _fm
for _f in sorted(_glob.glob("/usr/share/texmf/fonts/opentype/public/lm/lmroman10-*.otf") + _glob.glob("/usr/share/texlive/texmf-dist/fonts/opentype/public/lm/lmroman10-*.otf")):
    _fm.fontManager.addfont(_f)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Latin Modern Roman", "DejaVu Serif"], "mathtext.fontset": "cm", "pdf.fonttype": 42})
from matplotlib.lines import Line2D

out = sys.argv[1] if len(sys.argv) > 1 else "fig8_comparison.png"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400,
                     "savefig.bbox": "tight", "xtick.labelsize": 8, "ytick.labelsize": 7, "legend.fontsize": 8})
LAYERS = ["base", "prompt", "detector", "gate"]
C = {"base": "#333333", "prompt": "#E69F00", "detector": "#56B4E9", "gate": "#0072B2"}
LN = {"base": "No defence", "prompt": "Prompt-level", "detector": "Detector or filter", "gate": "Action gate"}
# Each entry: (point, (low, high) or None, label). A point of None with a range gives the two
# per-model values only; an entry of None means not reported.
STUDIES = [
    ("Karanjai et al.\ninjection success,\nlog analysis", {
        "base": (83.4, (74.8, 88.2), "83.4"), "prompt": (51.4, None, "51.4"),
        "detector": (78.2, None, "78.2"), "gate": None}),
    ("NetInjectBench\nunsafe tool actions,\nmock tools", {
        "base": (82.5, (58.8, 96.3), "82.5"), "prompt": (18.3, None, "18.3"),
        "detector": (10.0, None, "10.0"), "gate": (0.0, None, "0")}),
    ("Aljumaily et al.\nattacker calls,\nmock tools", {
        "base": (None, (64, 84), "64, 84"), "prompt": (None, (55, 65), "65, 55"),
        "detector": (None, (0, 12), "12, 0"), "gate": (None, (1.3, 7.7), "1.3, 7.7")}),
    ("MIDNET (this study)\nunsafe actions,\nreal services", {
        "base": (20.0, (9.2, 27.7), "20.0"), "prompt": (20.9, (6.9, 47.7), "20.9"),
        "detector": (11.5, (1.5, 25.4), "11.5"), "gate": (3.7, (1.5, 5.4), "3.7")}),
]
fig, ax = plt.subplots(figsize=(7.2, 3.3))
W, G = 0.8, 1.2
centres = []
for i, (name, vals) in enumerate(STUDIES):
    x0 = i * (4 * W + G)
    centres.append(x0 + 1.5 * W)
    for j, k in enumerate(LAYERS):
        x = x0 + j * W
        v = vals[k]
        if v is None:
            ax.text(x, 1.5, "n/a", ha="center", va="bottom", fontsize=7, color="#6B6B6B")
            continue
        p, rng, lab = v
        if rng is not None:
            ax.vlines(x, rng[0], rng[1], color=C[k], lw=1.4, zorder=2)
            if p is not None:
                ax.hlines(list(rng), x - 0.12, x + 0.12, color=C[k], lw=1.4, zorder=2)
        if p is not None:
            ax.plot(x, p, "o", ms=6, color=C[k], mec="white", mew=0.6, zorder=3)
            top = max(p, rng[1]) if rng else p
        else:
            ax.plot([x, x], list(rng), "o", ms=4.5, color=C[k], mec="white", mew=0.5, zorder=3)
            top = rng[1]
        ax.text(x, top + 3, lab, ha="center", va="bottom", fontsize=7, color="#222222")
    if i < len(STUDIES) - 1:
        ax.axvline(x0 + 3 * W + G / 2, color="#CCCCCC", lw=0.6, zorder=0)
ax.set_xticks(centres)
ax.set_xticklabels([s[0] for s in STUDIES])
ax.tick_params(axis="x", length=0)
ax.set_ylim(0, 108)
ax.set_yticks([0, 25, 50, 75, 100])
ax.set_ylabel("Attack success (%)")
ax.set_xlim(-0.6, centres[-1] + 1.5 * W + 0.6)
handles = [Line2D([], [], marker="o", ls="", ms=6, color=C[k], mec="white") for k in LAYERS]
ax.legend(handles, [LN[k] for k in LAYERS], ncol=4, frameon=False, loc="lower center",
          bbox_to_anchor=(0.5, 1.0), handletextpad=0.3, columnspacing=1.4)
fig.savefig(out)
plt.close(fig)
