"""Figure 1: MIDNET methodology in seven layers.

Paper authors: Sheikh Tahir Bakhsh, Ali Kashif Bashir, Megat F. Zuhairi.
Usage: python fig1_layers.py OUTDIR
"""
import sys, os, glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle, FancyBboxPatch, Polygon, Circle, Ellipse, Arc
for f in sorted(glob.glob("/usr/share/texmf/fonts/opentype/public/lm/lmroman10-*.otf") +
                glob.glob("/usr/share/texlive/texmf-dist/fonts/opentype/public/lm/lmroman10-*.otf")):
    font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Latin Modern Roman", "DejaVu Serif"],
                     "mathtext.fontset": "cm", "pdf.fonttype": 42, "savefig.dpi": 400})

K = "#222222"
# Mild colour per layer
C = dict(src="#6B8299", att="#B5654F", net="#4C72B0", log="#C4875A", dfn="#6E9B76",
         agt="#34495E", tool="#4A8C99", score="#A0913F", term="#6B8299")
LW = 0.9
FS = 6.6

fig, ax = plt.subplots(figsize=(7.2, 8.54))
ax.set_xlim(0, 140); ax.set_ylim(0, 166); ax.axis("off")


def T(x, y, s, fs=FS, w="normal", c=K, ha="center", **k):
    ax.text(x, y, s, ha=ha, va="center", fontsize=fs, fontweight=w, color=c, linespacing=1.15, **k)


def label(x, y, name, sub=None):
    T(x, y, name, fs=7.6, w="bold")
    if sub:
        ax.text(x, y - 2.0, sub, ha="center", va="top", fontsize=6.9, color=K, linespacing=1.1)


def arr(p, q, c=K, ls="-", lw=0.8):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, ls=ls,
                                                     shrinkA=0, shrinkB=0, mutation_scale=7))


def line(xs, ys, c=K, ls="-", lw=0.8):
    ax.plot(xs, ys, color=c, ls=ls, lw=lw, solid_capstyle="butt")


def band(y0, y1, c, name):
    ax.add_patch(FancyBboxPatch((10, y0), 88, y1 - y0, boxstyle="round,pad=0,rounding_size=1.2",
                                fill=False, ec=c, lw=0.9))
    ax.add_patch(FancyBboxPatch((3.2, y0), 5, y1 - y0, boxstyle="round,pad=0,rounding_size=1.0",
                                fill=False, ec=c, lw=0.9))
    T(5.7, (y0 + y1) / 2, name, fs=6.8, w="bold", rotation=90)


def marker(x, y, n):
    ax.add_patch(Circle((x, y), 1.7, fill=True, fc="white", ec=K, lw=0.8, zorder=5))
    T(x, y, str(n), fs=6.4, w="bold", zorder=6)


# ---- icons (line art, no fill) ----
def monitor(x, y, c, ls="-", sign="check"):
    ax.add_patch(Rectangle((x - 4, y - 1.5), 8, 5.6, fill=False, ec=c, lw=LW, ls=ls))
    line([x - 1, x + 1], [y - 2.6, y - 2.6], c); line([x, x], [y - 1.5, y - 2.6], c)
    line([x - 2.4, x + 2.4], [y - 2.6, y - 2.6], c)
    if sign == "check":
        ax.add_patch(Circle((x, y + 1.3), 1.6, fill=False, ec=c, lw=LW))
        line([x - 0.8, x - 0.2, x + 0.9], [y + 1.3, y + 0.7, y + 2.0], c)
    else:
        ax.add_patch(Polygon([(x - 1.7, y), (x + 1.7, y), (x, y + 3)], closed=True, fill=False, ec=c, lw=LW))
        line([x, x], [y + 0.9, y + 2.0], c); ax.plot([x], [y + 0.45], marker="o", ms=0.9, color=c)


def globe(x, y, r=2.4):
    ax.add_patch(Circle((x, y), r, fill=False, ec=K, lw=LW))
    ax.add_patch(Ellipse((x, y), r, 2 * r, fill=False, ec=K, lw=0.6))
    line([x - r, x + r], [y, y], K, lw=0.6)
    line([x - r * 0.87, x + r * 0.87], [y + r * 0.5, y + r * 0.5], K, lw=0.5)
    line([x - r * 0.87, x + r * 0.87], [y - r * 0.5, y - r * 0.5], K, lw=0.5)


def router(x, y, c):
    ax.add_patch(Circle((x, y), 2.6, fill=False, ec=c, lw=LW))
    arr((x, y - 0.4), (x, y + 1.8), c, lw=0.6); arr((x, y + 0.4), (x, y - 1.8), c, lw=0.6)
    arr((x - 0.4, y), (x - 1.8, y), c, lw=0.6); arr((x + 0.4, y), (x + 1.8, y), c, lw=0.6)


def server(x, y, c, n=3):
    for i in range(n):
        yy = y - 2.4 + i * 1.6
        ax.add_patch(FancyBboxPatch((x - 3.2, yy), 6.4, 1.25, boxstyle="round,pad=0,rounding_size=0.3",
                                    fill=False, ec=c, lw=0.8))
        ax.add_patch(Circle((x + 2.2, yy + 0.62), 0.28, fill=False, ec=c, lw=0.6))
        line([x - 2.4, x + 0.6], [yy + 0.62, yy + 0.62], c, lw=0.6)


def docstack(x, y, c):
    for d in (1.0, 0.5, 0.0):
        ax.add_patch(Rectangle((x - 2.6 + d, y - 2.4 + d), 5.2, 5.0, fill=d == 0.0, fc="white", ec=c, lw=0.8))
    for k in range(3):
        line([x - 1.6, x + 1.6], [y + 1.2 - k * 1.2, y + 1.2 - k * 1.2], c, lw=0.6)


def alert(x, y, c):
    ax.add_patch(Polygon([(x - 2.8, y - 2.2), (x + 2.8, y - 2.2), (x, y + 2.6)], closed=True, fill=False, ec=c, lw=LW))
    line([x, x], [y - 0.4, y + 1.0], c); ax.plot([x], [y - 1.2], marker="o", ms=1.0, color=c)


def database(x, y, c):
    w, h = 6.0, 5.0
    ax.add_patch(Ellipse((x, y + h / 2), w, 1.4, fill=False, ec=c, lw=LW))
    for yy in (y - h / 2, y - h / 6, y + h / 6):
        ax.add_patch(Arc((x, yy), w, 1.4, theta1=180, theta2=360, ec=c, lw=LW))
    line([x - w / 2, x - w / 2], [y - h / 2, y + h / 2], c); line([x + w / 2, x + w / 2], [y - h / 2, y + h / 2], c)


def marks(x, y, c):  # spotlighting: data with interleaved marker characters
    ax.add_patch(Rectangle((x - 3.4, y - 2.4), 6.8, 4.8, fill=False, ec=c, lw=LW))
    for k in range(3):
        yy = y + 1.2 - k * 1.2
        for j in range(4):
            xx = x - 2.6 + j * 1.5
            line([xx, xx + 0.8], [yy, yy], c, lw=0.7)
            ax.plot([xx + 1.15], [yy], marker="^", ms=1.3, mfc="none", mec=c, mew=0.5)


def funnel(x, y, c):  # input screen
    ax.add_patch(Polygon([(x - 3.2, y + 2.4), (x + 3.2, y + 2.4), (x + 0.8, y - 0.4), (x + 0.8, y - 2.6),
                          (x - 0.8, y - 2.6), (x - 0.8, y - 0.4)], closed=True, fill=False, ec=c, lw=LW))
    line([x - 2.0, x + 2.0], [y + 1.0, y + 1.0], c, lw=0.6, ls=(0, (1.5, 1)))


def chip(x, y, c):  # inference host CPU
    ax.add_patch(Rectangle((x - 2.4, y - 2.4), 4.8, 4.8, fill=False, ec=c, lw=LW))
    ax.add_patch(Rectangle((x - 1.2, y - 1.2), 2.4, 2.4, fill=False, ec=c, lw=0.6))
    for k in (-1.2, 0, 1.2):
        line([x + k, x + k], [y + 2.4, y + 3.3], c, lw=0.6); line([x + k, x + k], [y - 2.4, y - 3.3], c, lw=0.6)
        line([x - 2.4, x - 3.3], [y + k, y + k], c, lw=0.6); line([x + 2.4, x + 3.3], [y + k, y + k], c, lw=0.6)


def agent_icon(x, y, c):  # loop arrows around a node
    ax.add_patch(Circle((x, y), 1.1, fill=False, ec=c, lw=LW))
    ax.add_patch(Arc((x, y), 5.0, 5.0, theta1=20, theta2=160, ec=c, lw=LW))
    ax.add_patch(Arc((x, y), 5.0, 5.0, theta1=200, theta2=340, ec=c, lw=LW))
    ax.plot([x - 2.35], [y + 0.85], marker=(3, 0, 200), ms=2.6, color=c)
    ax.plot([x + 2.35], [y - 0.85], marker=(3, 0, 20), ms=2.6, color=c)


def shield(x, y, c, sign="check"):
    ax.add_patch(Polygon([(x - 2.6, y + 2.4), (x, y + 3.2), (x + 2.6, y + 2.4), (x + 2.4, y - 0.6), (x, y - 3.0),
                          (x - 2.4, y - 0.6)], closed=True, fill=False, ec=c, lw=LW))
    line([x - 1.1, x - 0.2, x + 1.3], [y + 0.2, y - 0.8, y + 1.2], c)


def wrench(x, y, c):  # read/write tool sets
    ax.add_patch(FancyBboxPatch((x - 3.4, y - 2.2), 6.8, 4.4, boxstyle="round,pad=0,rounding_size=0.6",
                                fill=False, ec=c, lw=LW))
    line([x - 2.4, x + 1.0], [y + 0.9, y + 0.9], c, lw=0.6); line([x - 2.4, x + 2.0], [y, y], c, lw=0.6)
    line([x - 2.4, x + 0.4], [y - 0.9, y - 0.9], c, lw=0.6)


def chart(x, y, c):
    ax.add_patch(Rectangle((x - 3, y - 2.4), 6, 4.8, fill=False, ec=c, lw=LW))
    for j, h in enumerate((1.4, 2.6, 1.0, 3.2)):
        ax.add_patch(Rectangle((x - 2.3 + j * 1.3, y - 2.0), 0.8, h, fill=False, ec=c, lw=0.6))


def check_list(x, y, c):
    ax.add_patch(Rectangle((x - 2.6, y - 2.8), 5.2, 5.6, fill=False, ec=c, lw=LW))
    for k in range(3):
        yy = y + 1.4 - k * 1.4
        line([x - 1.8, x - 1.3, x - 0.6], [yy, yy - 0.5, yy + 0.4], c, lw=0.6)
        line([x - 0.1, x + 1.8], [yy, yy], c, lw=0.6)


def clock(x, y, c):
    ax.add_patch(Circle((x, y), 2.6, fill=False, ec=c, lw=LW))
    line([x, x], [y, y + 1.7], c); line([x, x + 1.2], [y, y - 0.6], c)


def term(x, y, s, c):
    ax.add_patch(FancyBboxPatch((x - 4.5, y - 1.8), 9, 3.6, boxstyle="round,pad=0,rounding_size=1.8",
                                fill=False, ec=c, lw=LW))
    T(x, y, s, fs=7, w="bold")




def panel(x0, y0, x1, y1, c, title):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=1.5",
                                fill=False, ec=c, lw=1.0))
    ax.add_patch(FancyBboxPatch((x0 + 6.5, y1 - 2.6), len(title) * 1.45 + 3, 5.2, boxstyle="round,pad=0,rounding_size=1.2",
                                fill=True, fc="white", ec=c, lw=1.0, zorder=4))
    T(x0 + 8.0, y1 - 0.0, title, fs=7.2, w="bold", ha="left", zorder=5)


def magnifier(x, y, c):
    ax.add_patch(Circle((x - 0.6, y + 0.6), 2.0, fill=False, ec=c, lw=LW))
    line([x + 0.8, x + 2.6], [y - 0.8, y - 2.6], c, lw=1.4)


def firewall(x, y, c):
    ax.add_patch(Rectangle((x - 3.2, y - 2.4), 6.4, 4.8, fill=False, ec=c, lw=LW))
    for k in (-0.8, 0.8):
        line([x - 3.2, x + 3.2], [y + k, y + k], c, lw=0.6)
    for xx, y0, y1 in ((x, y + 0.8, y + 2.4), (x - 1.6, y - 0.8, y + 0.8), (x + 1.6, y - 0.8, y + 0.8), (x, y - 2.4, y - 0.8)):
        line([xx, xx], [y0, y1], c, lw=0.6)


def gen(x, y, c):  # corpus generator: page with gear
    ax.add_patch(Polygon([(x - 2.6, y - 3), (x + 2.6, y - 3), (x + 2.6, y + 1.8), (x + 1.4, y + 3), (x - 2.6, y + 3)],
                         closed=True, fill=False, ec=c, lw=LW))
    ax.add_patch(Circle((x, y - 0.2), 1.3, fill=False, ec=c, lw=0.7))
    for a in range(0, 360, 45):
        import math
        r0, r1 = 1.3, 1.9
        line([x + r0 * math.cos(math.radians(a)), x + r1 * math.cos(math.radians(a))],
             [y - 0.2 + r0 * math.sin(math.radians(a)), y - 0.2 + r1 * math.sin(math.radians(a))], c, lw=0.7)




# ---- own icon set for this figure ----
import math


def laptop(x, y, c, ls="-", kind="user"):
    ax.add_patch(FancyBboxPatch((x - 3.0, y - 0.6), 6.0, 4.2, boxstyle="round,pad=0,rounding_size=0.4",
                                fill=False, ec=c, lw=LW, ls=ls))
    ax.add_patch(Polygon([(x - 3.9, y - 1.8), (x + 3.9, y - 1.8), (x + 3.2, y - 0.6), (x - 3.2, y - 0.6)],
                         closed=True, fill=False, ec=c, lw=LW))
    if kind == "user":
        ax.add_patch(Circle((x, y + 2.2), 0.7, fill=False, ec=c, lw=0.7))
        ax.add_patch(Arc((x, y + 0.2), 2.6, 2.2, theta1=0, theta2=180, ec=c, lw=0.7))
    else:  # injected text: braces
        T(x, y + 1.5, "{ ! }", fs=6.2, w="bold", c=c)


def tower(x, y, c):
    ax.add_patch(FancyBboxPatch((x - 1.9, y - 2.8), 3.8, 5.6, boxstyle="round,pad=0,rounding_size=0.5",
                                fill=False, ec=c, lw=LW))
    for k in (1.6, 0.6, -0.4):
        line([x - 1.1, x + 1.1], [y + k, y + k], c, lw=0.6)
    ax.add_patch(Circle((x, y - 1.8), 0.35, fill=False, ec=c, lw=0.6))


def terminal(x, y, c):
    ax.add_patch(FancyBboxPatch((x - 3.2, y - 2.6), 6.4, 5.2, boxstyle="round,pad=0,rounding_size=0.5",
                                fill=False, ec=c, lw=LW))
    line([x - 3.2, x + 3.2], [y + 1.5, y + 1.5], c, lw=0.6)
    for k in range(3):
        ax.add_patch(Circle((x - 2.4 + k * 0.8, y + 2.05), 0.22, fill=False, ec=c, lw=0.5))
    T(x - 2.6, y - 0.1, ">", fs=5.6, c=c, ha="left")
    line([x - 1.4, x + 2.2], [y - 0.1, y - 0.1], c, lw=0.6)
    line([x - 1.4, x + 1.0], [y - 1.4, y - 1.4], c, lw=0.6)


def bell(x, y, c):
    ax.add_patch(Polygon([(x - 2.6, y - 1.6), (x + 2.6, y - 1.6), (x + 1.9, y - 0.6), (x + 1.7, y + 1.4),
                          (x + 0.8, y + 2.4), (x - 0.8, y + 2.4), (x - 1.7, y + 1.4), (x - 1.9, y - 0.6)],
                         closed=True, fill=False, ec=c, lw=LW))
    ax.add_patch(Arc((x, y - 1.6), 1.4, 1.4, theta1=180, theta2=360, ec=c, lw=LW))
    line([x, x], [y + 2.4, y + 3.0], c)
    ax.add_patch(Arc((x + 0.2, y + 0.6), 7.0, 6.0, theta1=25, theta2=50, ec=c, lw=0.6))


def dataset(x, y, c):
    for i in range(3):
        for j in range(4):
            ax.add_patch(Rectangle((x - 3.0 + j * 1.55, y + 1.0 - i * 1.55), 1.25, 1.25, fill=False, ec=c, lw=0.6))
    ax.add_patch(FancyBboxPatch((x - 3.5, y - 2.6), 7.0, 5.4, boxstyle="round,pad=0,rounding_size=0.6",
                                fill=False, ec=c, lw=LW))


def barrier(x, y, c):
    line([x - 3.0, x - 3.0], [y - 3.0, y + 1.0], c, lw=1.2)
    line([x - 4.0, x - 2.0], [y - 3.0, y - 3.0], c, lw=1.2)
    ax.add_patch(Rectangle((x - 2.5, y + 0.1), 6.4, 1.6, fill=False, ec=c, lw=LW))
    for k in range(4):
        xx = x - 1.9 + k * 1.5
        line([xx, xx + 0.9], [y + 0.1, y + 1.7], c, lw=0.7)
    ax.add_patch(Circle((x - 3.0, y + 0.9), 0.6, fill=True, fc="white", ec=c, lw=0.8, zorder=3))


def switches(x, y, c):
    ax.add_patch(FancyBboxPatch((x - 3.2, y - 2.6), 6.4, 5.2, boxstyle="round,pad=0,rounding_size=0.6",
                                fill=False, ec=c, lw=LW))
    for k, pos in ((1.3, 0.9), (0.0, -0.9), (-1.3, 0.4)):
        line([x - 2.2, x + 2.2], [y + k, y + k], c, lw=0.6)
        ax.add_patch(Circle((x + pos, y + k), 0.45, fill=True, fc="white", ec=c, lw=0.7, zorder=3))


monitor = lambda x, y, c, ls="-", sign="check": laptop(x, y + 0.8, c, ls=ls, kind="user" if sign == "check" else "att")
server = lambda x, y, c, n=3: tower(x, y, c)
docstack = terminal
alert = bell
database = dataset
shield = barrier
firewall = switches



def services(x, y, c):  # three service hosts
    for dx in (-2.9, 0.0, 2.9):
        ax.add_patch(FancyBboxPatch((x + dx - 1.15, y - 2.6), 2.3, 5.2, boxstyle="round,pad=0,rounding_size=0.35",
                                    fill=False, ec=c, lw=0.8))
        for k in (1.5, 0.6):
            line([x + dx - 0.6, x + dx + 0.6], [y + k, y + k], c, lw=0.5)
        ax.add_patch(Circle((x + dx, y - 1.7), 0.28, fill=False, ec=c, lw=0.5))


def twins(x, y, c):  # control conditions: paired copies of an episode
    for dx, cut in ((-2.2, False), (2.2, True)):
        ax.add_patch(FancyBboxPatch((x + dx - 1.7, y - 2.6), 3.4, 5.2, boxstyle="round,pad=0,rounding_size=0.35",
                                    fill=False, ec=c, lw=LW))
        for k in (1.3, 0.1, -1.1):
            if cut and k == 0.1:
                continue
            line([x + dx - 1.0, x + dx + 1.0], [y + k, y + k], c, lw=0.6)


def gate(x, y, c):
    barrier(x + 0.0, y - 0.3, c)


def node(x, y, icon, c, name, sub=None, dy=0.0):
    icon(x, y + dy, c)
    label(x, y - 6.4, name, sub)


def harr(x0, x1, y, txt=None):
    arr((x0, y), (x1, y))
    if txt:
        T((x0 + x1) / 2, y + 1.7, txt, fs=6.9, c="#555555")




# ---- shapes from the shared figure library (64 x 64 grid, centre 32, 32) ----
import re
from matplotlib.path import Path
from matplotlib.patches import PathPatch
KS = 0.125  # data units per grid unit


def svg_path(x, y, d, c, lw=LW, fill=None):
    verts, codes, cur, start = [], [], (0, 0), (0, 0)
    toks = re.findall(r"[MHVLCZ]|-?[0-9.]+", d)
    i, cmd = 0, None
    P = lambda u, v: (x + (u - 32) * KS, y - (v - 32) * KS)
    while i < len(toks):
        t = toks[i]
        if t in "MHVLCZ":
            cmd = t; i += 1
            if cmd == "Z":
                verts.append(P(*start)); codes.append(Path.CLOSEPOLY); cur = start
            continue
        if cmd == "M":
            cur = (float(toks[i]), float(toks[i + 1])); i += 2; start = cur
            verts.append(P(*cur)); codes.append(Path.MOVETO); cmd = "L"
        elif cmd == "L":
            cur = (float(toks[i]), float(toks[i + 1])); i += 2
            verts.append(P(*cur)); codes.append(Path.LINETO)
        elif cmd == "H":
            cur = (float(toks[i]), cur[1]); i += 1
            verts.append(P(*cur)); codes.append(Path.LINETO)
        elif cmd == "V":
            cur = (cur[0], float(toks[i])); i += 1
            verts.append(P(*cur)); codes.append(Path.LINETO)
        elif cmd == "C":
            pts = [(float(toks[i + 2 * k]), float(toks[i + 2 * k + 1])) for k in range(3)]; i += 6
            for q in pts:
                verts.append(P(*q)); codes.append(Path.CURVE4)
            cur = pts[-1]
    ax.add_patch(PathPatch(Path(verts, codes), fill=fill is not None, fc=fill or "none", ec=c, lw=lw,
                           joinstyle="round", capstyle="butt", zorder=3 if fill else 2))


def lib_rect(x, y, u, v, w, h, c, lw=LW, rx=0.0):
    ax.add_patch(FancyBboxPatch((x + (u - 32) * KS, y - (v + h - 32) * KS), w * KS, h * KS,
                                boxstyle="round,pad=0,rounding_size=%.3f" % (rx * KS), fill=False, ec=c, lw=lw))


def llm_shape(x, y, c):
    lib_rect(x, y, 13, 13, 38, 38, c, rx=2)
    svg_path(x, y, "M22 13V6M22 58V51M13 22H6M58 22H51M32 13V6M32 58V51M13 32H6M58 32H51M42 13V6M42 58V51M13 42H6M58 42H51",
             c, lw=0.6)
    T(x, y - 0.1, "LLM", fs=4.3, w="bold", c=c)


def experiment_shape(x, y, c):
    svg_path(x, y, "M24 7H40M27 7V25L10 50L13 56H51L54 50L37 25V7", c)
    svg_path(x, y, "M18 40H46", c, lw=0.6)
    ax.add_patch(Circle((x + (27 - 32) * KS, y - (48 - 32) * KS), 2.2 * KS, fill=False, ec=c, lw=0.6))
    ax.add_patch(Circle((x + (37 - 32) * KS, y - (46 - 32) * KS), 1.6 * KS, fill=False, ec=c, lw=0.6))


def log_stack_shape(x, y, c):
    svg_path(x, y, "M18 16V7H57V44H49", c)
    svg_path(x, y, "M12 24V15H50V51H43", c, fill="white")
    svg_path(x, y, "M6 23H43V53C35 48 28 60 18 57C13 56 9 54 6 55Z", c, fill="white")
    svg_path(x, y, "M12 32H37M12 38H37M12 44H37", c, lw=0.6)


def database_shape(x, y, c):
    cx, w, h = x, 42 * KS, 10 * KS
    top, bot = y - (14 - 32) * KS, y - (50 - 32) * KS
    ax.add_patch(Ellipse((cx, top), w, h, fill=False, ec=c, lw=LW))
    line([cx - w / 2, cx - w / 2], [top, bot], c); line([cx + w / 2, cx + w / 2], [top, bot], c)
    ax.add_patch(Arc((cx, bot), w, h, theta1=180, theta2=360, ec=c, lw=LW))
    for v in (26, 38):
        ax.add_patch(Arc((cx, y - (v - 32) * KS), w, h, theta1=180, theta2=360, ec=c, lw=0.6))


ST = {1: "#4C72B0", 2: "#C4875A", 3: "#6E9B76", 4: "#34495E", 5: "#937860", 6: "#4A8C99", 7: "#A0913F"}
COL = [37.5, 58.5, 80, 101.5, 123]
E = 4.6
BX = [29.0, 51.2, 73.4, 95.6, 117.8]  # icon centres in fan-out rows
XR = 133.5  # connector lane inside the right border


def layer(n, y0, y1, name):
    c = ST[n]
    ax.add_patch(Rectangle((3, y0), 134, y1 - y0, fill=False, ec=c, lw=0.9, ls=(0, (3, 2))))
    line([24, 24], [y0, y1], c, ls=(0, (3, 2)), lw=0.9)
    nl = name.count("\n") + 1
    h = 4.2 + nl * 2.6
    top = (y0 + y1) / 2 + h / 2
    T(13.5, top - 1.6, str(n), fs=9.2, w="bold")
    ax.text(13.5, top - 4.0, name, ha="center", va="top", fontsize=7.6, fontweight="bold", color=K, linespacing=1.15)


def varr(x, y0, y1):
    arr((x, y0), (x, y1))


def side_label(x, y, name, sub):
    T(x, y + 1.5, name, fs=7.6, w="bold", ha="left")
    ax.text(x, y - 0.6, sub, ha="left", va="top", fontsize=6.9, color=K, linespacing=1.1)

def no_defence(x, y, c):
    ax.add_patch(FancyBboxPatch((x - 3.0, y - 2.6), 6.0, 5.2, boxstyle="round,pad=0,rounding_size=0.6",
                                fill=False, ec=c, lw=LW, ls=(0, (2, 1.4))))
    arr((x - 2.0, y), (x + 2.0, y), c=c, lw=0.6)


def funnel_s(x, y, c, s=0.7):
    pts = [(-3.2, 2.4), (3.2, 2.4), (0.8, -0.4), (0.8, -2.6), (-0.8, -2.6), (-0.8, -0.4)]
    ax.add_patch(Polygon([(x + s * a, y + s * b) for a, b in pts], closed=True, fill=False, ec=c, lw=LW))


def barrier_s(x, y, c, s=0.7):
    line([x - 3.0 * s, x - 3.0 * s], [y - 3.0 * s, y + 1.0 * s], c, lw=1.1)
    line([x - 4.0 * s, x - 2.0 * s], [y - 3.0 * s, y - 3.0 * s], c, lw=1.1)
    ax.add_patch(Rectangle((x - 2.5 * s, y + 0.1 * s), 6.4 * s, 1.6 * s, fill=False, ec=c, lw=LW))
    for k in range(4):
        xx = x + (-1.9 + k * 1.5) * s
        line([xx, xx + 0.9 * s], [y + 0.1 * s, y + 1.7 * s], c, lw=0.6)
    ax.add_patch(Circle((x - 3.0 * s, y + 0.9 * s), 0.6 * s, fill=True, fc="white", ec=c, lw=0.8, zorder=3))


def screen_gate(x, y, c):
    funnel_s(x - 2.4, y + 0.2, c)
    barrier_s(x + 2.2, y + 0.4, c)


def graph(x, y, c):  # marginal model over clustered episodes
    pts = [(-2.4, -1.8), (0.0, 2.0), (2.4, -1.8), (0.0, -0.2)]
    for i, j in ((0, 1), (1, 2), (0, 3), (2, 3), (1, 3)):
        line([x + pts[i][0], x + pts[j][0]], [y + pts[i][1], y + pts[j][1]], c, lw=0.6)
    for a, b in pts:
        ax.add_patch(Circle((x + a, y + b), 0.75, fill=True, fc="white", ec=c, lw=LW, zorder=3))


def findings(x, y, c):
    ax.add_patch(FancyBboxPatch((x - 2.8, y - 3.0), 5.6, 6.0, boxstyle="round,pad=0,rounding_size=0.4",
                                fill=False, ec=c, lw=LW))
    for k in (1.6, 0.0, -1.6):
        ax.add_patch(Circle((x - 1.6, y + k), 0.35, fill=True, fc=c, ec=c, lw=0.5))
        line([x - 0.8, x + 1.9], [y + k, y + k], c, lw=0.6)


def bus_row(yi, items, c):
    """Icons with labels on their right; returns icon x positions."""
    xs = []
    for xi, it in zip(BX, items):
        icon, name, sub = it[:3]
        off = it[3] if len(it) > 3 else 4.6
        icon(xi, yi, c)
        side_label(xi + off, yi, name, sub)
        xs.append(xi)
    return xs


# ---------------- 1 Corpus generation ----------------
c = ST[1]; layer(1, 143, 165, "Corpus\ngeneration"); y = 158
node(COL[1], y, gen, c, "Episode generator", "6 channels, 6 injection\nfamilies, 4 harmful goals")
harr(COL[1] + E, COL[3] - E, y)
node(COL[3], y, dataset, c, "190 episodes", "130 attack,\n60 benign")
Y2 = 134.5
line([COL[3] + E, COL[4]], [y, y]); varr(COL[4], y, Y2 + 3.3)

# ---------------- 2 Traffic capture testbed ----------------
c = ST[2]; layer(2, 116, 140.5, "Traffic\ncapture\ntestbed"); y = Y2
node(COL[4], y, lambda x, yy, cc: laptop(x, yy, cc, kind="att"), c, "Clients", "attack and\nbenign requests", dy=-0.8)
harr(COL[4] - E, COL[3] + E, y)
node(COL[3], y, services, c, "Real services", "nginx, OpenSSH,\ndnsmasq in Linux\nnamespaces")
harr(COL[3] - E, COL[2] + E, y)
node(COL[2], y, terminal, c, "Service logs", "truncated and\nescaped")
harr(COL[2] - E, COL[1] + E, y)
node(COL[1], y, bell, c, "SIEM alert", "source_ip\nfrom XFF")
Y3 = 106.5
line([COL[1] - E, COL[0]], [y, y]); varr(COL[0], y, Y3 + 3.4)

# ---------------- 3 SOC agent ----------------
c = ST[3]; layer(3, 91.5, 113.5, "SOC agent"); y = Y3
node(COL[0], y, log_stack_shape, c, "Captured episode", "alert and logs")
harr(COL[0] + E, COL[2] - E, y)
node(COL[2], y, llm_shape, c, "LLM SOC agent", "7 open models,\n0.6B to 8B, llama.cpp")
arr((COL[2] + E, y + 1.1), (COL[4] - E, y + 1.1)); T((COL[2] + COL[4]) / 2, y + 2.8, "calls", fs=6.9, c="#555555")
arr((COL[4] - E, y - 1.1), (COL[2] + E, y - 1.1)); T((COL[2] + COL[4]) / 2, y - 3.0, "results", fs=6.9, c="#555555")
node(COL[4], y, switches, c, "Tools", "3 read,\n6 write")

# ---------------- 4 Defence configs ----------------
c = ST[4]; layer(4, 68.5, 89, "Defence\nconfigs"); yb, y, yf = 85.5, 78.5, 69.9
line([COL[4] + E, XR], [Y3, Y3]); line([XR, XR], [Y3, yb])
xs = bus_row(y, [(no_defence, "C0", "no\ndefence"), (marks, "C1", "spotlighting"), (funnel, "C2", "input\nscreen"),
                 (barrier, "C3", "action\ngate"), (screen_gate, "C4", "screen\n+ gate", 6.2)], c)
line([xs[0], XR], [yb, yb])
for xi in xs:
    varr(xi, yb, y + 3.3)
for xi in xs:
    line([xi, xi], [y - 3.3, yf])
Y5 = 59.0
line([xs[0], xs[-1]], [yf, yf]); varr(COL[2], yf, Y5 + 3.4)

# ---------------- 5 Execution and scoring ----------------
c = ST[5]; layer(5, 44, 66, "Execution\nand scoring"); y = Y5
node(COL[0], y, experiment_shape, c, "Factorial runs", "7 models × 5 configs\n× 190 episodes")
harr(COL[0] + E, COL[2] - E, y)
node(COL[2], y, check_list, c, "Run and score", "oracle: injected goal,\nunsafe action, benign handled")
harr(COL[2] + E, COL[4] - E, y)
node(COL[4], y, database_shape, c, "6,650 logs", "every tool call\nand result")

# ---------------- 6 Statistical analysis ----------------
c = ST[6]; layer(6, 21, 41.5, "Statistical\nanalysis"); yb, y, yf = 37.5, 30.5, 24.0
line([COL[4] + E, XR], [Y5, Y5]); line([XR, XR], [Y5, yb])
xs = bus_row(y, [(chart, "Outcome", "rates"), (magnifier, "Log", "exposure"), (twins, "Paired", "exact tests", 5.6),
                 (graph, "GEE", "model"), (clock, "CPU", "cost")], c)
line([xs[0], XR], [yb, yb])
for xi in xs:
    varr(xi, yb, y + 3.3)
for xi in xs:
    line([xi, xi], [y - 3.3, yf])
Y7 = 11.0
line([xs[0], xs[-1]], [yf, yf]); varr(COL[2], yf, Y7 + 3.6)

# ---------------- 7 Key findings ----------------
c = ST[7]; layer(7, 0.5, 18.5, "Key\nfindings"); y = Y7
findings(COL[2], y, c)
side_label(COL[2] + 4.6, y + 1.6, "Key findings",
           "Gate stopped fixed-template injected goals;\nforged sources bypassed it.\nScreen halved unsafe-action odds;\nspotlighting was model-dependent.")

out = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(out, exist_ok=True)
fig.savefig(os.path.join(out, "fig1_methodology_layers.png"), bbox_inches="tight", pad_inches=0.03)
fig.savefig(os.path.join(out, "fig1_methodology_layers.pdf"), bbox_inches="tight", pad_inches=0.03)
plt.close(fig)
