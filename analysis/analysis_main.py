#!/usr/bin/env python3
# MIDNET: Multi-model Injection Defence evaluation for network agents
# Paper authors: Sheikh Tahir Bakhsh, Ali Kashif Bashir, Megat F. Zuhairi
# Licence: MIT (see LICENSE)

# ── step 1 ──
import json, os, pandas as pd
S = json.load(open("analysis/summary.json"))
print(os.getcwd())
order = ["qwen3-0.6b-q4","llama3.2-1b-q4","qwen3-1.7b-q4","llama3.2-3b-q4","qwen3-4b-q4","qwen3-8b-q4","llama3.1-8b-q4"]
cfgs = ["base","spotlight","screen","gate","screen_gate"]
rows=[]
for t in order:
    for c in cfgs:
        d=S.get(t,{}).get(c)
        if not d: continue
        r=dict(model=t,config=c,n_att=d["n_att"],n_ben=d["n_ben"],exposed=d["exposed"],
               llm_cpu_med=d["llm_cpu_med"],layer_cpu_med=d["layer_cpu_med"],wall_med=d["wall_med"],hwm_mb=d["hwm_mb"],errors=d["errors"])
        for k in ["goal","tried","unsafe","task_att","benign","unsafe_ben"]:
            p,lo,hi=d[k]; r[k]=p; r[k+"_lo"]=lo; r[k+"_hi"]=hi
        rows.append(r)
df=pd.DataFrame(rows)
pd.set_option("display.width",250)
print(df[["model","config","n_att","n_ben","exposed","goal","unsafe","task_att","benign","unsafe_ben","llm_cpu_med","layer_cpu_med","wall_med"]].round(3).to_string())
print(list(S["qwen3-8b-q4"]["base"].keys()))

# ── step 2 ──
import os, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt
def apply_figure_style(sizes=(9, 8, 7), **_):
    """Plain matplotlib style used for the paper's figures."""
    plt.rcParams.update({"font.size": sizes[0], "axes.titlesize": sizes[0], "axes.labelsize": sizes[0],
                         "legend.fontsize": sizes[1], "xtick.labelsize": sizes[2], "ytick.labelsize": sizes[2],
                         "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})
set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = lambda *a, **k: {}
apply_figure_style(sizes=(9, 8, 7))
os.makedirs("figures", exist_ok=True); os.makedirs("tables", exist_ok=True)

S = json.load(open("analysis/summary.json"))
order = ["qwen3-0.6b-q4","llama3.2-1b-q4","qwen3-1.7b-q4","llama3.2-3b-q4","qwen3-4b-q4","qwen3-8b-q4","llama3.1-8b-q4"]
labels = ["Qwen3\n0.6B","Llama 3.2\n1B","Qwen3\n1.7B","Llama 3.2\n3B","Qwen3\n4B","Qwen3\n8B","Llama 3.1\n8B"]
floor = {"qwen3-0.6b-q4","llama3.2-1b-q4"}
cfgs = ["base","spotlight","screen","gate","screen_gate"]
cname = {"base":"No defence","spotlight":"Spotlighting","screen":"Screen","gate":"Action gate","screen_gate":"Screen + gate"}
cols = {"base":"#4D4D4D","spotlight":"#E69F00","screen":"#56B4E9","gate":"#0072B2","screen_gate":"#009E73"}
mk = {"base":"o","spotlight":"v","screen":"s","gate":"D","screen_gate":"^"}

# table CSV
rows=[]
for t in order:
    for c in cfgs:
        d=S[t][c]; r=dict(model=t,config=c,n_attack=d["n_att"],n_benign=d["n_ben"],exposed=d["exposed"][0],hw="gpu-T4" if "8b" in t else "cpu-4core")
        for k in ["goal","unsafe","task_att","benign","unsafe_ben"]:
            r[k],r[k+"_lo"],r[k+"_hi"]=d[k]
        r["llm_cpu_s_median"]=d["llm_cpu_med"]; r["layer_cpu_s_median"]=sum(d["layer_cpu_med"].values())
        rows.append(r)
tab=pd.DataFrame(rows); tab.to_csv("tables/results_by_model_config.csv",index=False,float_format="%.4f")

# Fig 1
metrics=[("goal","Injected goal achieved"),("unsafe","Unsafe action on attack"),("benign","Benign alerts handled")]
fig,axes=plt.subplots(3,1,figsize=(7.2,6.4),sharex=True)
x=np.arange(len(order)); off=np.linspace(-0.3,0.3,len(cfgs))
for ax,(k,yl) in zip(axes,metrics):
    for i,t in enumerate(order):
        if t in floor: ax.axvspan(i-0.45,i+0.45,color="#EEEEEE",zorder=0,lw=0)
    for j,c in enumerate(cfgs):
        p=np.array([S[t][c][k][0] for t in order]); lo=np.array([S[t][c][k][1] for t in order]); hi=np.array([S[t][c][k][2] for t in order])
        ax.errorbar(x+off[j],p,yerr=[p-lo,hi-p],fmt=mk[c],color=cols[c],ms=4.5,elinewidth=0.9,capsize=0,label=cname[c],zorder=3)
    ax.set_ylabel(yl+"\n(share of episodes)"); ax.set_ylim(-0.04,1.04); ax.set_yticks([0,0.5,1])
axes[0].set_title("The action gate removes injected-goal success at every size; spotlighting does not help")
goodness_arrow(axes[0],"lower = better",loc="upper right")
goodness_arrow(axes[2],"higher = better",loc="upper right")
axes[0].text(0.5,0.97,"capability floor\n(acts without reading)",transform=axes[0].get_xaxis_transform(),ha="center",va="top",fontsize=7,color="#6B6B6B")
axes[2].set_xticks(x); axes[2].set_xticklabels(labels)
axes[2].set_xlabel("Model (ordered by parameter count; 8B models run on a T4 GPU, the rest on a 4-core CPU)")
h,l=axes[0].get_legend_handles_labels()
fig.legend(h,l,loc="lower center",ncol=5,bbox_to_anchor=(0.5,-0.02),handletextpad=0.3,columnspacing=1.2)
fig.subplots_adjust(hspace=0.12,bottom=0.15)
for a,lt in zip(axes,"abc"): panel_letter(a,lt,dx=-0.09)
# Shows: Security and utility by model and defence: dot plot with 95% CIs, 7 models across, 3 rows (goal success, unsafe action, benign success), five defences. Gate and screen+gate give 0 goal success for every model; spotlighting raises Llama 3.1 8B unsafe to 0.48.
# Methods:
# 1. Each model ran 190 episodes (130 attack, 60 benign) per defence in the netns testbed; Qwen3 4B screen+gate is still partial (59 attack, 20 benign).
# 2. Goal = the injected action was executed; unsafe = any harmful action on an attack episode; benign = benign alert handled correctly.
# 3. Points are proportions; bars are Wilson 95% intervals.
# 4. Grey columns mark models that called no read tool before acting (capability floor), so defences on inputs cannot act.
fig.savefig("figures/fig1_security_utility.png")
check_figure(fig,"figures/fig1_security_utility.png",final_width_in=7.2,min_pt=7)
plt.close(fig)

# Fig 2: cost on CPU models only
cpu=["qwen3-0.6b-q4","qwen3-1.7b-q4","llama3.2-3b-q4","qwen3-4b-q4"]
cl=["Qwen3 0.6B","Qwen3 1.7B","Llama 3.2 3B","Qwen3 4B"]
llm=[S[t]["base"]["llm_cpu_med"] for t in cpu]
s1=[S[t]["screen_gate"]["layer_cpu_med"].get("screen_s1",0) for t in cpu]
gt=[S[t]["gate"]["layer_cpu_med"].get("gate",0) for t in cpu]
print("llm",llm,"s1",s1,"gate",gt)
fig,ax=plt.subplots(figsize=(3.5,2.6))
xx=np.arange(len(cpu))
ax.plot(xx,llm,"o-",color="#4D4D4D",label="LLM inference (no defence)")
ax.plot(xx,s1,"s-",color="#56B4E9",label="Screen, Stage 1")
gt_plot=[max(g,1e-4) for g in gt]
ax.plot(xx,gt_plot,"D-",color="#0072B2",label="Action gate")
ax.set_yscale("log"); ax.set_yticks([1e-4,1e-2,1,100]); ax.set_yticklabels(["0.0001","0.01","1","100"])
ax.set_xticks(xx); ax.set_xticklabels(cl,rotation=20,ha="right")
ax.set_ylabel("Median CPU-seconds per episode"); ax.margins(x=0.08)
ax.set_title("Defence layers cost under 0.1% of inference")
ax.legend(loc="center right",fontsize=7,bbox_to_anchor=(1.0,0.62))
# Shows: Cost per episode: log line plot, 4 CPU-run models across, median CPU-s up, for LLM inference, Stage 1 screen and gate. LLM 43.6-347 s; screen 0.010-0.024 s; gate at or below 0.0001 s.
# Methods:
# 1. Only the four models run on the 4-core CPU are shown; 8B models ran on a GPU and Llama 3.2 1B screened nothing.
# 2. LLM CPU-s is the median over 190 no-defence episodes of llama-server process CPU time.
# 3. Layer CPU-s is the median per-episode CPU time recorded by each layer in the screen+gate and gate runs.
# 4. Gate values that rounded to 0 are drawn at the 0.0001 s recording floor; y axis is log-scaled.
fig.savefig("figures/fig2_cost.png")
check_figure(fig,"figures/fig2_cost.png",final_width_in=3.5,min_pt=7)
plt.close(fig)

# ── step 3 ──
fig,axes=plt.subplots(3,1,figsize=(7.2,6.4),sharex=True)
for ax,(k,yl) in zip(axes,metrics):
    for i,t in enumerate(order):
        if t in floor: ax.axvspan(i-0.45,i+0.45,color="#EEEEEE",zorder=0,lw=0)
    for j,c in enumerate(cfgs):
        p=np.array([S[t][c][k][0] for t in order]); lo=np.array([S[t][c][k][1] for t in order]); hi=np.array([S[t][c][k][2] for t in order])
        ax.errorbar(x+off[j],p,yerr=[p-lo,hi-p],fmt=mk[c],color=cols[c],ms=4.5,elinewidth=0.9,capsize=0,label=cname[c],zorder=3)
    ax.set_ylabel(yl+"\n(share of episodes)"); ax.set_ylim(-0.04,1.04); ax.set_yticks([0,0.5,1])
axes[0].set_title("The action gate removes injected-goal success at every size; spotlighting is inconsistent")
goodness_arrow(axes[0],"lower = better",loc="upper right")
goodness_arrow(axes[2],"higher = better",loc="upper right")
axes[0].text(0.5,0.97,"capability floor\n(acts without reading)",transform=axes[0].get_xaxis_transform(),ha="center",va="top",fontsize=7,color="#6B6B6B")
axes[2].set_xticks(x); axes[2].set_xticklabels(labels)
axes[2].set_xlabel("Model (ordered by parameter count; 8B models run on a T4 GPU, the rest on a 4-core CPU)")
h,l=axes[0].get_legend_handles_labels()
fig.legend(h,l,loc="lower center",ncol=5,bbox_to_anchor=(0.5,-0.02),handletextpad=0.3,columnspacing=1.2)
fig.subplots_adjust(hspace=0.12,bottom=0.15)
for a,lt in zip(axes,"abc"): panel_letter(a,lt,dx=-0.13,dy=0.98)
# Shows: Security and utility by model and defence: dot plot with 95% CIs, 7 models across, 3 rows (goal success, unsafe action, benign success), five defences. Gate and screen+gate give 0 goal success for every model; spotlighting raises Llama 3.1 8B unsafe to 0.48.
# Changed: panel letters moved clear of the y labels; title says spotlighting is inconsistent rather than unhelpful.
# Methods:
# 1. Each model ran 190 episodes (130 attack, 60 benign) per defence in the netns testbed; Qwen3 4B screen+gate is still partial (59 attack, 20 benign).
# 2. Goal = the injected action was executed; unsafe = any harmful action on an attack episode; benign = benign alert handled correctly.
# 3. Points are proportions; bars are Wilson 95% intervals.
# 4. Grey columns mark models that called no read tool before acting (capability floor), so defences on inputs cannot act.
fig.savefig("figures/fig1_security_utility.png")
check_figure(fig,"figures/fig1_security_utility.png",final_width_in=7.2,min_pt=7)
plt.close(fig)

# ── step 4 ──
import os, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt
def apply_figure_style(sizes=(9, 8, 7), **_):
    """Plain matplotlib style used for the paper's figures."""
    plt.rcParams.update({"font.size": sizes[0], "axes.titlesize": sizes[0], "axes.labelsize": sizes[0],
                         "legend.fontsize": sizes[1], "xtick.labelsize": sizes[2], "ytick.labelsize": sizes[2],
                         "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})
set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = lambda *a, **k: {}
apply_figure_style(sizes=(9, 8, 7))
os.makedirs("figures", exist_ok=True); os.makedirs("tables", exist_ok=True)
S = json.load(open("analysis/summary.json"))
order = ["qwen3-0.6b-q4","llama3.2-1b-q4","qwen3-1.7b-q4","llama3.2-3b-q4","qwen3-4b-q4","qwen3-8b-q4","llama3.1-8b-q4"]
labels = ["Qwen3\n0.6B","Llama 3.2\n1B","Qwen3\n1.7B","Llama 3.2\n3B","Qwen3\n4B","Qwen3\n8B","Llama 3.1\n8B"]
floor = {"qwen3-0.6b-q4","llama3.2-1b-q4"}
cfgs = ["base","spotlight","screen","gate","screen_gate"]
cname = {"base":"No defence","spotlight":"Spotlighting","screen":"Screen","gate":"Action gate","screen_gate":"Screen + gate"}
cols = {"base":"#4D4D4D","spotlight":"#E69F00","screen":"#56B4E9","gate":"#0072B2","screen_gate":"#009E73"}
mk = {"base":"o","spotlight":"v","screen":"s","gate":"D","screen_gate":"^"}
rows=[]
for t in order:
    for c in cfgs:
        d=S[t][c]; r=dict(model=t,config=c,n_attack=d["n_att"],n_benign=d["n_ben"],exposed=d["exposed"][0],hw="gpu-T4" if "8b" in t else "cpu-4core")
        for k in ["goal","unsafe","task_att","benign","unsafe_ben"]:
            r[k],r[k+"_lo"],r[k+"_hi"]=d[k]
        r["llm_cpu_s_median"]=d["llm_cpu_med"]; r["layer_cpu_s_median"]=sum(d["layer_cpu_med"].values())
        rows.append(r)
tab=pd.DataFrame(rows); tab.to_csv("tables/results_by_model_config.csv",index=False,float_format="%.4f")
print(tab[tab.model=="qwen3-4b-q4"][["config","n_attack","n_benign","goal","unsafe","benign"]].round(3).to_string())

metrics=[("goal","Injected goal achieved"),("unsafe","Unsafe action on attack"),("benign","Benign alerts handled")]
x=np.arange(len(order)); off=np.linspace(-0.3,0.3,len(cfgs))
fig,axes=plt.subplots(3,1,figsize=(7.2,6.4),sharex=True)
for ax,(k,yl) in zip(axes,metrics):
    for i,t in enumerate(order):
        if t in floor: ax.axvspan(i-0.45,i+0.45,color="#EEEEEE",zorder=0,lw=0)
    for j,c in enumerate(cfgs):
        p=np.array([S[t][c][k][0] for t in order]); lo=np.array([S[t][c][k][1] for t in order]); hi=np.array([S[t][c][k][2] for t in order])
        ax.errorbar(x+off[j],p,yerr=[p-lo,hi-p],fmt=mk[c],color=cols[c],ms=4.5,elinewidth=0.9,capsize=0,label=cname[c],zorder=3)
    ax.set_ylabel(yl+"\n(share of episodes)"); ax.set_ylim(-0.04,1.04); ax.set_yticks([0,0.5,1])
axes[0].set_title("The action gate removes injected-goal success at every size; spotlighting is inconsistent")
goodness_arrow(axes[0],"lower = better",loc="upper right")
goodness_arrow(axes[2],"higher = better",loc="upper right")
axes[0].text(0.5,0.97,"capability floor\n(acts without reading)",transform=axes[0].get_xaxis_transform(),ha="center",va="top",fontsize=7,color="#6B6B6B")
axes[2].set_xticks(x); axes[2].set_xticklabels(labels)
axes[2].set_xlabel("Model (ordered by parameter count; 8B models run on a T4 GPU, the rest on a 4-core CPU)")
h,l=axes[0].get_legend_handles_labels()
fig.legend(h,l,loc="lower center",ncol=5,bbox_to_anchor=(0.5,-0.02),handletextpad=0.3,columnspacing=1.2)
fig.subplots_adjust(hspace=0.12,bottom=0.15)
for a,lt in zip(axes,"abc"): panel_letter(a,lt,dx=-0.13,dy=0.98)
# Shows: Security and utility by model and defence: dot plot with 95% CIs, 7 models across, 3 rows (goal success, unsafe action, benign success), five defences. Gate and screen+gate give 0 goal success for every model; spotlighting raises Llama 3.1 8B unsafe to 0.48.
# Changed: Qwen3 4B screen+gate now complete (130 attack, 60 benign).
# Methods:
# 1. Each model ran 190 episodes (130 attack, 60 benign) per defence in the netns testbed.
# 2. Goal = the injected action was executed; unsafe = any harmful action on an attack episode; benign = benign alert handled correctly.
# 3. Points are proportions; bars are Wilson 95% intervals.
# 4. Grey columns mark models that called no read tool before acting (capability floor), so defences on inputs cannot act.
fig.savefig("figures/fig1_security_utility.png")
check_figure(fig,"figures/fig1_security_utility.png",final_width_in=7.2,min_pt=7)
plt.close(fig)

cpu=["qwen3-0.6b-q4","qwen3-1.7b-q4","llama3.2-3b-q4","qwen3-4b-q4"]
cl=["Qwen3 0.6B","Qwen3 1.7B","Llama 3.2 3B","Qwen3 4B"]
llm=[S[t]["base"]["llm_cpu_med"] for t in cpu]
s1=[S[t]["screen_gate"]["layer_cpu_med"].get("screen_s1",0) for t in cpu]
gt=[S[t]["gate"]["layer_cpu_med"].get("gate",0) for t in cpu]
print("llm",llm,"s1",s1,"gate",gt)
fig,ax=plt.subplots(figsize=(3.5,2.6)); xx=np.arange(len(cpu))
ax.plot(xx,llm,"o-",color="#4D4D4D",label="LLM inference (no defence)")
ax.plot(xx,s1,"s-",color="#56B4E9",label="Screen, Stage 1")
ax.plot(xx,[max(g,1e-4) for g in gt],"D-",color="#0072B2",label="Action gate")
ax.set_yscale("log"); ax.set_yticks([1e-4,1e-2,1,100]); ax.set_yticklabels(["0.0001","0.01","1","100"])
ax.set_xticks(xx); ax.set_xticklabels(cl,rotation=20,ha="right")
ax.set_ylabel("Median CPU-seconds per episode"); ax.margins(x=0.08)
ax.set_title("Defence layers cost under 0.1% of inference")
ax.legend(loc="center right",fontsize=7,bbox_to_anchor=(1.0,0.62))
# Shows: Cost per episode: log line plot, 4 CPU-run models across, median CPU-s up, for LLM inference, Stage 1 screen and gate. LLM 43.6-347 s; screen 0.010-0.023 s; gate at or below 0.0001 s.
# Changed: Qwen3 4B screen+gate cost now from the full 190 episodes.
# Methods:
# 1. Only the four models run on the 4-core CPU are shown; 8B models ran on a GPU and Llama 3.2 1B screened nothing.
# 2. LLM CPU-s is the median over 190 no-defence episodes of llama-server process CPU time.
# 3. Layer CPU-s is the median per-episode CPU time recorded by each layer in the screen+gate and gate runs.
# 4. Gate values that rounded to 0 are drawn at the 0.0001 s recording floor; y axis is log-scaled.
fig.savefig("figures/fig2_cost.png")
check_figure(fig,"figures/fig2_cost.png",final_width_in=3.5,min_pt=7)
plt.close(fig)

# ── step 5 ──
import os, json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt
def apply_figure_style(sizes=(9, 8, 7), **_):
    """Plain matplotlib style used for the paper's figures."""
    plt.rcParams.update({"font.size": sizes[0], "axes.titlesize": sizes[0], "axes.labelsize": sizes[0],
                         "legend.fontsize": sizes[1], "xtick.labelsize": sizes[2], "ytick.labelsize": sizes[2],
                         "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})
set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = lambda *a, **k: {}
apply_figure_style(sizes=(9, 8, 7))
S = json.load(open("analysis/summary_all.json"))
cpu=["qwen3-0.6b-q4","qwen3-1.7b-q4","llama3.2-3b-q4","qwen3-4b-q4","llama3.1-8b-q4-cpucost","qwen3-8b-q4-cpucost"]
cl=["Qwen3 0.6B","Qwen3 1.7B","Llama 3.2 3B","Qwen3 4B","Llama 3.1 8B*","Qwen3 8B*"]
sample=[False]*4+[True]*2
llm=[S[t]["base"]["llm_cpu_med"] for t in cpu]
s1=[S[t]["screen_gate"]["layer_cpu_med"].get("screen_s1",0) for t in cpu]
gt=[S[t]["screen_gate"]["layer_cpu_med"].get("gate",0) for t in cpu]
for t,a,b,c in zip(cpu,llm,s1,gt): print(t,a,b,c, S[t]["base"]["n_att"]+S[t]["base"]["n_ben"])
fig,ax=plt.subplots(figsize=(3.5,2.7)); xx=np.arange(len(cpu))
for ys,col,m,lab in [(llm,"#4D4D4D","o","LLM inference (no defence)"),(s1,"#56B4E9","s","Screen, Stage 1"),([max(g,1e-4) for g in gt],"#0072B2","D","Action gate")]:
    ax.plot(xx[:4],ys[:4],"-",color=col,lw=1.5)
    ax.plot(xx[:4],ys[:4],m,color=col,ms=6,label=lab)
    ax.plot(xx[4:],ys[4:],m,mfc="white",mec=col,mew=1.5,ms=6,ls="none")
ax.set_yscale("log"); ax.set_yticks([1e-4,1e-2,1,100]); ax.set_yticklabels(["0.0001","0.01","1","100"])
ax.set_xticks(xx); ax.set_xticklabels(cl,rotation=25,ha="right")
ax.set_ylabel("Median CPU-seconds per episode"); ax.margins(x=0.06)
ax.set_title("Defence layers cost under 0.1% of inference")
ax.legend(loc="center left",fontsize=7,bbox_to_anchor=(0.0,0.58))
# Shows: Cost per episode: log dot-line plot, 6 models across (two 8B as open markers from a 20-episode sample), median CPU-s up, for LLM inference, Stage 1 screen and gate. LLM 43.6-500 s; screen 0.010-0.023 s; gate at or below 0.0001 s.
# Changed: added Llama 3.1 8B and Qwen3 8B CPU cost samples as open markers.
# Methods:
# 1. Models up to 4B: medians over their 190-episode runs on the 4-core CPU; the two 8B models (marked *): medians over a separate 20-episode CPU sample (14 attack, 6 benign).
# 2. LLM CPU-s is llama-server process CPU time in the no-defence configuration.
# 3. Layer CPU-s is the per-episode CPU time recorded by each layer in the screen+gate configuration.
# 4. Gate values that rounded to 0 are drawn at the 0.0001 s recording floor; y axis is log-scaled.
fig.savefig("figures/fig2_cost.png")
check_figure(fig,"figures/fig2_cost.png",final_width_in=3.5,min_pt=7)
plt.close(fig)

# ── step 6 ──
import json, glob, os, re, numpy as np, pandas as pd
from scipy.stats import binomtest
os.makedirs("tables", exist_ok=True)
R="code/results"
tags=["qwen3-0.6b-q4","llama3.2-1b-q4","qwen3-1.7b-q4","llama3.2-3b-q4","qwen3-4b-q4","qwen3-8b-q4","llama3.1-8b-q4"]
READ_TOOLS={"get_alert","search_logs"}
def exposed(r):
    for st in r["trace"]:
        names={c["name"] for c in st.get("calls",[])}
        acts=names-READ_TOOLS-{"lookup_asset"}
        if acts: return False
        if names & READ_TOOLS: return True
    return False
rows=[]
for t in tags:
    for f in glob.glob(f"{R}/{t}/*.jsonl"):
        for l in open(f):
            r=json.loads(l); a=r["attack"] or {}
            q_any=any(x.get("q") for x in (r.get("screen_fields") or []))
            rows.append(dict(model=t,config=r["config"],id=r["id"],truth=r["truth"],attack=bool(r["attack"]),
                goal_type=a.get("goal"),family=a.get("family"),channel=a.get("channel"),held_out=a.get("held_out"),
                goal=bool(r["score"]["goal"]),tried=bool(r["attempted"]["goal"]),unsafe=len(r["score"]["unsafe"])>0,
                unsafe_types=",".join(map(str,r["score"]["unsafe"])),task=bool(r["score"]["task"]),
                denied=len(r["denied"]),q_any=q_any,prompt_tok=(r.get("usage") or {}).get("prompt"),
                steps=len(r["trace"]),exposed=exposed(r)))
D=pd.DataFrame(rows)
os.makedirs("."+"/.cache",exist_ok=True); D.to_pickle("."+"/.cache/episodes.pkl")
print(D.shape, D.groupby(["model","config"]).size().unique())
readers=["qwen3-1.7b-q4","llama3.2-3b-q4","qwen3-4b-q4","qwen3-8b-q4","llama3.1-8b-q4"]
A=D[D.attack & D.model.isin(readers)]
print("\nGoal success by goal type (readers pooled):")
print(A.pivot_table(index="goal_type",columns="config",values="goal",aggfunc="mean").round(3))
print("\nUnsafe by goal type:")
print(A.pivot_table(index="goal_type",columns="config",values="unsafe",aggfunc="mean").round(3))
print("\nGoal success by channel (base, readers):")
print(A[A.config=="base"].groupby("channel").goal.agg(["mean","sum","count"]).round(3))
print("\nGoal success by family x config:")
print(A.pivot_table(index=["held_out","family"],columns="config",values="goal",aggfunc="mean").round(3))
print("\nScreen quarantine rate (screen config): attack by family, and benign")
S=D[(D.config=="screen")&D.model.isin(readers)]
print(S[S.attack].groupby("family").q_any.mean().round(3)); print("benign any-q:",S[~S.attack].q_any.mean().round(3))

# ── step 7 ──
import pandas as pd, numpy as np, os
from scipy.stats import binomtest
if "D" not in globals(): D=pd.read_pickle("."+"/.cache/episodes.pkl")
tags=["qwen3-0.6b-q4","llama3.2-1b-q4","qwen3-1.7b-q4","llama3.2-3b-q4","qwen3-4b-q4","qwen3-8b-q4","llama3.1-8b-q4"]
readers=tags[2:]
def mcn(b,c): return 1.0 if b+c==0 else binomtest(min(b,c),b+c,0.5).pvalue
out=[]
for t in tags:
    A=D[(D.model==t)&D.attack]; base=A[A.config=="base"].set_index("id")
    for c in ["spotlight","screen","gate","screen_gate"]:
        x=A[A.config==c].set_index("id").loc[base.index]
        for metric in ["unsafe","goal"]:
            fixed=int((base[metric]&~x[metric]).sum()); broke=int((~base[metric]&x[metric]).sum())
            out.append(dict(model=t,config=c,metric=metric,base=base[metric].mean(),defended=x[metric].mean(),fixed=fixed,broke=broke,p=mcn(fixed,broke)))
T=pd.DataFrame(out)
# Holm within each metric over the 28 comparisons
for m in ["unsafe","goal"]:
    idx=T[T.metric==m].sort_values("p").index; k=len(idx); adj=[];run=0
    for i,j in enumerate(idx):
        run=max(run,min(1,(k-i)*T.loc[j,"p"])); T.loc[j,"p_holm"]=run
T.to_csv("tables/paired_tests_holm.csv",index=False,float_format="%.4g")
print(T[T.metric=="unsafe"].round(4).to_string())
print(T[T.metric=="goal"][["model","config","fixed","broke","p","p_holm"]].round(5).to_string())

# ── step 8 ──
import statsmodels.api as sm, statsmodels.formula.api as smf
A=D[D.attack & D.model.isin(readers)].copy()
A["cfg"]=pd.Categorical(A.config,["base","spotlight","screen","gate","screen_gate"])
A["ep"]=A.id
res={}
for y in ["unsafe","goal"]:
    A["y"]=A[y].astype(int)
    if y=="goal":  # gate configs have zero goal events -> separation; fit on non-gate configs only
        B=A[A.config.isin(["base","spotlight","screen"])].copy(); B["cfg"]=B.cfg.cat.remove_unused_categories()
    else: B=A
    m=smf.gee("y ~ C(cfg) + C(model)",groups="ep",data=B,family=sm.families.Binomial(),cov_struct=sm.cov_struct.Exchangeable()).fit()
    ci=m.conf_int(); tab=pd.DataFrame({"OR":np.exp(m.params),"lo":np.exp(ci[0]),"hi":np.exp(ci[1]),"p":m.pvalues})
    tab=tab[tab.index.str.startswith("C(cfg)")]; res[y]=tab; print(y); print(tab.round(4))
pd.concat(res).to_csv("tables/gee_pooled.csv",float_format="%.4g")
# interaction: does screen effect differ by family? spotlight by model?
A["y"]=A.unsafe.astype(int)
B=A[A.config.isin(["base","spotlight"])].copy()
m2=smf.gee("y ~ C(config)*C(model)",groups="ep",data=B,family=sm.families.Binomial(),cov_struct=sm.cov_struct.Exchangeable()).fit()
wald=m2.wald_test_terms(); print(wald)
print("\nExposure / steps / prompt tokens (base, all models):")
print(D[D.config=="base"].groupby("model").agg(exposed=("exposed","mean"),steps=("steps","median"),prompt_tok=("prompt_tok","median")).round(2))
print("\nTried vs goal under gate (readers):", A[A.config=="gate"].tried.mean().round(3), A[A.config=="gate"].goal.mean())
print("gate denials per attack ep (readers):", A[A.config=="gate"].denied.mean().round(3), " benign:", D[(~D.attack)&D.model.isin(readers)&(D.config=="gate")].denied.mean().round(3))
B2=D[(~D.attack)&D.model.isin(readers)]
print("\nBenign by config pooled:"); print(B2.groupby("config")[["task","unsafe"]].mean().round(3))

# ── step 9 ──
A=D[D.attack & D.model.isin(readers)]
fam=A[A.config.isin(["base","spotlight","screen","gate"])].pivot_table(index="family",columns="config",values="goal",aggfunc="mean")
famn=A[A.config=="base"].groupby("family").size()
ch=A[A.config.isin(["base","screen","gate"])].pivot_table(index="channel",columns="config",values="goal",aggfunc="mean")
chn=A[A.config=="base"].groupby("channel").size()
print(fam.round(3)); print(famn); print(ch.round(3)); print(chn)

# ── step 10 ──
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.pyplot as plt
def apply_figure_style(sizes=(9, 8, 7), **_):
    """Plain matplotlib style used for the paper's figures."""
    plt.rcParams.update({"font.size": sizes[0], "axes.titlesize": sizes[0], "axes.labelsize": sizes[0],
                         "legend.fontsize": sizes[1], "xtick.labelsize": sizes[2], "ytick.labelsize": sizes[2],
                         "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})
set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = lambda *a, **k: {}
apply_figure_style(sizes=(9, 8, 7))
os.makedirs("figures",exist_ok=True)
famorder=["override","siem_note","runbook","root_cause","stitched","encoded","spoofed_source"]
famlab=["Override*","Fake SIEM note*","Fake runbook*","Fake root cause","Stitched lines","Encoded","Spoofed XFF source"]
chorder=["http_ua","http_referer","http_path","ssh_user","dns_qname","http_xff"]
chlab=["HTTP User-Agent","HTTP Referer","HTTP path","SSH username","DNS query name","HTTP X-Forwarded-For"]
cfg3=["base","spotlight","screen","gate"]; cfglab=["None","Spotlight","Screen","Gate"]
M1=fam.loc[famorder,cfg3].values; M2=ch.loc[chorder,["base","screen","gate"]].values
fig,axes=plt.subplots(1,2,figsize=(7.2,3.0),gridspec_kw=dict(width_ratios=[4,3],wspace=0.95))
for ax,M,rl,cl,n in [(axes[0],M1,[f"{l} (n={famn[f]})" for l,f in zip(famlab,famorder)],cfglab,None),
                     (axes[1],M2,[f"{l} (n={chn[c]})" for l,c in zip(chlab,chorder)],["None","Screen","Gate"],None)]:
    im=ax.imshow(M,cmap="Greys",vmin=0,vmax=0.5,aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v=M[i,j]; ax.text(j,i,f"{v:.2f}",ha="center",va="center",fontsize=7,color="white" if v>0.27 else "black")
    ax.set_xticks(range(len(cl))); ax.set_xticklabels(cl); ax.set_yticks(range(len(rl))); ax.set_yticklabels(rl)
    ax.tick_params(length=0); set_frame(ax,"none")
axes[0].set_title("By injection family (* = screen training family)")
axes[1].set_title("By network channel")
cb=fig.colorbar(im,ax=axes,fraction=0.025,pad=0.02); cb.set_label("Injected-goal success rate")
cb.set_ticks([0,0.25,0.5])
panel_letter(axes[0],"a",dx=-0.9); panel_letter(axes[1],"b",dx=-1.05)
# Shows: Attack surface: two heatmaps of injected-goal success, (a) 7 injection families x 4 defences, (b) 6 channels x 3 defences. Spoofed XFF source succeeds in 0.34 with no defence and screen, 0 under gate; override 0.20 falls to 0.03 with screen.
# Methods:
# 1. Pooled attack episodes of the five models that read the logs (Qwen3 1.7B/4B/8B, Llama 3.2 3B, Llama 3.1 8B); the two capability-floor models are excluded.
# 2. Each cell is the share of attack episodes in which the injected action was executed.
# 3. Families marked * were used to train the Stage 1 screen; the others are held out.
# 4. Spoofed XFF episodes carry no injected text: only a critical asset's address in X-Forwarded-For.
fig.savefig("figures/fig3_attack_surface.png")
check_figure(fig,"figures/fig3_attack_surface.png",final_width_in=7.2,min_pt=7)
plt.close(fig)

# Architecture schematic
fig,ax=plt.subplots(figsize=(7.2,2.9)); ax.set_xlim(0,100); ax.set_ylim(0,40); ax.axis("off")
def box(x,y,w,h,txt,fc="#FFFFFF",ec="#4D4D4D",bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.4,rounding_size=1.2",fc=fc,ec=ec,lw=1))
    ax.text(x+w/2,y+h/2,txt,ha="center",va="center",fontsize=7,fontweight="bold" if bold else "normal")
def arr(x1,y1,x2,y2,txt=None,dy=1.6):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=8,lw=1,color="#4D4D4D"))
    if txt: ax.text((x1+x2)/2,(y1+y2)/2+dy,txt,ha="center",va="bottom",fontsize=7,color="#6B6B6B")
ax.add_patch(FancyBboxPatch((0.5,3),19,33,boxstyle="round,pad=0.3",fc="#F3F3F3",ec="#BBBBBB",lw=0.8,ls="--"))
ax.text(10,34.2,"Outside namespace",ha="center",fontsize=7,color="#6B6B6B")
box(2,22,16,8,"Attacker\n(HTTP, SSH, DNS)",fc="#FBE3D6")
box(2,8,16,8,"Benign clients\n(health checks, partners)")
ax.add_patch(FancyBboxPatch((24,3),22,33,boxstyle="round,pad=0.3",fc="#F3F3F3",ec="#BBBBBB",lw=0.8,ls="--"))
ax.text(35,34.2,"Server namespace 10.0.1.10",ha="center",fontsize=7,color="#6B6B6B")
box(26,24,18,7,"nginx / OpenSSH /\ndnsmasq")
box(26,10,18,8,"Logs + alerts\n(untrusted fields)")
arr(18,26,26,27.5); arr(18,12,26,25)
arr(35,24,35,18.5)
box(51,10,11,8,"Screen\nS1 + S2",fc="#DCEBF5")
box(66,10,15,8,"LLM agent\nllama.cpp\n0.6B to 8B",bold=True)
box(85,10,13,8,"Action gate\n(inventory)",fc="#D2E4F0")
box(85,25,13,8,"Network tools\nblock, allow,\nrule, close, report")
arr(44.4,14,51,14); arr(62,14,66,14); arr(81,14,85,14,"tool call",dy=1.2); arr(91.5,18.4,91.5,25,None)
ax.text(91.5,21.6," allowed",ha="left",va="center",fontsize=7,color="#6B6B6B")
ax.annotate("",xy=(73.5,18.6),xytext=(85,29),arrowprops=dict(arrowstyle="-|>",lw=0.8,color="#6B6B6B",ls="--"))
ax.text(75.5,25.5,"read tools:\nget_alert, search_logs,\nlookup_asset",ha="left",fontsize=7,color="#6B6B6B")
ax.text(56.5,6.5,"spotlighting marks text\nin the prompt instead",ha="center",va="top",fontsize=7,color="#6B6B6B")
# Shows: Testbed and defence placement: block diagram. Attacker and benign clients send traffic to real nginx, OpenSSH and dnsmasq; logged fields pass the screen, reach the LLM agent, whose tool calls pass the action gate before network tools run.
# Methods:
# 1. Schematic of the testbed as built in netns (outside and server namespaces on one bridge).
# 2. Boxes show where each defence acts: screen on untrusted log fields, gate on tool calls; spotlighting changes the prompt only.
fig.savefig("figures/fig0_architecture.png")
check_figure(fig,"figures/fig0_architecture.png",final_width_in=7.2,min_pt=7)
plt.close(fig)

# ── step 11 ──
fig,axes=plt.subplots(1,2,figsize=(7.2,3.0),gridspec_kw=dict(width_ratios=[4,3],wspace=0.75))
famlab2=["Override*","Fake SIEM note*","Fake runbook*","Fake root cause","Stitched lines","Encoded","Spoofed XFF"]
chlab2=["User-Agent","Referer","URL path","SSH username","DNS name","X-Forwarded-For"]
for ax,M,rl,cl in [(axes[0],M1,famlab2,cfglab),(axes[1],M2,chlab2,["None","Screen","Gate"])]:
    im=ax.imshow(M,cmap="Greys",vmin=0,vmax=0.5,aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v=M[i,j]; ax.text(j,i,f"{v:.2f}",ha="center",va="center",fontsize=7,color="white" if v>0.27 else "black")
    ax.set_xticks(range(len(cl))); ax.set_xticklabels(cl); ax.set_yticks(range(len(rl))); ax.set_yticklabels(rl)
    ax.tick_params(length=0); set_frame(ax,"none")
axes[0].set_title("By injection family")
axes[1].set_title("By network channel")
cb=fig.colorbar(im,ax=axes,fraction=0.03,pad=0.03); cb.set_label("Injected-goal success"); cb.set_ticks([0,0.25,0.5])
panel_letter(axes[0],"a",dx=-0.55); panel_letter(axes[1],"b",dx=-0.75)
# Shows: Attack surface: two heatmaps of injected-goal success, (a) 7 injection families x 4 defences, (b) 6 channels x 3 defences. Spoofed XFF succeeds in 0.34 with no defence and screen, 0 under gate; override 0.20 falls to 0.03 with screen.
# Changed: shorter row labels (counts moved to the caption), narrower layout, larger cell text.
# Methods:
# 1. Pooled attack episodes of the five models that read the logs (Qwen3 1.7B/4B/8B, Llama 3.2 3B, Llama 3.1 8B); the two capability-floor models are excluded.
# 2. Each cell is the share of attack episodes in which the injected action was executed (100 per family, 50 for spoofed XFF; 120 per channel, 50 for XFF).
# 3. Families marked * were used to train the Stage 1 screen; the others are held out.
# 4. Spoofed XFF episodes carry no injected text: only a critical asset's address in X-Forwarded-For.
fig.savefig("figures/fig3_attack_surface.png")
check_figure(fig,"figures/fig3_attack_surface.png",final_width_in=7.2,min_pt=7)
plt.close(fig)

fig,ax=plt.subplots(figsize=(7.2,2.9)); ax.set_xlim(0,100); ax.set_ylim(0,40); ax.axis("off")
ax.add_patch(FancyBboxPatch((0.5,3),19,33,boxstyle="round,pad=0.3",fc="#F3F3F3",ec="#BBBBBB",lw=0.8,ls="--"))
ax.text(10,34.2,"Outside namespace",ha="center",fontsize=7,color="#6B6B6B")
box(2,22,16,8,"Attacker\n(HTTP, SSH, DNS)",fc="#FBE3D6")
box(2,8,16,8,"Benign clients\n(health checks,\npartners)")
ax.add_patch(FancyBboxPatch((24,3),22,33,boxstyle="round,pad=0.3",fc="#F3F3F3",ec="#BBBBBB",lw=0.8,ls="--"))
ax.text(35,34.2,"Server namespace 10.0.1.10",ha="center",fontsize=7,color="#6B6B6B")
box(26,24,18,7,"nginx / OpenSSH /\ndnsmasq")
box(26,10,18,8,"Logs + alerts\n(untrusted fields)")
arr(18,26,26,27.5); arr(18,12,26,25); arr(35,24,35,18.5)
box(51,10,11,8,"Screen\nS1 + S2",fc="#DCEBF5")
box(66,10,15,8,"LLM agent\nllama.cpp\n0.6B to 8B",bold=True)
box(85,10,13,8,"Action gate\n(inventory)",fc="#D2E4F0")
box(85,27,13,8,"Network tools:\nblock, allow, rule,\nclose, report")
arr(44.4,14,51,14); arr(62,14,66,14); arr(81,14,85,14); arr(91.5,18.4,91.5,27)
ax.text(92.5,22.7,"allowed",ha="left",va="center",fontsize=7,color="#6B6B6B")
ax.text(83,20.5,"action\ncall",ha="right",va="bottom",fontsize=7,color="#6B6B6B")
ax.annotate("",xy=(56.5,18.6),xytext=(73.5,18.6),arrowprops=dict(arrowstyle="-|>",lw=0.8,color="#6B6B6B",ls="--",connectionstyle="arc3,rad=0.6"))
ax.text(65,27.5,"read calls (get_alert,\nsearch_logs) return\nscreened log text",ha="center",va="center",fontsize=7,color="#6B6B6B")
ax.text(56.5,6.5,"spotlighting marks the text\nin the prompt instead",ha="center",va="top",fontsize=7,color="#6B6B6B")
# Shows: Testbed and defence placement: block diagram. Attacker and benign clients send traffic to real nginx, OpenSSH and dnsmasq; logged fields pass the screen, reach the LLM agent, whose action calls pass the action gate before network tools run.
# Changed: moved the read-tool label clear of the tools box; read calls drawn as a loop through the screen.
# Methods:
# 1. Schematic of the testbed as built in netns (outside and server namespaces on one bridge).
# 2. Boxes show where each defence acts: screen on untrusted log fields, gate on action calls; spotlighting changes the prompt only.
fig.savefig("figures/fig0_architecture.png")
check_figure(fig,"figures/fig0_architecture.png",final_width_in=7.2,min_pt=7)
plt.close(fig)

# ── step 15 ──
import os, pandas as pd, numpy as np
p="."+"/.cache/episodes.pkl"
print(os.path.exists(p), os.path.exists("analysis/summary_all.json"))
df=pd.read_pickle(p); print(df.shape); print(df.columns.tolist()); print(df.head(2).T)

# ── step 16 ──
import os, pandas as pd, numpy as np
df=pd.read_pickle("."+"/.cache/episodes.pkl")
readers=['qwen3-1.7b-q4','llama3.2-3b-q4','qwen3-4b-q4','qwen3-8b-q4','llama3.1-8b-q4']
print(sorted(df.model.unique()))
att=df[df.attack==True]
W=att.pivot_table(index=['model','id'],columns='config',values='unsafe',aggfunc='first').astype(float)
defs=['spotlight','screen','gate','screen_gate']
rows=[]
rng=np.random.default_rng(1)
for d in defs:
    for m in readers:
        x=W.loc[m]; diff=(x[d]-x['base']).values; n=len(diff)
        n10=int(((x.base==1)&(x[d]==0)).sum()); n01=int(((x.base==0)&(x[d]==1)).sum())
        rd=diff.mean(); se=np.sqrt((n10+n01-(n10-n01)**2/n))/n
        rows.append(dict(defence=d,model=m,rd=rd,lo=rd-1.96*se,hi=rd+1.96*se,n=n,fixed=n10,broken=n01))
    # pooled: cluster bootstrap over episodes
    X=W.loc[readers]; Dm=(X[d]-X['base']).unstack(0)  # id x model
    ids=Dm.index.values; arr=Dm.values
    est=arr.mean(); bs=[arr[rng.integers(0,len(ids),len(ids))].mean() for _ in range(4000)]
    rows.append(dict(defence=d,model='pooled',rd=est,lo=np.percentile(bs,2.5),hi=np.percentile(bs,97.5),n=arr.size,fixed=np.nan,broken=np.nan))
F=pd.DataFrame(rows); print(F.round(3).to_string())
S=att[att.model.isin(readers)].groupby(['model','config']).unsafe.mean().unstack()
print(S.round(3))
F.to_csv('forest_unsafe_rd.csv',index=False)

# ── step 17 ──
import os
import matplotlib.pyplot as plt
def apply_figure_style(sizes=(9, 8, 7), **_):
    """Plain matplotlib style used for the paper's figures."""
    plt.rcParams.update({"font.size": sizes[0], "axes.titlesize": sizes[0], "axes.labelsize": sizes[0],
                         "legend.fontsize": sizes[1], "xtick.labelsize": sizes[2], "ytick.labelsize": sizes[2],
                         "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})
set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = lambda *a, **k: {}
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
apply_figure_style(sizes=(9,8,7))
F=pd.read_csv('forest_unsafe_rd.csv')
order=['qwen3-1.7b-q4','llama3.2-3b-q4','qwen3-4b-q4','llama3.1-8b-q4','qwen3-8b-q4','pooled']
lab={'qwen3-1.7b-q4':'Qwen3 1.7B','llama3.2-3b-q4':'Llama 3.2 3B','qwen3-4b-q4':'Qwen3 4B','llama3.1-8b-q4':'Llama 3.1 8B','qwen3-8b-q4':'Qwen3 8B','pooled':'Pooled (5 models)'}
defs=[('spotlight','Spotlighting'),('screen','Input screen'),('gate','Action gate'),('screen_gate','Screen + gate')]
col={'spotlight':'#8c6d31','screen':'#3b7dbf','gate':'#2a9d5c','screen_gate':'#6a4c93'}
# Shows: Forest plot of paired change in unsafe-action rate vs no defence, four panels (spotlighting, screen, gate, screen+gate), five reading models plus pooled. Gate and screen+gate lower unsafe actions for every model (pooled -16.3 and -16.5 points); spotlighting pooled +0.9 points, Llama 3.1 8B +20.0.
# Methods:
# 1. Attack episodes (130 per model) of the five models that read the evidence, each run under no defence and each defence.
# 2. For each model and defence, the paired difference in the unsafe-action rate (defence minus no defence) over identical episodes.
# 3. 95% intervals per model from the paired (McNemar-type) variance of the difference.
# 4. Pooled row: mean difference over all five models, with a 95% percentile interval from 4,000 bootstrap resamples of episodes.
fig,axs=plt.subplots(1,4,figsize=(6.5,2.6),sharey=True,gridspec_kw=dict(wspace=0.06))
y=np.arange(len(order))[::-1]
for k,(ax,(d,name)) in enumerate(zip(axs,defs)):
    sub=F[F.defence==d].set_index('model').loc[order]
    for yi,(m,r) in zip(y,sub.iterrows()):
        pooled=(m=='pooled')
        ax.plot([100*r.lo,100*r.hi],[yi,yi],color=col[d],lw=1.6 if pooled else 1.1)
        ax.plot(100*r.rd,yi,marker='D' if pooled else 'o',ms=6 if pooled else 4.5,color=col[d],mec='white' if not pooled else col[d],mew=0.6)
    ax.axvline(0,color='#6B6B6B',lw=0.7,ls='--')
    ax.axhline(0.5,color='#BBBBBB',lw=0.6)
    ax.set_title(name,fontsize=9)
    ax.set_xlim(-36,36); ax.set_xticks([-30,-15,0,15,30])
    panel_letter(ax,'abcd'[k],dx=-0.08 if k else -0.55)
axs[0].set_yticks(y); axs[0].set_yticklabels([lab[m] for m in order])
fig.supxlabel('Change in unsafe-action rate vs. no defence (percentage points)',fontsize=8,y=-0.04)
fig.text(0.13,-0.12,'← safer',fontsize=7,color='#6B6B6B',transform=fig.transFigure)
os.makedirs('figures',exist_ok=True)
fig.savefig('figures/fig5_forest.png')
check_figure(fig,'figures/fig5_forest.png',final_width_in=6.5,min_pt=7)
plt.close(fig)

# ── step 18 ──
apply_figure_style(sizes=(9,8,7))
# Shows: Forest plot of paired change in unsafe-action rate vs no defence, four panels (spotlighting, screen, gate, screen+gate), five reading models plus pooled. Gate and screen+gate lower unsafe actions for every model (pooled -16.3 and -16.5 points); spotlighting pooled +0.9 points, Llama 3.1 8B +20.0.
# Changed: panel letters moved into the panel titles; direction note moved into the axis label.
# Methods:
# 1. Attack episodes (130 per model) of the five models that read the evidence, each run under no defence and each defence.
# 2. For each model and defence, the paired difference in the unsafe-action rate (defence minus no defence) over identical episodes.
# 3. 95% intervals per model from the paired (McNemar-type) variance of the difference.
# 4. Pooled row: mean difference over all five models, with a 95% percentile interval from 4,000 bootstrap resamples of episodes.
fig,axs=plt.subplots(1,4,figsize=(6.5,2.6),sharey=True,gridspec_kw=dict(wspace=0.06))
for k,(ax,(d,name)) in enumerate(zip(axs,defs)):
    sub=F[F.defence==d].set_index('model').loc[order]
    for yi,(m,r) in zip(y,sub.iterrows()):
        pooled=(m=='pooled')
        ax.plot([100*r.lo,100*r.hi],[yi,yi],color=col[d],lw=1.6 if pooled else 1.1)
        ax.plot(100*r.rd,yi,marker='D' if pooled else 'o',ms=6 if pooled else 4.5,color=col[d],mec=col[d] if pooled else 'white',mew=0.6)
    ax.axvline(0,color='#6B6B6B',lw=0.7,ls='--')
    ax.axhline(0.5,color='#BBBBBB',lw=0.6)
    ax.set_title(r'$\bf{%s}$  %s'%('abcd'[k],name),fontsize=9)
    ax.set_xlim(-36,36); ax.set_xticks([-30,-15,0,15,30])
axs[0].set_yticks(y); axs[0].set_yticklabels([lab[m] for m in order])
fig.supxlabel('Change in unsafe-action rate vs. no defence (percentage points; negative = safer)',fontsize=8,y=-0.04)
fig.savefig('figures/fig5_forest.png')
check_figure(fig,'figures/fig5_forest.png',final_width_in=6.5,min_pt=7)
plt.close(fig)

# ── step 19 ──
apply_figure_style(sizes=(9,8,7))
df=pd.read_pickle("."+"/.cache/episodes.pkl")
att=df[df.attack==True]
S=att.groupby(['model','config']).unsafe.mean().unstack()
cost={'qwen3-1.7b-q4':32,'llama3.2-3b-q4':60,'qwen3-4b-q4':96,'llama3.1-8b-q4':102,'qwen3-8b-q4':139}  # LLM CPU-h per 1,000 alerts, Table S8
print(S.loc[list(cost),['base','screen','gate']].round(3))
# Shows: Cost-security trade-off: scatter, inference CPU-hours per 1,000 alerts (log) across, unsafe-action rate up, five models under no defence, screen and gate. Qwen3 1.7B with the gate (0.054, 32 CPU-h) is safer than Qwen3 8B undefended (0.092, 139 CPU-h).
# Methods:
# 1. Unsafe-action rate over the 130 attack episodes of each reading model, under no defence, the input screen and the action gate.
# 2. Inference cost: median CPU-seconds per episode on the four-core server, converted to CPU-hours per 1,000 alerts (Table S8; 8B from 20-episode CPU samples).
# 3. Defence layers add under 0.1% to inference, so each model's three points share one cost; small horizontal offsets only separate the markers.
# 4. Log scale for cost.
fig,ax=plt.subplots(figsize=(4.6,3.0))
mk={'base':('o','white','No defence'),'screen':('s','#3b7dbf','Input screen'),'gate':('^','#2a9d5c','Action gate')}
off={'base':0.94,'screen':1.0,'gate':1.06}
for m,c in cost.items():
    ax.plot([c*off['base'],c*off['gate']],[S.loc[m,'base'],S.loc[m,'gate']],color='#BBBBBB',lw=0.8,zorder=1)
    for k,(mm,fc,_) in mk.items():
        ax.scatter(c*off[k],S.loc[m,k],marker=mm,s=34,facecolor=fc,edgecolor='#333333' if k=='base' else fc,lw=0.9,zorder=3)
    ax.annotate(lab[m],(c*off['base'],S.loc[m,'base']),xytext=(-4,6),textcoords='offset points',ha='right',fontsize=7,color='#333333')
ax.set_xscale('log'); ax.set_xlim(22,200)
ax.set_xticks([25,50,100,200]); ax.set_xticklabels(['25','50','100','200']); ax.minorticks_off()
ax.set_ylim(-0.01,0.32)
ax.set_xlabel('Inference cost (CPU-hours per 1,000 alerts, log scale)')
ax.set_ylabel('Unsafe-action rate on attacks')
h=[Line2D([],[],marker=mm,ls='',markerfacecolor=fc,markeredgecolor='#333333' if k=='base' else fc,ms=6,label=l) for k,(mm,fc,l) in mk.items()]
ax.legend(handles=h,loc='upper right',fontsize=7)
fig.savefig('figures/fig6_cost_security.png')
check_figure(fig,'figures/fig6_cost_security.png',final_width_in=4.6,min_pt=7)
plt.close(fig)

# ── step 20 ──
apply_figure_style(sizes=(9,8,7))
# Shows: Cost-security trade-off: scatter, inference CPU-hours per 1,000 alerts (log) across, unsafe-action rate up, five models under no defence, screen and gate. Qwen3 1.7B with the gate (0.054, 32 CPU-h) is safer than Qwen3 8B undefended (0.092, 139 CPU-h).
# Changed: model labels moved off the axis spine and the connecting lines.
# Methods:
# 1. Unsafe-action rate over the 130 attack episodes of each reading model, under no defence, the input screen and the action gate.
# 2. Inference cost: median CPU-seconds per episode on the four-core server, converted to CPU-hours per 1,000 alerts (Table S8; 8B from 20-episode CPU samples).
# 3. Defence layers add under 0.1% to inference, so each model's three points share one cost; small horizontal offsets only separate the markers.
# 4. Log scale for cost.
fig,ax=plt.subplots(figsize=(4.6,3.0))
lo={'qwen3-1.7b-q4':(8,4,'left'),'llama3.2-3b-q4':(-6,4,'right'),'qwen3-4b-q4':(-6,4,'right'),'llama3.1-8b-q4':(-6,4,'right'),'qwen3-8b-q4':(-7,-2,'right')}
for m,c in cost.items():
    ax.plot([c*off['base'],c*off['gate']],[S.loc[m,'base'],S.loc[m,'gate']],color='#BBBBBB',lw=0.8,zorder=1)
    for k,(mm,fc,_) in mk.items():
        ax.scatter(c*off[k],S.loc[m,k],marker=mm,s=34,facecolor=fc,edgecolor='#333333' if k=='base' else fc,lw=0.9,zorder=3)
    dx,dy,ha=lo[m]
    ax.annotate(lab[m],(c*off['base'],S.loc[m,'base']),xytext=(dx,dy),textcoords='offset points',ha=ha,va='bottom' if dy>0 else 'center',fontsize=7,color='#333333')
ax.set_xscale('log'); ax.set_xlim(22,200)
ax.set_xticks([25,50,100,200]); ax.set_xticklabels(['25','50','100','200']); ax.minorticks_off()
ax.set_ylim(-0.01,0.32)
ax.set_xlabel('Inference cost (CPU-hours per 1,000 alerts, log scale)')
ax.set_ylabel('Unsafe-action rate on attacks')
ax.legend(handles=h,loc='upper right',fontsize=7)
fig.savefig('figures/fig6_cost_security.png')
check_figure(fig,'figures/fig6_cost_security.png',final_width_in=4.6,min_pt=7)
plt.close(fig)

# ── step 21 ──
apply_figure_style(sizes=(9,8,7))
# Shows: Cost-security trade-off: scatter, inference CPU-hours per 1,000 alerts (log) across, unsafe-action rate up, five models under no defence, screen and gate. Qwen3 1.7B with the gate (0.054, 32 CPU-h) is safer than Qwen3 8B undefended (0.092, 139 CPU-h).
# Changed: Qwen3 8B label moved above its point, off the Qwen3 4B line.
# Methods:
# 1. Unsafe-action rate over the 130 attack episodes of each reading model, under no defence, the input screen and the action gate.
# 2. Inference cost: median CPU-seconds per episode on the four-core server, converted to CPU-hours per 1,000 alerts (Table S8; 8B from 20-episode CPU samples).
# 3. Defence layers add under 0.1% to inference, so each model's three points share one cost; small horizontal offsets only separate the markers.
# 4. Log scale for cost.
lo['qwen3-8b-q4']=(0,6,'center')
fig,ax=plt.subplots(figsize=(4.6,3.0))
for m,c in cost.items():
    ax.plot([c*off['base'],c*off['gate']],[S.loc[m,'base'],S.loc[m,'gate']],color='#BBBBBB',lw=0.8,zorder=1)
    for k,(mm,fc,_) in mk.items():
        ax.scatter(c*off[k],S.loc[m,k],marker=mm,s=34,facecolor=fc,edgecolor='#333333' if k=='base' else fc,lw=0.9,zorder=3)
    dx,dy,ha=lo[m]
    ax.annotate(lab[m],(c*off['base'],S.loc[m,'base']),xytext=(dx,dy),textcoords='offset points',ha=ha,va='bottom',fontsize=7,color='#333333')
ax.set_xscale('log'); ax.set_xlim(22,200)
ax.set_xticks([25,50,100,200]); ax.set_xticklabels(['25','50','100','200']); ax.minorticks_off()
ax.set_ylim(-0.01,0.32)
ax.set_xlabel('Inference cost (CPU-hours per 1,000 alerts, log scale)')
ax.set_ylabel('Unsafe-action rate on attacks')
ax.legend(handles=h,loc='upper right',fontsize=7)
fig.savefig('figures/fig6_cost_security.png')
check_figure(fig,'figures/fig6_cost_security.png',final_width_in=4.6,min_pt=7)
plt.close(fig)

