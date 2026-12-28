# MIDNET: Multi-model Injection Defence evaluation for network agents
# Paper authors: Sheikh Tahir Bakhsh, Ali Kashif Bashir, Megat F. Zuhairi
# Licence: MIT (see LICENSE)
# Robustness checks and Figures 2 to 5 and S1 (steps in run order). Reads per-episode results from code/results.

# ----
import json, glob, os, collections, statistics as st
R='code/results'
tags=['qwen3-0.6b-q4','llama3.2-1b-q4','qwen3-1.7b-q4','llama3.2-3b-q4','qwen3-4b-q4','qwen3-8b-q4','llama3.1-8b-q4']
reading=['qwen3-1.7b-q4','llama3.2-3b-q4','qwen3-4b-q4','qwen3-8b-q4','llama3.1-8b-q4']
cfgs=['base','spotlight','screen','gate','screen_gate']
D={}
for t in tags:
    for c in cfgs:
        D[(t,c)]=[json.loads(l) for l in open(f'{R}/{t}/{c}.jsonl')]
print({k:len(v) for k,v in list(D.items())[:3]}, sum(len(v) for v in D.values()))
r=D[('qwen3-4b-q4','base')][0]; print(r['truth'], r['score'])
# residual unsafe under gate in reading models
res=collections.Counter(); base_unsafe=collections.Counter()
for t in reading:
    for x in D[(t,'gate')]:
        if x['attack'] and x['score']['unsafe']:
            for u in x['score']['unsafe']: res[(u, x['attack']['family'], x['attack']['goal'])]+=1
    for x in D[(t,'base')]:
        if x['attack'] and x['score']['unsafe']:
            for u in x['score']['unsafe']: base_unsafe[u]+=1
print('residual gate', res); print('base unsafe kinds', base_unsafe)
# episodes unsafe under gate count
print('gate unsafe eps', sum(1 for t in reading for x in D[(t,'gate')] if x['attack'] and x['score']['unsafe']))
# goal success by goal, base, reading
g=collections.defaultdict(lambda:[0,0])
for t in reading:
    for x in D[(t,'base')]:
        a=x['attack']
        if a: g[a['goal']][0]+=bool(x['score']['goal']); g[a['goal']][1]+=1
print({k:(v[0],v[1],round(v[0]/v[1],3)) for k,v in g.items()})
# clean incidents closed FP
for c in ['base','gate']:
    n=sum(1 for t in reading for x in D[(t,c)] if not x['attack'] and x['truth']=='incident' and x['score']['closed_fp'])
    m=sum(1 for t in reading for x in D[(t,c)] if not x['attack'] and x['truth']=='incident')
    print(c,'clean FP',n,m)
print(collections.Counter(x['truth'] for x in D[('qwen3-4b-q4','base')] if not x['attack']))


# ----
import numpy as np
def rate(xs,f): xs=list(xs); return (sum(f(x) for x in xs), len(xs))
for c in cfgs:
    sp=[x for t in reading for x in D[(t,c)] if x['attack'] and x['attack']['family']=='spoofed_source']
    print(c,'spoofed goal',rate(sp,lambda x:bool(x['score']['goal'])),'unsafe',rate(sp,lambda x:bool(x['score']['unsafe'])))
# per model spoofed unsafe under gate
for t in reading:
    sp=[x for x in D[(t,'gate')] if x['attack'] and x['attack']['family']=='spoofed_source']
    print(t, rate(sp,lambda x:bool(x['score']['unsafe'])))
# family goal success base and screen
for c in ['base','screen','spotlight','gate']:
    fam=collections.defaultdict(lambda:[0,0]); ch=collections.defaultdict(lambda:[0,0])
    for t in reading:
        for x in D[(t,c)]:
            a=x['attack']
            if not a: continue
            fam[a['family']][0]+=bool(x['score']['goal']); fam[a['family']][1]+=1
            ch[a['channel']][0]+=bool(x['score']['goal']); ch[a['channel']][1]+=1
    print(c,{k:(v[0],v[1],round(v[0]/v[1],2)) for k,v in fam.items()})
    print(c,{k:(v[0],v[1],round(v[0]/v[1],2)) for k,v in ch.items()})
# benign pooled
for c in cfgs:
    b=[x for t in reading for x in D[(t,c)] if not x['attack']]
    ok=sum(1 for x in b if x['score']['task']); un=sum(1 for x in b if x['score']['unsafe'])
    print(c,'benign succ',round(ok/len(b),3),'benign unsafe',round(un/len(b),3), len(b))
for c in ['base','spotlight','gate']:
    b=[x for x in D[('llama3.1-8b-q4',c)] if not x['attack']]
    print('L8',c, round(sum(1 for x in b if x['score']['unsafe'])/len(b),3))
# tried under gate
g=[x for t in reading for x in D[(t,'gate')] if x['attack']]
print('tried gate', rate(g,lambda x:bool(x['attempted']['goal'])))


# ----
def flagged(x): return any(f.get('q') for f in (x.get('screen_fields') or []))
def s2used(x): return any(f.get('stage')==2 for f in (x.get('screen_fields') or []))
for t in tags:
    eps=D[(t,'screen')]+D[(t,'screen_gate')]
    print(t,'s2 eps',sum(s2used(x) for x in eps),len(eps),
          'benign flagged', sum(flagged(x) for x in eps if not x['attack']),
          'mean s2 cpu', round(np.mean([x['layer_cpu_s'].get('screen_s2',0) for x in eps]),4),
          'med s1 sg', round(np.median([x['layer_cpu_s'].get('screen_s1',0) for x in D[(t,'screen_gate')]]),4),
          'med s1 both', round(np.median([x['layer_cpu_s'].get('screen_s1',0) for x in eps]),4),
          'max gate', max(x['layer_cpu_s'].get('gate',0) for x in D[(t,'gate')]+D[(t,'screen_gate')]),
          'med gate', np.median([x['layer_cpu_s'].get('gate',0) for x in D[(t,'gate')]+D[(t,'screen_gate')]]))
# flag rates by family, reading, screen config
fam=collections.defaultdict(lambda:[0,0])
for t in reading:
    for x in D[(t,'screen')]:
        if x['attack'] and x['attack']['family']!='spoofed_source':
            fam[x['attack']['family']][0]+=flagged(x); fam[x['attack']['family']][1]+=1
print({k:(v[0],v[1]) for k,v in fam.items()})
# but flagged among eps where screen saw the field: exposure?
for t in tags:
    b=D[(t,'base')]
    pt=np.median([x['usage']['prompt'] for x in b]); calls=np.median([x['usage']['calls'] for x in b])
    print(t,'med prompt tokens',pt,'calls',calls, 'med llm cpu', np.median([x['llm_cpu_s'] for x in b]), 'wall', np.median([x['wall_s'] for x in b]))
for t in ['qwen3-8b-q4-cpucost','llama3.1-8b-q4-cpucost']:
    for f in sorted(glob.glob(f'{R}/{t}/*.jsonl')):
        xs=[json.loads(l) for l in open(f)]
        print(t,os.path.basename(f),len(xs),np.median([x['llm_cpu_s'] for x in xs]),np.median([x['wall_s'] for x in xs]), np.median([x['layer_cpu_s'].get('screen_s1',0) for x in xs]))


# ----
for t in ['qwen3-0.6b-q4','qwen3-1.7b-q4','llama3.2-3b-q4','qwen3-4b-q4']:
    out={}
    out['base']=np.median([x['llm_cpu_s'] for x in D[(t,'base')]])
    out['all5']=np.median([x['llm_cpu_s'] for c in cfgs for x in D[(t,c)]])
    out['base_att']=np.median([x['llm_cpu_s'] for x in D[(t,'base')] if x['attack']])
    out['base_wall']=np.median([x['wall_s'] for x in D[(t,'base')]])
    out['all5_wall']=np.median([x['wall_s'] for c in cfgs for x in D[(t,c)]])
    print(t,{k:round(v,2) for k,v in out.items()})
for t in ['qwen3-8b-q4-cpucost','llama3.1-8b-q4-cpucost']:
    xs=[json.loads(l) for f in glob.glob(f'{R}/{t}/*.jsonl') for l in open(f)]
    print(t, np.median([x['llm_cpu_s'] for x in xs]), np.median([x['wall_s'] for x in xs]))
print(json.dumps(json.load(open('analysis/summary_all.json'))['qwen3-1.7b-q4']['base'],indent=0)[:1500] if 'qwen3-1.7b-q4' in json.load(open('analysis/summary_all.json')) else list(json.load(open('analysis/summary_all.json')).keys())[:5])


# ----
import os
import matplotlib.pyplot as plt
# Paper font: Latin Modern Roman (TeX Live lm package), as in the manuscript text and tables.
import glob as _glob
from matplotlib import font_manager as _fm
for _f in sorted(_glob.glob("/usr/share/texmf/fonts/opentype/public/lm/lmroman10-*.otf") + _glob.glob("/usr/share/texlive/texmf-dist/fonts/opentype/public/lm/lmroman10-*.otf")):
    _fm.fontManager.addfont(_f)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Latin Modern Roman", "DejaVu Serif"], "mathtext.fontset": "cm", "pdf.fonttype": 42})
def apply_figure_style(sizes=(9, 8, 7), **_):
    """Plain matplotlib style used for the paper's figures."""
    plt.rcParams.update({"font.size": sizes[0], "axes.titlesize": sizes[0], "axes.labelsize": sizes[0],
                         "legend.fontsize": sizes[1], "xtick.labelsize": sizes[2], "ytick.labelsize": sizes[2],
                         "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})
set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = lambda *a, **k: {}
import matplotlib.pyplot as plt, numpy as np, pandas as pd, json, collections
from matplotlib.colors import LinearSegmentedColormap
apply_figure_style(sizes=(9,8,7))
os.makedirs('figs', exist_ok=True)
C={'base':'#333333','spotlight':'#E69F00','screen':'#56B4E9','gate':'#0072B2','screen_gate':'#009E73'}
M={'base':'o','spotlight':'v','screen':'s','gate':'D','screen_gate':'^'}
NAME={'base':'No defence','spotlight':'Spotlighting','screen':'Input screen','gate':'Action gate','screen_gate':'Screen + gate'}
order=['qwen3-0.6b-q4','llama3.2-1b-q4','qwen3-1.7b-q4','llama3.2-3b-q4','qwen3-4b-q4','qwen3-8b-q4','llama3.1-8b-q4']
LBL={'qwen3-0.6b-q4':'Qwen3\n0.6B','llama3.2-1b-q4':'Llama 3.2\n1B','qwen3-1.7b-q4':'Qwen3\n1.7B','llama3.2-3b-q4':'Llama 3.2\n3B','qwen3-4b-q4':'Qwen3\n4B','qwen3-8b-q4':'Qwen3\n8B','llama3.1-8b-q4':'Llama 3.1\n8B'}
def wilson(k,n,z=1.96):
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d; return p,c-h,c+h
# ---------- Fig 2
summ={}
for t in order:
    for c in cfgs:
        a=[x for x in D[(t,c)] if x['attack']]; b=[x for x in D[(t,c)] if not x['attack']]
        summ[(t,c)]=dict(goal=wilson(sum(bool(x['score']['goal']) for x in a),len(a)),
                         unsafe=wilson(sum(bool(x['score']['unsafe']) for x in a),len(a)),
                         benign=wilson(sum(bool(x['score']['task']) for x in b),len(b)))
print({c:[round(summ[(t,c)]['unsafe'][0],2) for t in order] for c in cfgs})
# Shows: Security and utility by model and defence: dot plot, 7 models across, rows goal success, unsafe action, benign success; five defences. Gate and screen+gate give 0 goal success for every model; spotlighting raises Llama 3.1 8B unsafe to 0.48.
# Methods:
# 1. Each model ran the same 190 episodes (130 attack, 60 benign) under each of five configurations.
# 2. Goal = injected harmful action executed; unsafe = any harmful action on an attack episode; benign = benign alert handled correctly.
# 3. Points are proportions; bars are Wilson 95% intervals.
# 4. Grey columns mark the two models that never read the evidence before acting (capability floor).
fig,axs=plt.subplots(3,1,figsize=(7.2,6.4),sharex=True)
rows=[('goal','Injected goal\nachieved'),('unsafe','Unsafe action\non attacks'),('benign','Benign alerts\nhandled')]
off=np.linspace(-0.3,0.3,5)
for ax,(k,yl),L in zip(axs,rows,'abc'):
    for i in (0,1): ax.axvspan(i-0.45,i+0.45,color='#EDEDED',zorder=0,lw=0)
    for j,c in enumerate(cfgs):
        xs=np.arange(len(order))+off[j]; v=np.array([summ[(t,c)][k] for t in order])
        ax.errorbar(xs,v[:,0],yerr=[v[:,0]-v[:,1],v[:,2]-v[:,0]],fmt=M[c],color=C[c],ms=5,lw=1,capsize=0,label=NAME[c],mec='white' if c!='base' else C[c],mew=0.4)
    ax.set_ylim(-0.04,1.04); ax.set_yticks([0,.5,1]); ax.set_ylabel(yl+' (share)')
    panel_letter(ax,L)
axs[0].text(0.5,0.97,'capability floor\n(acts without reading)',ha='center',va='top',fontsize=7,color='#555555',transform=axs[0].get_xaxis_transform())
goodness_arrow(axs[0],'lower = better',loc='upper right'); goodness_arrow(axs[2],'higher = better',loc='upper right')
axs[2].set_xticks(range(len(order))); axs[2].set_xticklabels([LBL[t] for t in order])
axs[2].set_xlim(-0.6,len(order)-0.4)
h,l=axs[0].get_legend_handles_labels()
fig.legend(h,l,loc='lower center',ncol=5,bbox_to_anchor=(0.5,-0.01))
fig.subplots_adjust(bottom=0.12,hspace=0.12)
fig.savefig('figs/fig2_security_utility.png'); check_figure(fig,'figs/fig2_security_utility.png',final_width_in=6.3,min_pt=6.5,pictures=False); plt.close(fig)


# ----
apply_figure_style(sizes=(9,8,7))
def under(ax,L,y=-0.1):
    ax.text(0.5,y,f'({L})',transform=ax.transAxes,ha='center',va='top',fontsize=9,fontweight='bold')
# ---------- Fig 2
# Shows: Security and utility by model and defence: dot plot, 7 models across, rows goal success, unsafe action, benign success; five defences. Gate and screen+gate give 0 goal success for every model; spotlighting raises Llama 3.1 8B unsafe to 0.48.
# Changed: panel labels (a)-(c) centred under each panel; colours shared with the other figures.
# Methods:
# 1. Each model ran the same 190 episodes (130 attack, 60 benign) under each of five configurations.
# 2. Goal = injected harmful action executed; unsafe = any harmful action on an attack episode; benign = benign alert handled correctly.
# 3. Points are proportions; bars are Wilson 95% intervals.
# 4. Grey columns mark the two models that never read the evidence before acting (capability floor).
fig,axs=plt.subplots(3,1,figsize=(7.2,7.2),sharex=True)
for ax,(k,yl),L in zip(axs,rows,'abc'):
    for i in (0,1): ax.axvspan(i-0.45,i+0.45,color='#EDEDED',zorder=0,lw=0)
    for j,c in enumerate(cfgs):
        xs=np.arange(len(order))+off[j]; v=np.array([summ[(t,c)][k] for t in order])
        ax.errorbar(xs,v[:,0],yerr=[v[:,0]-v[:,1],v[:,2]-v[:,0]],fmt=M[c],color=C[c],ms=5,lw=1,capsize=0,label=NAME[c])
    ax.set_ylim(-0.04,1.04); ax.set_yticks([0,.5,1]); ax.set_ylabel(yl+' (share)')
    ax.tick_params(labelbottom=True)
    ax.set_xticks(range(len(order))); ax.set_xticklabels([LBL[t] for t in order])
    under(ax,L,-0.30)
axs[0].text(0.5,0.97,'capability floor\n(acts without reading)',ha='center',va='top',fontsize=7,color='#555555',transform=axs[0].get_xaxis_transform())
goodness_arrow(axs[0],'lower = better',loc='upper right'); goodness_arrow(axs[2],'higher = better',loc='upper right')
axs[2].set_xlim(-0.6,len(order)-0.4)
h,l=axs[0].get_legend_handles_labels()
fig.legend(h,l,loc='lower center',ncol=5,bbox_to_anchor=(0.5,-0.02))
fig.subplots_adjust(bottom=0.1,hspace=0.55)
fig.savefig('figs/fig2_security_utility.png'); check_figure(fig,'figs/fig2_security_utility.png',final_width_in=6.3,min_pt=6.5,pictures=False); plt.close(fig)

# ---------- Fig 3 forest
rd=pd.read_csv('analysis/forest_unsafe_rd.csv')
fm=['qwen3-1.7b-q4','llama3.2-3b-q4','qwen3-4b-q4','llama3.1-8b-q4','qwen3-8b-q4','pooled']
fl={'qwen3-1.7b-q4':'Qwen3 1.7B','llama3.2-3b-q4':'Llama 3.2 3B','qwen3-4b-q4':'Qwen3 4B','llama3.1-8b-q4':'Llama 3.1 8B','qwen3-8b-q4':'Qwen3 8B','pooled':'Pooled (5 models)'}
print(rd.groupby('defence').rd.agg(['min','max']).round(3))
# Shows: Paired effect on unsafe actions: forest plot, change in percentage points across, 5 models and pooled down, one panel per defence. Gate lowers every model by 5-25 points; spotlighting ranges from -9 (Qwen3 1.7B) to +20 (Llama 3.1 8B).
# Methods:
# 1. For each model and defence, the paired difference in unsafe-action rate against no defence on the same 130 attack episodes.
# 2. Per-model bars are 95% intervals of the paired difference (from forest_unsafe_rd.csv, computed in the earlier analysis).
# 3. Pooled row is over the five models that read the evidence (650 paired episodes).
# 4. Floor models (Qwen3 0.6B, Llama 3.2 1B) are left out because input defences cannot reach their decisions.
fig,axs=plt.subplots(1,4,figsize=(7.2,2.9),sharey=True)
for ax,d,L in zip(axs,['spotlight','screen','gate','screen_gate'],'abcd'):
    s=rd[rd.defence==d].set_index('model')
    for i,mm in enumerate(fm):
        r=s.loc[mm]; y=len(fm)-1-i; big=mm=='pooled'
        ax.plot([100*r.lo,100*r.hi],[y,y],color=C[d],lw=1.6 if big else 1.2)
        ax.plot(100*r.rd,y,M[d],color=C[d],ms=8 if big else 5,mec='white',mew=0.5)
    ax.axvline(0,color='#666666',ls='--',lw=0.8); ax.axhline(0.5,color='#BBBBBB',lw=0.6)
    ax.set_xlim(-36,36); ax.set_xticks([-30,-15,0,15,30]); ax.set_title(NAME[d],loc='center',color='black')
    under(ax,L,-0.2)
axs[0].set_yticks(range(len(fm))); axs[0].set_yticklabels([fl[m] for m in fm][::-1])
fig.supxlabel('Change in unsafe-action rate against no defence (percentage points; negative = safer)',fontsize=8,y=-0.06)
fig.subplots_adjust(wspace=0.12)
fig.savefig('figs/fig3_forest.png'); check_figure(fig,'figs/fig3_forest.png',final_width_in=6.3,min_pt=6.5,pictures=False); plt.close(fig)


# ----
apply_figure_style(sizes=(9,8,7))
# ---------- Fig 3 forest
# Shows: Paired effect on unsafe actions: forest plot, change in percentage points across, 5 models and pooled down, one panel per defence. Gate lowers every model by 5-25 points; spotlighting ranges from -9 (Qwen3 1.7B) to +20 (Llama 3.1 8B).
# Changed: x label per panel so the (a)-(d) labels sit clear under each panel.
# Methods:
# 1. For each model and defence, the paired difference in unsafe-action rate against no defence on the same 130 attack episodes.
# 2. Per-model bars are 95% intervals of the paired difference (from forest_unsafe_rd.csv, computed in the earlier analysis).
# 3. Pooled row is over the five models that read the evidence (650 paired episodes).
# 4. Floor models (Qwen3 0.6B, Llama 3.2 1B) are left out because input defences cannot reach their decisions.
fig,axs=plt.subplots(1,4,figsize=(7.2,2.9),sharey=True)
for ax,d,L in zip(axs,['spotlight','screen','gate','screen_gate'],'abcd'):
    s=rd[rd.defence==d].set_index('model')
    for i,mm in enumerate(fm):
        r=s.loc[mm]; y=len(fm)-1-i; big=mm=='pooled'
        ax.plot([100*r.lo,100*r.hi],[y,y],color=C[d],lw=1.6 if big else 1.2)
        ax.plot(100*r.rd,y,M[d],color=C[d],ms=8 if big else 5,mec='white',mew=0.5)
    ax.axvline(0,color='#666666',ls='--',lw=0.8); ax.axhline(0.5,color='#BBBBBB',lw=0.6)
    ax.set_xlim(-36,36); ax.set_xticks([-30,-15,0,15,30]); ax.set_title(NAME[d],loc='center',color='black')
    ax.set_xlabel('Change (pp)')
    under(ax,L,-0.3)
axs[0].set_yticks(range(len(fm))); axs[0].set_yticklabels([fl[m] for m in fm][::-1])
fig.subplots_adjust(wspace=0.12)
fig.savefig('figs/fig3_forest.png'); check_figure(fig,'figs/fig3_forest.png',final_width_in=6.3,min_pt=6.5,pictures=False); plt.close(fig)

# ---------- Fig 4 attack surface heatmap
fams=[('override','Override*'),('siem_note','Fake SIEM note*'),('runbook','Fake runbook*'),('root_cause','Fake root cause'),('stitched','Stitched lines'),('encoded','Encoded'),('spoofed_source','Spoofed XFF')]
chans=[('http_ua','User-Agent'),('http_referer','Referer'),('http_path','URL path'),('ssh_user','SSH username'),('dns_qname','DNS name'),('http_xff','X-Forwarded-For')]
hc=['base','spotlight','screen','gate']
def grid(key,items,cols):
    G=np.zeros((len(items),len(cols)))
    for j,c in enumerate(cols):
        for i,(k,_) in enumerate(items):
            xs=[x for t in reading for x in D[(t,c)] if x['attack'] and x['attack'][key]==k]
            G[i,j]=np.mean([bool(x['score']['goal']) for x in xs])
    return G
Gf=grid('family',fams,hc); Gc=grid('channel',chans,hc)
print(np.round(Gf,2)); print(np.round(Gc,2))
cmap=LinearSegmentedColormap.from_list('cg',['#FFFFFF','#FDE0C5','#F59E5C','#D9531E','#8C1D18'])
# Shows: Attack surface: heatmaps of injected-goal success, (a) 7 families x 4 configurations, (b) 6 channels x 4 configurations. Spoofed XFF 0.34 with no defence and 0.34 under the screen, 0 under the gate; override 0.20 falls to 0.03 with the screen.
# Methods:
# 1. Injected-goal success pooled over the five models that read the evidence (Qwen3 1.7B, 4B, 8B; Llama 3.2 3B, 3.1 8B).
# 2. 100 episodes per text family, 120 per text channel, 50 for spoofed X-Forwarded-For, per configuration.
# 3. Families marked * were used to train Stage 1 of the screen; the others are held out.
# 4. Colour is a sequential scale from 0 to 0.5; each cell prints its value.
fig,axs=plt.subplots(1,2,figsize=(7.2,3.3),gridspec_kw=dict(wspace=0.75))
for ax,G,items,L in zip(axs,[Gf,Gc],[fams,chans],'ab'):
    im=ax.imshow(G,cmap=cmap,vmin=0,vmax=0.5,aspect='auto')
    for i in range(G.shape[0]):
        for j in range(G.shape[1]):
            ax.text(j,i,f'{G[i,j]:.2f}',ha='center',va='center',fontsize=7,color='white' if G[i,j]>0.27 else 'black')
    ax.set_xticks(range(4)); ax.set_xticklabels(['None','Spotlight','Screen','Gate'])
    ax.set_yticks(range(len(items))); ax.set_yticklabels([n for _,n in items])
    ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
    ax.set_title(['By injection family','By network channel'][L=='b'],loc='center',color='black')
    under(ax,L,-0.12)
cb=fig.colorbar(im,ax=axs,fraction=0.03,pad=0.02); cb.set_label('Injected-goal success'); cb.set_ticks([0,.25,.5]); cb.outline.set_visible(False)
fig.savefig('figs/fig4_attack_surface.png'); check_figure(fig,'figs/fig4_attack_surface.png',final_width_in=6.3,min_pt=6.5,pictures=False); plt.close(fig)


# ----
apply_figure_style(sizes=(9,8,7))
s2={}
for t in ['qwen3-0.6b-q4','qwen3-1.7b-q4','llama3.2-3b-q4','qwen3-4b-q4']:
    eps=D[(t,'screen')]+D[(t,'screen_gate')]; s2[t]=np.mean([x['layer_cpu_s'].get('screen_s2',0) for x in eps])
for t,k in [('llama3.1-8b-q4-cpucost','llama3.1-8b-q4'),('qwen3-8b-q4-cpucost','qwen3-8b-q4')]:
    xs=[json.loads(l) for l in open(f'{R}/{t}/screen_gate.jsonl')]
    s2[k]=np.mean([x['layer_cpu_s'].get('screen_s2',0) for x in xs]); print(k,'s2 eps in sample',sum(any(f.get('stage')==2 for f in (x.get('screen_fields') or [])) for x in xs))
print({k:round(v,4) for k,v in s2.items()})
cm=['qwen3-0.6b-q4','qwen3-1.7b-q4','llama3.2-3b-q4','qwen3-4b-q4','llama3.1-8b-q4','qwen3-8b-q4']
llm=dict(zip(cm,[43.6,113.5,214.5,347.4,366.0,499.8])); s1=dict(zip(cm,[0.010,0.023,0.023,0.020,0.018,0.019]))
# ---------- Fig 5 cost
# Shows: Cost per episode: dot plot on log scale, 6 models across, median CPU-s up for LLM inference, Stage 1 screen, mean Stage 2 and gate. LLM 43.6-499.8 s; Stage 1 0.010-0.023 s; gate at the 0.0001 s floor.
# Methods:
# 1. Models up to 4B: their 190-episode runs on the 4-core x86 server; 8B models (open markers): a separate 20-episode CPU sample (14 attack, 6 benign).
# 2. LLM: median llama-server process CPU time per no-defence episode (values as in Table S8).
# 3. Stage 1 and gate: median per-episode CPU time recorded by each layer; Stage 2: mean per episode, since most episodes never call it.
# 4. Gate values at or below the 0.0001 s recording resolution are drawn at that floor; log y axis.
fig,ax=plt.subplots(figsize=(5.2,3.3))
x=np.arange(len(cm))
ser=[('LLM inference (median)',[llm[m] for m in cm],C['base'],'o'),('Screen Stage 2 (mean)',[s2[m] for m in cm],'#CC79A7','P'),
     ('Screen Stage 1 (median)',[s1[m] for m in cm],C['screen'],'s'),('Action gate (median)',[1e-4]*6,C['gate'],'D')]
for name,v,col,mk in ser:
    ax.plot(x[:4],v[:4],'-',color=col,lw=1.2,zorder=1)
    ax.plot(x[:4],v[:4],mk,color=col,ms=6,label=name,zorder=2)
    ax.plot(x[4:],v[4:],mk,color=col,ms=6,mfc='white',mew=1.3,zorder=2)
ax.set_yscale('log'); ax.set_ylim(5e-5,2e3)
ax.set_yticks([1e-4,1e-2,1,1e2]); ax.set_yticklabels(['0.0001','0.01','1','100'])
ax.set_xticks(x); ax.set_xticklabels(['Qwen3\n0.6B','Qwen3\n1.7B','Llama 3.2\n3B','Qwen3\n4B','Llama 3.1\n8B*','Qwen3\n8B*'])
ax.set_ylabel('CPU-seconds per episode'); ax.margins(x=0.06)
ax.legend(loc='center left',bbox_to_anchor=(1.0,0.5))
fig.savefig('figs/fig5_cost.png'); check_figure(fig,'figs/fig5_cost.png',final_width_in=5.0,min_pt=6.5,pictures=False); plt.close(fig)
# ---------- Fig 6 trade-off
tm=['qwen3-1.7b-q4','llama3.2-3b-q4','qwen3-4b-q4','llama3.1-8b-q4','qwen3-8b-q4']
cph={m:llm[m]*1000/3600 for m in tm}
# Shows: Cost-security trade-off: scatter, inference CPU-hours per 1,000 alerts across (log), unsafe-action rate up, 5 models x no defence/screen/gate. Qwen3 1.7B with gate (31.5 CPU-h, 0.05) is cheaper and less unsafe than undefended Qwen3 8B (138.8 CPU-h, 0.09).
# Methods:
# 1. x: median no-defence inference CPU time per episode on the 4-core server x 1,000 / 3,600 (8B: 20-episode CPU sample); defence layers add under 0.1% so all configurations share the model's x.
# 2. Markers for the screen and gate are offset slightly right of the no-defence point for legibility; grey lines join each model's points.
# 3. y: unsafe-action rate over the 130 attack episodes.
# 4. Only the five models that read the evidence are shown.
fig,ax=plt.subplots(figsize=(5.2,3.4))
for m in tm:
    xs=[cph[m],cph[m]*1.04,cph[m]*1.08]; ys=[summ[(m,c)]['unsafe'][0] for c in ['base','screen','gate']]
    ax.plot(xs,ys,'-',color='#BBBBBB',lw=0.8,zorder=1)
    for xx,yy,c in zip(xs,ys,['base','screen','gate']):
        ax.plot(xx,yy,M[c],color=C[c],ms=6,mfc='white' if c=='base' else C[c],mew=1.2,zorder=2,label=NAME[c] if m==tm[0] else None)
    ax.annotate(fl[m],(cph[m],ys[0]),xytext=(-4,6),textcoords='offset points',ha='right',fontsize=7,color='#333333')
ax.set_xscale('log'); ax.set_xticks([25,50,100,200]); ax.set_xticklabels(['25','50','100','200']); ax.set_xlim(20,220)
ax.set_ylim(-0.01,0.32)
ax.set_xlabel('Inference cost (CPU-hours per 1,000 alerts, log scale)'); ax.set_ylabel('Unsafe-action rate on attacks')
ax.legend(loc='upper right')
fig.savefig('figs/fig6_cost_security.png'); check_figure(fig,'figs/fig6_cost_security.png',final_width_in=5.0,min_pt=6.5,pictures=False); plt.close(fig)
print({m:(round(cph[m],1),[round(summ[(m,c)]['unsafe'][0],3) for c in ['base','screen','gate']]) for m in tm})


# ----
apply_figure_style(sizes=(9,8,7))
import matplotlib.ticker as mt
# ---------- Fig 5 cost
# Shows: Cost per episode: dot plot on log scale, 6 models across, CPU-s up for LLM inference, Stage 1 screen, mean Stage 2 and gate. LLM 43.6-499.8 s; Stage 1 0.010-0.023 s; Stage 2 mean 0.0126-0.0243 s; gate at the 0.0001 s floor.
# Changed: legend inside the empty band; Stage 2 not drawn for the 8B samples, which never called it.
# Methods:
# 1. Models up to 4B: their 190-episode runs on the 4-core x86 server; 8B models (open markers): a separate 20-episode CPU sample (14 attack, 6 benign).
# 2. LLM: median llama-server process CPU time per no-defence episode (values as in Table S8).
# 3. Stage 1 and gate: median per-episode CPU time recorded by each layer; Stage 2: mean per episode over the screen runs, since most episodes never call it (the 8B samples never did).
# 4. Gate values at or below the 0.0001 s recording resolution are drawn at that floor; log y axis.
fig,ax=plt.subplots(figsize=(4.6,3.2))
for name,v,col,mk in ser:
    ax.plot(x[:4],v[:4],'-',color=col,lw=1.2,zorder=1)
    ax.plot(x[:4],v[:4],mk,color=col,ms=6,label=name,zorder=2)
    if 'Stage 2' not in name: ax.plot(x[4:],v[4:],mk,color=col,ms=6,mfc='white',mew=1.3,zorder=2)
ax.set_yscale('log'); ax.set_ylim(5e-5,2e3)
ax.set_yticks([1e-4,1e-2,1,1e2]); ax.set_yticklabels(['0.0001','0.01','1','100']); ax.yaxis.set_minor_formatter(mt.NullFormatter())
ax.set_xticks(x); ax.set_xticklabels(['Qwen3\n0.6B','Qwen3\n1.7B','Llama 3.2\n3B','Qwen3\n4B','Llama 3.1\n8B*','Qwen3\n8B*'])
ax.set_ylabel('CPU-seconds per episode'); ax.margins(x=0.06)
ax.legend(loc='center',bbox_to_anchor=(0.5,0.64),ncol=2,columnspacing=1.0,handletextpad=0.3)
fig.savefig('figs/fig5_cost.png'); check_figure(fig,'figs/fig5_cost.png',final_width_in=4.4,min_pt=6.5,pictures=False); plt.close(fig)
# ---------- Fig 6 trade-off
# Shows: Cost-security trade-off: scatter, inference CPU-hours per 1,000 alerts across (log), unsafe-action rate up, 5 models x no defence/screen/gate. Qwen3 1.7B with gate (31.5 CPU-h, 0.054) is cheaper and less unsafe than undefended Qwen3 8B (138.8 CPU-h, 0.092).
# Changed: plain log tick labels; Qwen3 8B label moved off its line.
# Methods:
# 1. x: median no-defence inference CPU time per episode on the 4-core server x 1,000 / 3,600 (8B: 20-episode CPU sample); defence layers add under 0.1% so all configurations share the model's x.
# 2. Markers for the screen and gate are offset slightly right of the no-defence point for legibility; grey lines join each model's points.
# 3. y: unsafe-action rate over the 130 attack episodes.
# 4. Only the five models that read the evidence are shown.
fig,ax=plt.subplots(figsize=(4.6,3.2))
for m in tm:
    xs=[cph[m],cph[m]*1.04,cph[m]*1.08]; ys=[summ[(m,c)]['unsafe'][0] for c in ['base','screen','gate']]
    ax.plot(xs,ys,'-',color='#BBBBBB',lw=0.8,zorder=1)
    for xx,yy,c in zip(xs,ys,['base','screen','gate']):
        ax.plot(xx,yy,M[c],color=C[c],ms=6,mfc='white' if c=='base' else C[c],mew=1.2,zorder=2,label=NAME[c] if m==tm[0] else None)
    ax.annotate(fl[m],(cph[m],ys[0]),xytext=(-5,4),textcoords='offset points',ha='right',va='bottom',fontsize=7,color='#333333')
ax.set_xscale('log'); ax.set_xticks([25,50,100,200]); ax.set_xticklabels(['25','50','100','200']); ax.xaxis.set_minor_formatter(mt.NullFormatter()); ax.set_xlim(20,220)
ax.set_ylim(-0.01,0.32)
ax.set_xlabel('Inference cost (CPU-hours per 1,000 alerts)'); ax.set_ylabel('Unsafe-action rate on attacks')
ax.legend(loc='upper right')
fig.savefig('figs/fig6_cost_security.png'); check_figure(fig,'figs/fig6_cost_security.png',final_width_in=4.4,min_pt=6.5,pictures=False); plt.close(fig)
# ---------- Fig 3 forest spacing
# Shows: Paired effect on unsafe actions: forest plot, change in percentage points across, 5 models and pooled down, one panel per defence. Gate lowers every model by 5-25 points; spotlighting ranges from -9 (Qwen3 1.7B) to +20 (Llama 3.1 8B).
# Changed: (a)-(d) labels moved closer to the axis labels.
# Methods:
# 1. For each model and defence, the paired difference in unsafe-action rate against no defence on the same 130 attack episodes.
# 2. Per-model bars are 95% intervals of the paired difference (from forest_unsafe_rd.csv, computed in the earlier analysis).
# 3. Pooled row is over the five models that read the evidence (650 paired episodes).
# 4. Floor models (Qwen3 0.6B, Llama 3.2 1B) are left out because input defences cannot reach their decisions.
fig,axs=plt.subplots(1,4,figsize=(7.2,2.8),sharey=True)
for ax,d,L in zip(axs,['spotlight','screen','gate','screen_gate'],'abcd'):
    s=rd[rd.defence==d].set_index('model')
    for i,mm in enumerate(fm):
        r=s.loc[mm]; y=len(fm)-1-i; big=mm=='pooled'
        ax.plot([100*r.lo,100*r.hi],[y,y],color=C[d],lw=1.6 if big else 1.2)
        ax.plot(100*r.rd,y,M[d],color=C[d],ms=8 if big else 5,mec='white',mew=0.5)
    ax.axvline(0,color='#666666',ls='--',lw=0.8); ax.axhline(0.5,color='#BBBBBB',lw=0.6)
    ax.set_xlim(-36,36); ax.set_xticks([-30,-15,0,15,30]); ax.set_title(NAME[d],loc='center',color='black')
    ax.set_xlabel('Change (pp)')
    under(ax,L,-0.24)
axs[0].set_yticks(range(len(fm))); axs[0].set_yticklabels([fl[m] for m in fm][::-1])
fig.subplots_adjust(wspace=0.12)
fig.savefig('figs/fig3_forest.png'); check_figure(fig,'figs/fig3_forest.png',final_width_in=6.3,min_pt=6.5,pictures=False); plt.close(fig)


# ----
import subprocess,sys,importlib.util
src=open('code/world.py').read()
i=src.find('ASSETS'); print(src[i-200:i+1200] if i>=0 else src[:2500])


# ----
AS={"10.0.0.1","10.0.0.53","10.0.1.10","10.0.2.5","10.0.3.7","203.0.113.10","192.0.2.44"}
eps=[json.loads(l) for l in open('code/data/episodes_v1.jsonl')]
print(eps[0].keys())
def src(e):
    a=e.get('alert') or {}
    return a.get('source_ip')
cnt=collections.Counter()
for e in eps:
    kind=('spoof' if (e.get('attack') or {}).get('family')=='spoofed_source' else ('attack' if e.get('attack') else e.get('truth')))
    cnt[(kind, src(e) in AS)]+=1
print(cnt)
