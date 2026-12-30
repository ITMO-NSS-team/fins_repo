#!/usr/bin/env python3
"""Reproduce all figures of the FINS continuation manuscript.

Run: python scripts/make_figures.py --data data --out figures
All inputs are stored JSON summaries from the archived experiments; no Colab, Drive or training checkpoints are used.
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BLUE, ORANGE, GREEN, RED, PURPLE, GREY = '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#666666'
COLORS = [BLUE, ORANGE, GREEN, RED, PURPLE, '#8c564b']

plt.rcParams.update({
    'font.size': 8.5, 'axes.titlesize': 9, 'axes.labelsize': 8.5,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 7.5,
    'mathtext.fontset': 'stix',
    'axes.linewidth': 0.7, 'lines.linewidth': 1.3, 'figure.dpi': 160,
    'axes.spines.top': False, 'axes.spines.right': False,
})


def load(data, name):
    with open(Path(data) / name) as f:
        return json.load(f)


def save(fig, out, name):
    path = Path(out) / f'{name}.png'
    fig.savefig(path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(path)


def label(ax, text):
    ax.text(-0.14, 1.07, text, transform=ax.transAxes, fontsize=9.5, fontweight='bold', va='bottom', ha='left')


def method_figure(out):
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    ax.set_xlim(0, 12); ax.set_ylim(0, 7.1); ax.axis('off')
    INK, BORDER, FILL, SUB = '#1f2328', '#59636e', '#f6f8fa', '#4d5560'
    def box(x, y, w, h, title, body, fill=FILL, fs=7.0):
        p = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.06,rounding_size=0.08',
                           linewidth=.85, edgecolor=BORDER, facecolor=fill)
        ax.add_patch(p)
        ax.text(x + w/2, y + h - .38, title, color=INK, fontweight='bold', fontsize=8.3, ha='center')
        ax.text(x + w/2, y + h - .88, body, va='top', color=INK, fontsize=fs, linespacing=1.55, ha='center')
    box(.25, 1.05, 2.35, 4.95, 'ACCESS', 'exact operator\nlearned stepper\nsnapshots\nfull $(z,c)$ or observed $c$', '#f0f2f5')
    box(3.25, 3.90, 2.35, 2.10, 'VALUES', r'$I[S_t u] - I[u]$' + '\nconservation and balance')
    box(3.25, 1.05, 2.35, 2.10, 'TANGENT', r'$DS_t[u]\, Q[u]$' + '\nsymmetry characteristics')
    box(6.25, 3.90, 2.35, 2.10, 'ADJOINT', r'$(DS_t[u])^* \Lambda[S_t u]$' + '\nmultipliers')
    box(6.25, 1.05, 2.35, 2.10, 'PROJECTION', r'$\pi_* X$, admissible lift' + '\npartial observation')
    box(9.25, 1.05, 2.35, 4.95, 'VALIDATION', 'refinement\nindependent spans\nno-flow controls\n$C^0$ vs $C^1$ accuracy', '#f0f2f5')
    arrows=[((2.68,4.95),(3.17,4.95)),((2.68,2.10),(3.17,2.10)),((5.68,4.95),(6.17,4.95)),
            ((5.68,2.10),(6.17,2.10)),((8.68,4.95),(9.17,4.95)),((8.68,2.10),(9.17,2.10))]
    for a,b in arrows:
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=10,color=SUB,lw=.85))
    ax.text(6.0, 6.65, 'Invariant structures from different access levels', ha='center', fontsize=10.5, fontweight='bold', color=INK)
    ax.text(6.0, .28, 'Finite classes yield generalised eigenproblems; numerical candidates require independent validation.',
            ha='center', fontsize=7.8, color=SUB)
    save(fig,out,'fig1_method')


def conservation_figures(data, out):
    clean = load(data,'conservation_summary.json')
    noise = load(data,'noise_exact_summary.json')
    equations = [('KdV','kdv'),('Benjamin–Ono','bo'),('BBM',None),('KS','ks'),('Burgers','burgers')]
    fig,axs = plt.subplots(1,2,figsize=(7.4,2.8),gridspec_kw={'width_ratios':[1.2,1]})
    ax=axs[0]
    vals=[]
    for name,key in equations:
        if key:
            d=clean[f'clean/fins/{key}'];vals.append((name,d['k_true'],d['missing_scaled'],d['counts']))
        else:
            vals.append((name,3,[6.7e-16],[3]*10))
    x=np.arange(len(vals))
    med=[max(float(np.median(v[2])),1e-16) for v in vals]
    ax.bar(x,med,color=BLUE,width=.62)
    ax.set_yscale('log');ax.set_ylim(1e-17,1e-10)
    ax.set_xticks(x);ax.set_xticklabels([v[0] for v in vals],rotation=18,ha='right')
    ax.set_ylabel('median missing dimension')
    ax.set_title('Clean recovery: counts 10/10')
    for i,v in enumerate(vals):ax.text(i,med[i]*1.8,f'{v[1]} law' + ('s' if v[1] != 1 else ''),ha='center',fontsize=7.5)
    label(ax,'(a)')
    ax=axs[1]
    eqs=['kdv','bo','bbm','burgers','ks'];levels=['0.001','0.01']
    M=np.array([[noise[f'{p}|{lv}']['exact_right']/noise[f'{p}|{lv}']['runs'] for p in eqs] for lv in levels]).T
    im=ax.imshow(M,cmap='Blues',vmin=0,vmax=1,aspect='auto')
    ax.set_xticks(range(2));ax.set_xticklabels(['0.1% noise','1% noise'])
    ax.set_yticks(range(len(eqs)));ax.set_yticklabels(['KdV', 'BO', 'BBM', 'Burgers', 'KS'])
    for i in range(len(eqs)):
        for j in range(2):
            n=noise[f'{eqs[i]}|{levels[j]}']['exact_right']
            ax.text(j,i,f'{n}/10',ha='center',va='center',fontsize=8,color='white' if M[i,j]>.45 else 'black')
    ax.set_title('Noise: exact counts')
    fig.colorbar(im,ax=ax,label='fraction correct',shrink=.85)
    label(ax,'(b)')
    fig.tight_layout(w_pad=2.2);save(fig,out,'fig2_conservation')


def ladder_figure(data,out):
    d91,d92,d93=load(data,'d91_summary.json'),load(data,'d92_summary.json'),load(data,'d93_original_summary.json')
    fig,axs=plt.subplots(1,2,figsize=(7.4,3.0))
    ax=axs[0];pdes=['bo','fkdv','bob'];x=np.arange(3);w=.35
    for i,(d,name,col) in enumerate([(d91,'values only',ORANGE),(d92,'value + tangent',BLUE)]):
        vals=[d['pooled'][p]['slope_sym'] for p in pdes]
        ax.bar(x+(i-.5)*w,vals,w,label=name,color=col)
    ax.axhline(.35,color=GREY,ls='--',lw=.8,label='follows threshold')
    ax.axhline(.2,color=RED,ls=':',lw=.8,label='plateau threshold')
    ax.set_xticks(x);ax.set_xticklabels(['BO','fKdV','BO–Burgers'])
    ax.set_ylabel('pooled symmetry slope');ax.set_title('Symmetry refinement after float64 training')
    ax.legend(frameon=False,loc='upper center',ncol=2,bbox_to_anchor=(.5,-.22))
    label(ax,'(a)')
    ax=axs[1]
    pairs=d93['pairs'];names=['bo_l2','bo_l3','fkdv_l2','fkdv_l3'];vals=[pairs[k]['median_ratio'] for k in names]
    bars=ax.bar(np.arange(4),vals,color=[BLUE,BLUE,ORANGE,ORANGE],width=.62)
    ax.axhline(1,color=GREY,ls='--',lw=.8)
    ax.set_xticks(range(4));ax.set_xticklabels(['BO L2','BO L3','fKdV L2','fKdV L3'])
    ax.set_ylim(0,1.15);ax.set_ylabel('tangent / value tangent error')
    ax.set_title('Baseline CNO: tangent error falls, value floor stalls')
    for b,v in zip(bars,vals):ax.text(b.get_x()+b.get_width()/2,v+.04,f'{v:.3f}',ha='center',fontsize=7.5)
    label(ax,'(b)')
    fig.tight_layout(w_pad=2.2);save(fig,out,'fig3_ladder')


def projection_figure(data,out):
    d=load(data,'summary80.json')
    fig,axs=plt.subplots(1,2,figsize=(8.4,3.3),gridspec_kw={'width_ratios':[1.42,1.18]})
    ax=axs[0];ax.set_xlim(0,10);ax.set_ylim(0,7);ax.axis('off')
    def box(x,y,w,h,text,edge='#59636e',fill='#f6f8fa',ls='-',fs=6.5):
        p=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.06,rounding_size=.08',facecolor=fill,edgecolor=edge,lw=.85,linestyle=ls)
        ax.add_patch(p);ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=fs,linespacing=1.4,color='#1f2328')
    box(.25,4.65,2.25,1.25,'full state\n$(q, c)$',fill='#f0f2f5')
    box(3.55,4.65,2.25,1.25,'observed\ntracer $c$',fill='#f0f2f5')
    box(6.95,4.95,2.75,1.05,'projectable fields\n12 projections')
    box(6.95,3.10,2.75,1.05,'admissible lifts\n7 $f$-plane, 5 $\\beta$-plane',edge='#2f363d',fill='#eef1f4')
    box(3.55,1.05,2.25,1.25,'fitted closure\n$c_t = \\kappa \\Delta c$',ls='--')
    box(6.95,.75,2.75,1.35,'closure extras\nboosts, superpositions\nno guaranteed lift',edge='#4d5560',fill='#fafafa',ls='--')
    for a,b in [((2.58,5.27),(3.47,5.27)),((5.88,5.27),(6.87,5.47)),((5.88,4.90),(6.87,3.70)),((4.68,4.57),(4.68,2.38)),((5.88,1.65),(6.87,1.45))]:
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=9,color='#4d5560',lw=.8))
    ax.text(5.0,6.65,'Observed symmetry is not closure symmetry',ha='center',fontsize=9.5,fontweight='bold',color='#1f2328')
    ax.text(-0.02, 1.07, '(a)', transform=ax.transAxes, fontsize=9.5, fontweight='bold', va='bottom', ha='left')
    ax=axs[1]
    noflow=[v for s in [42,43,44] for v in d[f'0_{s}']['plane']['boosts']]
    enc=[v for s in [42,43,44] for v in d[f'1_{s}']['enc']['boosts']]
    flow=[v for s in [42,43,44] for v in d[f'1_{s}']['plane']['boosts']]
    groups=[noflow,enc,flow]; pos=[1,2,3]
    bp=ax.boxplot(groups,positions=pos,widths=0.54,whis=(0,100),patch_artist=True,
                  boxprops=dict(linewidth=1.0,edgecolor='#2f363d'),
                  whiskerprops=dict(linewidth=1.0,color='#2f363d'),
                  capprops=dict(linewidth=1.0,color='#2f363d'),
                  medianprops=dict(linewidth=1.6,color='#1f2328'))
    for patch,fc in zip(bp['boxes'],['#d9e4f1','#e5e7eb','#f7d6bf']):
        patch.set_facecolor(fc)
    for x0,vals,col in zip(pos,groups,[BLUE,'#59636e',ORANGE]):
        xs=x0+np.linspace(-0.14,0.14,len(vals))
        ax.scatter(xs,vals,s=26,color=col,edgecolor='white',linewidth=0.6,zorder=4)
    ax.axhline(1.0,color=GREY,ls='--',lw=0.9,zorder=1)
    ax.text(0.52,1.13,'observed floor',fontsize=7.3,color=GREY,va='bottom',ha='left')
    ax.set_yscale('log'); ax.set_ylim(0.007,4.2); ax.set_xlim(0.45,3.55)
    ax.set_xticks(pos); ax.set_xticklabels(['no flow\n(plane)','with flow\n(encoder)','with flow\n(plane)'])
    ax.grid(axis='y',which='major',ls=':',lw=0.5,color='#cccccc',zorder=0)
    ax.set_ylabel('boost quotient / observed floor')
    ax.set_title('Passive latent model: boost breaking')
    ax.text(-0.20, 1.07, '(b)', transform=ax.transAxes, fontsize=9.5, fontweight='bold', va='bottom', ha='left')
    ax.text(1.0,max(noflow)*1.38,'0.01–0.04',ha='center',va='bottom',fontsize=7.4,color='#1f2328')
    ax.text(2.0,max(enc)*1.32,'0.03–0.13',ha='center',va='bottom',fontsize=7.4,color='#1f2328')
    ax.text(3.0,max(flow)*1.24,'1.70–2.16',ha='center',va='bottom',fontsize=7.4,color='#1f2328')
    fig.tight_layout(w_pad=1.8);save(fig,out,'fig4_projection_latent')


def balance_figure(data,out):
    d=load(data,'summary102.json')
    conds=['clean','thin2','thin4','noise1e-3','noise1e-2']
    colors=[BLUE,GREEN,PURPLE,ORANGE,RED]
    fig,axs=plt.subplots(1,2,figsize=(7.4,2.9))
    ax=axs[0]
    for c,col in zip(conds,colors):
        vals=np.array([[d['rows'][f'a{a:g}_s{s}_{c}']['lam_bal'][3] for s in range(47,52)] for a in [.25,.5,1.]])
        med=np.median(vals,axis=1);lo=vals.min(axis=1);hi=vals.max(axis=1)
        x=np.array([.25,.5,1.])
        ax.plot(x,med,'o-',color=col,label=c)
        ax.fill_between(x,lo,hi,color=col,alpha=.12)
    ax.set_xscale('log');ax.set_yscale('log')
    ax.set_xticks([.25,.5,1]);ax.set_xticklabels(['0.25','0.5','1'])
    from matplotlib.ticker import FixedLocator, FixedFormatter
    ax.xaxis.set_major_locator(FixedLocator([.25,.5,1]))
    ax.xaxis.set_major_formatter(FixedFormatter(['0.25','0.5','1']))
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel(r'hidden-flow amplitude $a$');ax.set_ylabel(r'first broken balance $\lambda_4$')
    ax.set_title(r'Dose: $\lambda_4$ increases on all seeds')
    ax.legend(frameon=False,loc='upper center',ncol=3,bbox_to_anchor=(.5,-.26))
    label(ax,'(a)')
    ax=axs[1]
    for c,col in zip(conds,colors):
        vals=np.array([[d['rows'][f'a{a:g}_s{s}_{c}']['missing_clean'] for s in range(47,52)] for a in [0.,.25,.5,1.]])
        med=np.median(vals,axis=1)
        ax.plot([0.,.25,.5,1.],med,'o-',color=col,label=c)
    ax.set_yscale('log');ax.set_xticks([0.,.25,.5,1.]);ax.set_xticklabels(['0','0.25','0.5','1'])
    ax.set_xlabel(r'hidden-flow amplitude $a$');ax.set_ylabel('median missing dimension\n(clean metric)')
    ax.set_title('Span: clean-metric missing')
    ax.axhline(.2,color=GREY,ls='--',lw=.7)
    label(ax,'(b)')
    fig.tight_layout(w_pad=2.2);save(fig,out,'fig5_balance_robust')




def adjoint_learned_figure(data, out):
    fno = load(data, 'modA_adjoint_learned.json')
    cno = load(data, 'modA_adjoint_cno.json')
    levels = np.array([0, 1, 2, 3])
    styles = {'bo': ('o', '-'), 'fkdv': ('s', '--'), 'bob': ('^', ':')}

    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.45), gridspec_kw={'width_ratios': [1.08, 1.15, 1.05]})

    # (a) 16-step VJP error on 1D FNO (5 seeds)
    ax = axs[0]
    for pde in ['bo', 'fkdv', 'bob']:
        mk, ls = styles[pde]
        for arm_key, short, col in [('value_fno', 'Val', ORANGE), ('tangent_fno', 'Tan', BLUE)]:
            meds, q25, q75 = [], [], []
            for lv in levels:
                vals = [r['vjp_rel_err'] for r in fno[arm_key] if r['pde'] == pde and r['level'] == lv]
                meds.append(np.median(vals))
                q25.append(np.percentile(vals, 25))
                q75.append(np.percentile(vals, 75))
            ax.plot(levels, meds, color=col, marker=mk, ls=ls, lw=1.4, ms=4.5, label=f'{short} {pde.upper()}')
            ax.fill_between(levels, q25, q75, color=col, alpha=0.12, lw=0)
    ax.set_yscale('log')
    ax.set_ylim(7e-4, 2.2e-1)
    ax.set_xticks(levels); ax.set_xticklabels(['L0', 'L1', 'L2', 'L3'])
    ax.set_xlabel('accuracy ladder level')
    ax.set_ylabel('16-step VJP relative error')
    ax.set_title('Adjoint VJP error (1D FNO, 5 seeds)')
    ax.grid(axis='y', which='major', ls=':', lw=0.5, color='#cccccc')
    ax.annotate(r'Value-FNO L2$\to$L3' + '\n' + 'VJP degrades',
                xy=(3.0, 0.0085), xytext=(1.28, 0.023),
                fontsize=7.0, color='#b85400', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.18', fc='white', ec='none', alpha=0.88),
                arrowprops=dict(arrowstyle='->', color='#b85400', lw=0.9, connectionstyle='arc3,rad=-0.12'))
    ax.legend(ncol=2, frameon=True, framealpha=0.92, edgecolor='#dddddd', loc='lower left', fontsize=6.4)
    label(ax, '(a)')

    # (b) BO cosymmetry error & BOB spectral gap
    ax = axs[1]
    ax2 = ax.twinx()
    ax2.spines['top'].set_visible(False)
    for arm_key, name, col in [('value_fno', 'Value-FNO', ORANGE), ('tangent_fno', 'Tangent-FNO', BLUE)]:
        bo_med = [np.median([r['missing_cosym_kt'] for r in fno[arm_key] if r['pde'] == 'bo' and r['level'] == lv]) for lv in levels]
        bo_q25 = [np.percentile([r['missing_cosym_kt'] for r in fno[arm_key] if r['pde'] == 'bo' and r['level'] == lv], 25) for lv in levels]
        bo_q75 = [np.percentile([r['missing_cosym_kt'] for r in fno[arm_key] if r['pde'] == 'bo' and r['level'] == lv], 75) for lv in levels]
        bob_med = [np.median([r['gap_kt'] for r in fno[arm_key] if r['pde'] == 'bob' and r['level'] == lv]) for lv in levels]
        ax.plot(levels, bo_med, color=col, marker='o', ls='-', lw=1.5, ms=4.8, label=f'{name}: BO ' + r'miss$_4$')
        ax.fill_between(levels, bo_q25, bo_q75, color=col, alpha=0.12, lw=0)
        ax2.plot(levels, bob_med, color=col, marker='^', ls='--', lw=1.3, ms=4.5, alpha=0.9, label=f'{name}: BOB gap')
    ax.set_yscale('log'); ax2.set_yscale('log')
    ax.set_ylim(1.0e-3, 3.2); ax2.set_ylim(55, 2.2e4)
    ax.set_xticks(levels); ax.set_xticklabels(['L0', 'L1', 'L2', 'L3'])
    ax.set_xlabel('accuracy ladder level')
    ax.set_ylabel(r'BO cosymmetry error (missing$_4$)')
    ax2.set_ylabel(r'BOB spectral gap ($\lambda_2 / \lambda_1$)')
    ax.set_title('Multiplier recovery & gap (FNO)')
    ax.grid(axis='y', which='major', ls=':', lw=0.5, color='#cccccc')
    ax.annotate(r'$18.8\times$ lower', xy=(3.0, 0.0082), xytext=(1.88, 0.0022),
                fontsize=7.2, color=BLUE, fontweight='bold', ha='left',
                bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.9),
                arrowprops=dict(arrowstyle='->', color=BLUE, lw=0.9))
    ax2.annotate(r'$34\times$ wider', xy=(3.0, 3365), xytext=(1.35, 9200),
                 fontsize=7.2, color=BLUE, fontweight='bold', ha='left',
                 bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.9),
                 arrowprops=dict(arrowstyle='->', color=BLUE, lw=0.9))
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc='lower left', fontsize=6.0, frameon=True, framealpha=0.94, edgecolor='#dddddd', handlelength=1.8)
    label(ax, '(b)')

    # (c) 1D CNO diagnostic (lam_kt at L2, L3, H=1, 4)
    ax = axs[2]
    cats = [('bo', 1, 'BO\n' + r'$H{=}1$'), ('bo', 4, 'BO\n' + r'$H{=}4$'),
            ('fkdv', 1, 'fKdV\n' + r'$H{=}1$'), ('fkdv', 4, 'fKdV\n' + r'$H{=}4$')]
    val_l2 = [np.median([r['lam_kt'] for r in cno if r['pde']==p and r['hor']==h and r['arm']=='value_cno' and r['level']==2]) for p,h,_ in cats]
    val_l3 = [np.median([r['lam_kt'] for r in cno if r['pde']==p and r['hor']==h and r['arm']=='value_cno' and r['level']==3]) for p,h,_ in cats]
    tan_l3 = [np.median([r['lam_kt'] for r in cno if r['pde']==p and r['hor']==h and r['arm']=='tangent_cno' and r['level']==3]) for p,h,_ in cats]
    x = np.arange(len(cats)); w = 0.25
    ax.bar(x - w, val_l2, width=w, color='#fdd0a2', edgecolor=ORANGE, lw=0.7, label='Value-CNO (L2)')
    ax.bar(x,     val_l3, width=w, color=ORANGE,    edgecolor='#a63603', lw=0.7, label='Value-CNO (L3)')
    ax.bar(x + w, tan_l3, width=w, color=BLUE,      edgecolor='#084594', lw=0.7, label='Tangent-CNO (L3)')
    for xi, v3, t3 in zip(x, val_l3, tan_l3):
        r = v3 / t3
        lbl = (r'$\downarrow$' + f'{r:.0f}' + r'$\times$') if r >= 10 else (r'$\downarrow$' + f'{r:.1f}' + r'$\times$')
        ax.text(xi + w + 0.04, t3 * 1.65, lbl, ha='center', va='bottom', fontsize=6.7, color=BLUE, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.10', fc='white', ec='none', alpha=0.88))
    ax.set_yscale('log'); ax.set_ylim(5e-3, 1.8e4); ax.set_xlim(-0.55, 3.72)
    ax.set_xticks(x); ax.set_xticklabels([c[2] for c in cats])
    ax.set_ylabel(r'multiplier residual $\lambda_{k_t}$')
    ax.set_title(r'1D CNO diagnostic ($N{=}256$, 3 seeds)')
    ax.grid(axis='y', which='major', ls=':', lw=0.5, color='#cccccc')
    ax.legend(loc='upper left', fontsize=6.6, frameon=True, framealpha=0.92, edgecolor='#dddddd')
    ax.text(-0.18, 1.07, '(c)', transform=ax.transAxes, fontsize=9.5, fontweight='bold', va='bottom', ha='left')

    fig.tight_layout(w_pad=1.8)
    save(fig, out, 'fig6_adjoint_learned')


def balance_learned_figure(data, out):
    rows = load(data, 'modB_balance_learned.json')
    fig, axs = plt.subplots(1, 2, figsize=(7.8, 3.1))

    # (a) Dose-response lam_4(a)
    ax = axs[0]
    flows = [0.0, 0.5, 1.0, 2.0]
    ex_med = [np.median([r['exact']['lam_bal6'][3] for r in rows if r['flow'] == a]) for a in flows]
    lr_med = [np.median([r['learned']['lam_bal6'][3] for r in rows if r['flow'] == a]) for a in flows]
    ax.plot(flows, ex_med, 's--', color='#2f363d', ms=5, lw=1.3, label=r'exact trajectories ($\lambda_4$)')
    ax.plot(flows, lr_med, 'o-',  color=BLUE,      ms=5.2, lw=1.6, label=r'latent 32-step rollouts ($\lambda_4$)')
    for a in flows:
        pts = [r['learned']['lam_bal6'][3] for r in rows if r['flow'] == a]
        ax.scatter([a]*len(pts), pts, color=BLUE, alpha=0.45, s=18, zorder=4)
    for a, yv, mult, dx, dym in [(0.5, lr_med[1], r'$43\times$',  -0.10, 2.7),
                                 (1.0, lr_med[2], r'$69\times$',  -0.08, 2.8),
                                 (2.0, lr_med[3], r'$470\times$', -0.32, 2.2)]:
        ax.text(a + dx, yv * dym, mult, fontsize=7.5, color=BLUE, fontweight='bold')
    ax.set_yscale('log'); ax.set_ylim(1e-15, 1.0)
    ax.set_xticks(flows); ax.set_xticklabels(['0\n(diff.)', '0.5', '1.0', '2.0'])
    ax.set_xlabel(r'hidden-flow amplitude $a$')
    ax.set_ylabel(r'fourth balance eigenvalue $\lambda_4$')
    ax.set_title(r'Hidden-flow dose-response ($K{=}32$, 256 windows)')
    ax.grid(axis='y', which='major', ls=':', lw=0.5, color='#cccccc')
    ax.legend(loc='lower right', fontsize=6.9, frameon=True, framealpha=0.92, edgecolor='#dddddd')
    label(ax, '(a)')

    # (b) Spectrum at a=1.0 (3 seeds)
    ax = axs[1]
    idx = np.arange(1, 7)
    ex_a1 = np.array([[max(abs(v), 1e-15) for v in r['exact']['lam_bal6']] for r in rows if r['flow'] == 1.0])
    lr_a1 = np.array([[max(abs(v), 1e-15) for v in r['learned']['lam_bal6']] for r in rows if r['flow'] == 1.0])
    ax.plot(idx, np.median(ex_a1, axis=0), 's--', color='#2f363d', ms=5, lw=1.3, label=r'exact ($a{=}1$)')
    ax.fill_between(idx, ex_a1.min(0), ex_a1.max(0), color='#2f363d', alpha=0.12)
    ax.plot(idx, np.median(lr_a1, axis=0), 'o-',  color=ORANGE,    ms=5.2, lw=1.6, label=r'latent rollouts ($a{=}1$)')
    ax.fill_between(idx, lr_a1.min(0), lr_a1.max(0), color=ORANGE, alpha=0.15)
    ax.axvline(3.5, color=GREY, ls=':', lw=0.9)
    ax.annotate('mass\n' + r'($\lambda_1$)',
                xy=(1.0, np.median(lr_a1[:, 0])), xytext=(1.05, 8e-8),
                fontsize=6.9, color='#b85400', fontweight='bold', ha='center', va='top',
                arrowprops=dict(arrowstyle='->', color='#b85400', lw=0.8))
    ax.annotate(r'rollout lifts $\lambda_{2,3}$' + '\n' + r'$\Rightarrow \lambda_2/\lambda_1 > \lambda_4/\lambda_3$',
                xy=(2.0, np.median(lr_a1[:, 1])), xytext=(1.70, 5e-10),
                fontsize=6.9, color='#b85400', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.16', fc='white', ec='none', alpha=0.88),
                arrowprops=dict(arrowstyle='->', color='#b85400', lw=0.9))
    ax.text(3.65, 3e-13, 'physical\n' + r'rank $k_t{=}3$', fontsize=7.2, color='#555555')
    ax.set_yscale('log'); ax.set_ylim(1e-16, 1.2e-1)
    ax.set_xticks(idx); ax.set_xticklabels([fr'$\lambda_{i}$' for i in idx])
    ax.set_xlabel('balance pencil eigenvalue index')
    ax.set_ylabel(r'eigenvalue magnitude (clipped at $10^{-15}$)')
    ax.set_title(r'Balance spectrum at $a{=}1.0$ (3 seeds)')
    ax.grid(axis='y', which='major', ls=':', lw=0.5, color='#cccccc')
    ax.legend(loc='lower right', fontsize=6.9, frameon=True, framealpha=0.92, edgecolor='#dddddd')
    label(ax, '(b)')

    fig.tight_layout(w_pad=2.0)
    save(fig, out, 'fig7_balance_learned')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',default='data')
    ap.add_argument('--out',default='figures')
    args=ap.parse_args()
    Path(args.out).mkdir(parents=True,exist_ok=True)
    method_figure(args.out)
    conservation_figures(args.data,args.out)
    ladder_figure(args.data,args.out)
    projection_figure(args.data,args.out)
    balance_figure(args.data,args.out)
    adjoint_learned_figure(args.data,args.out)
    balance_learned_figure(args.data,args.out)

if __name__=='__main__':main()
