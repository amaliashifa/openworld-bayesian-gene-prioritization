"""Figures for the revised manuscript. Larger type and error bars throughout."""
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({'font.family': 'Liberation Serif', 'font.size': 11,
                     'axes.linewidth': 0.8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'xtick.labelsize': 10, 'ytick.labelsize': 10, 'axes.labelsize': 11})
R = json.load(open('results2.json'))
M = ['Genotype only', 'Resnik similarity only', 'Phenotype LR only',
     'Heuristic average', 'Bayesian closed-world', 'Bayesian open-world']
SHORT = {'Genotype only': 'Genotype only', 'Resnik similarity only': 'Resnik only',
         'Phenotype LR only': 'Phenotype LR', 'Heuristic average': 'Heuristic average',
         'Bayesian closed-world': 'Bayes closed-world', 'Bayesian open-world': 'Bayes open-world'}
COL = {'Genotype only': '#8c8c8c', 'Resnik similarity only': '#6baed6', 'Phenotype LR only': '#08519c',
       'Heuristic average': '#e6550d', 'Bayesian closed-world': '#74c476', 'Bayesian open-world': '#00602b'}
STY = {'Genotype only': ':', 'Resnik similarity only': '--', 'Phenotype LR only': '-.',
       'Heuristic average': (0, (4, 1, 1, 1)), 'Bayesian closed-world': '-', 'Bayesian open-world': '-'}
W = 6.1

# ---------------------------------------------------------------- Figure 1
fig, ax = plt.subplots(figsize=(W, 3.5)); ax.axis('off')
ax.set_xlim(0, 10); ax.set_ylim(0, 7.6)


def box(x, y, w, h, t, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.08', fc=fc, ec='#333333', lw=0.8))
    ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=10)


def arr(x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='->', lw=1.0, color='#333333'))


box(0.1, 5.8, 4.6, 1.6, 'Patient phenotype\n(ontology terms $Q$)', '#deebf7')
box(5.3, 5.8, 4.6, 1.6, 'Patient genotype\n(rare variants per gene)', '#fee6ce')
box(0.1, 3.2, 4.6, 1.8, 'Information content (Eq. 1–3)\nPhenotype LR (Eq. 4–6)', '#c6dbef')
box(5.3, 3.2, 4.6, 1.8, 'Logistic calibration (Eq. 7)\nVariant LR (Eq. 8)', '#fdd0a2')
box(1.1, 0.4, 7.8, 2.0, 'Bayes rule: posterior over candidate genes\n'
                        'closed world vs open world (Eq. 9–11)\n'
                        'ranked list + post-test probability', '#c7e9c0')
arr(2.4, 5.8, 2.4, 5.05); arr(7.6, 5.8, 7.6, 5.05)
arr(2.4, 3.2, 3.8, 2.45); arr(7.6, 3.2, 6.2, 2.45)
fig.savefig('rfig1.png', dpi=400, bbox_inches='tight'); plt.close(fig)

# ---------------------------------------------------------------- Figure 2
fig, ax = plt.subplots(figsize=(W, 3.6))
ks = np.arange(1, 21)
for m in M:
    cur = [R['cum'][m][str(k)] * 100 for k in ks]
    ax.plot(ks, cur, ls=STY[m], color=COL[m], lw=1.6, label=SHORT[m])
ax.set_xlabel('Rank threshold $k$'); ax.set_ylabel('Causal gene within top $k$ (%)')
ax.set_xticks([1, 5, 10, 15, 20]); ax.set_ylim(0, 100); ax.grid(alpha=0.25, lw=0.5)
ax.legend(fontsize=9.5, frameon=False, loc='lower right', ncol=2)
fig.savefig('rfig2.png', dpi=400, bbox_inches='tight'); plt.close(fig)

# ---------------------------------------------------------------- Figure 3
fig, ax = plt.subplots(figsize=(W, 3.4))
lams = sorted(R['noise'].keys(), key=float)
x = [float(l) for l in lams]
for m in M:
    y = np.array([R['noise'][l][m]['mean'] for l in lams]) * 100
    e = np.array([R['noise'][l][m]['sd'] for l in lams]) * 100
    ax.errorbar(x, y, yerr=e, fmt='o', ls=STY[m], color=COL[m], lw=1.5, ms=4,
                capsize=2.5, elinewidth=0.9, label=SHORT[m])
ax.set_xlabel('Mean number of unrelated terms per patient ($\\lambda$)')
ax.set_ylabel('Top-1 accuracy (%)')
ax.set_ylim(0, 100); ax.grid(alpha=0.25, lw=0.5)
ax.legend(fontsize=9.5, frameon=False, loc='center', ncol=2, bbox_to_anchor=(0.5, 0.40))
fig.savefig('rfig3.png', dpi=400, bbox_inches='tight'); plt.close(fig)

# ---------------------------------------------------------------- Figure 4
fig, axes = plt.subplots(1, 2, figsize=(W, 3.2), sharey=True)
for ax, key, ttl in [(axes[0], 'pooled_calib', '(a) Matched generator'),
                     (axes[1], 'mis_calib_bins', '(b) Misspecified generator')]:
    ax.plot([0, 1], [0, 1], color='#999999', lw=0.9, ls='--')
    for m, mk in [('Bayesian closed-world', 's'), ('Bayesian open-world', 'o')]:
        bins = R[key][m]['bins'] if key == 'pooled_calib' else R[key][m]
        ece = (R['pooled_calib'][m]['ece'] if key == 'pooled_calib'
               else R['mis_calib'][m]['ece']['mean'])
        ax.plot([b['conf'] for b in bins], [b['acc'] for b in bins], marker=mk, ms=5,
                color=COL[m], lw=1.5, label=f"{SHORT[m]} (ECE {ece:.3f})")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(alpha=0.25, lw=0.5)
    ax.set_xlabel('Mean posterior probability'); ax.set_title(ttl, fontsize=10.5)
    ax.legend(fontsize=8.8, frameon=False, loc='upper left')
axes[0].set_ylabel('Observed accuracy')
axes[0].plot([], []); fig.tight_layout()
fig.savefig('rfig4.png', dpi=400, bbox_inches='tight'); plt.close(fig)

# ---------------------------------------------------------------- Figure 5
fig, axes = plt.subplots(1, 2, figsize=(W, 3.2))
pis = sorted(R['prior_grid'].keys(), key=float)
x = [float(p) for p in pis]
spec = [('top1', 'Top-1 accuracy', '#08519c', 'o', '-'),
        ('top10', 'Top-10 recall', '#00602b', 's', '-'),
        ('novel_top10', 'Top-10 recall, novel genes', '#e6550d', '^', '--')]
for k, lab, c, mk, ls in spec:
    y = np.array([R['prior_grid'][p][k]['mean'] for p in pis]) * 100
    e = np.array([R['prior_grid'][p][k]['sd'] for p in pis]) * 100
    axes[0].errorbar(x, y, yerr=e, fmt=mk, ls=ls, color=c, lw=1.5, ms=4.5, capsize=2.5,
                     elinewidth=0.9, label=lab)
axes[0].axvline(0.15, color='#999999', lw=0.9, ls=':')
axes[0].set_xlabel('Open-world prior $\\pi_n$'); axes[0].set_ylabel('Percent')
axes[0].set_ylim(0, 100); axes[0].grid(alpha=0.25, lw=0.5)
axes[0].legend(fontsize=8.8, frameon=False, loc='lower right')
axes[0].set_title('(a) Ranking', fontsize=10.5)
for k, lab, c, mk in [('ece', 'ECE', '#08519c', 'o'), ('brier', 'Brier score', '#e6550d', 's')]:
    y = np.array([R['prior_grid'][p][k]['mean'] for p in pis])
    e = np.array([R['prior_grid'][p][k]['sd'] for p in pis])
    axes[1].errorbar(x, y, yerr=e, fmt=mk, ls='-', color=c, lw=1.5, ms=4.5, capsize=2.5,
                     elinewidth=0.9, label=lab)
axes[1].axvline(0.15, color='#999999', lw=0.9, ls=':')
axes[1].set_xlabel('Open-world prior $\\pi_n$'); axes[1].set_ylabel('Calibration error')
axes[1].grid(alpha=0.25, lw=0.5); axes[1].legend(fontsize=8.8, frameon=False)
axes[1].set_title('(b) Calibration', fontsize=10.5)
fig.tight_layout(); fig.savefig('rfig5.png', dpi=400, bbox_inches='tight'); plt.close(fig)
print('figures written')
