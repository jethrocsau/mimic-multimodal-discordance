"""Illustrate one simulated cohort of the synthetic recovery test (ECG-like setting, true w = 0.7), built with the same
functions as recovery.py: the two modalities' evidence by outcome, what the weight means in the evidence plane, the
note swap, what the probes recover from the hidden states, and the curve that reads the weight back.

    python modality_eda/synthetic/illustrate.py [--out DIR]
    -> figS_synthetic_data.pdf / .png
"""
import argparse
import os
import sys
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import recovery as R  # noqa: E402

W_TRUE, SETTING, SEED = 0.7, 'ECG-like', 7
SURV, DIED = '#2E6FBA', '#C0392B'                  # outcome colours (validated: CVD ΔE 21.7)
NOTE, LATE, MODEL, INK, MUTED = '#D9822B', '#3A9A5B', '#333333', '#333333', '#7A7A7A'

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
    'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.edgecolor': '#555555', 'axes.linewidth': 0.6, 'xtick.color': '#555555', 'ytick.color': '#555555',
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False, 'legend.fontsize': 7, 'savefig.dpi': 300,
})


def cohort():
    """One probe-level cohort, built as recovery.one() builds one (a late fusion, with a fixed seed), keeping the
    intermediates."""
    s = R.SETTINGS[SETTING]
    rng = np.random.default_rng(SEED)
    y, folds, la, lb, donors, z = R.simulate(rng, **s)
    la_d = la[donors]
    ref = (float(np.std(W_TRUE * la + (1 - W_TRUE) * lb)), float(la.mean()), float(lb.mean()))
    le = R.combine('late', W_TRUE, la, lb, z, rng, 0., ref)
    le_cf = R.combine('late', W_TRUE, la_d, lb, z, rng, 0., ref)
    u = rng.normal(size=(3, R.D))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    sc = lambda v: (float(v.mean()), float(v.std()))
    ha, hb, he = R.state(la, u[0], rng, sc(la)), R.state(lb, u[1], rng, sc(lb)), R.state(le, u[2], rng, sc(le))
    he_cf = R.state(le_cf, u[2], rng, sc(le))
    pa, pa_d = R.probe_scores(y, folds, ha, ha[donors])
    pb, _ = R.probe_scores(y, folds, hb)
    pe, pe_cf = R.probe_scores(y, folds, he, he_cf)
    c = R.fusion_curve(y, pa, pb, R.WS, a_cf=pa_d)
    d = R.ds(y, pe, pe_cf)
    return dict(y=y, la=la, lb=lb, le=le, donors=donors, la_d=la_d, ha=ha, pa=pa, pb=pb, pe=pe, c=c, d=d,
                w_hat=R.read_w(R.WS, c, d))


def density(ax, v, y, label, auc):
    bins = np.linspace(np.percentile(v, .5), np.percentile(v, 99.5), 45)
    for cls, col, name in ((0, SURV, 'survived'), (1, DIED, 'died')):
        ax.hist(v[y == cls], bins=bins, density=True, color=col, alpha=.28, lw=0)
        ax.hist(v[y == cls], bins=bins, density=True, histtype='step', color=col, lw=1.1, label=name)
    ax.set_xlabel(label)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
    ax.text(.98, .97, f'AUROC {auc:.2f}', transform=ax.transAxes, ha='right', va='top', color=INK)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default=R.RESULTS)
    a = p.parse_args()
    warnings.filterwarnings('ignore')
    s = cohort()
    y, la, lb = s['y'], s['la'], s['lb']
    rng = np.random.default_rng(1)
    fig, axs = plt.subplots(2, 3, figsize=(6.75, 4.3))
    fig.subplots_adjust(left=.06, right=.985, top=.93, bottom=.1, wspace=.32, hspace=.62)

    # (a), (b) each modality's evidence by outcome
    density(axs[0, 0], la, y, r'note evidence $\ell^a$ (log-odds)', roc_auc_score(y, la))
    axs[0, 0].set_title(r'(a) Note $a$: $x \sim \mathcal{N}(\mu_a y,\,1)$', loc='left')
    axs[0, 0].legend(loc='upper left', handlelength=1.2, borderaxespad=.2)
    density(axs[0, 1], lb, y, r'ECG evidence $\ell^b$ (log-odds)', roc_auc_score(y, lb))
    axs[0, 1].set_title(r'(b) ECG $b$: $x \sim \mathcal{N}(\mu_b y,\,1)$', loc='left')

    # (c) the evidence plane: the model's score is constant along lines tilted by w
    ax = axs[0, 2]
    k = rng.choice(len(y), 1600, replace=False)
    ax.scatter(la[k], lb[k], s=2.5, c=np.where(y[k] == 1, DIED, SURV), alpha=.45, lw=0, rasterized=True)
    lo, hi = np.percentile(np.r_[la, lb], [1, 99.5])
    g = np.linspace(lo, hi, 2)
    for cst in np.percentile(s['le'], [10, 30, 50, 70, 90]):
        ax.plot(g, (cst - W_TRUE * g) / (1 - W_TRUE), color=MODEL, lw=.7, alpha=.8)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel(r'note evidence $\ell^a$'); ax.set_ylabel(r'ECG evidence $\ell^b$')
    ax.set_title(r'(c) Model: $\ell^E = 0.7\,\ell^a + 0.3\,\ell^b$', loc='left')
    ax.text(.97, .05, 'lines: equal\nmodel score', transform=ax.transAxes, ha='right', va='bottom',
            color=MODEL, fontsize=7, bbox=dict(fc='white', ec='none', alpha=.8, pad=1))

    # (d) the note swap: each stay keeps its ECG and takes a donor's note
    ax = axs[1, 0]
    ax.scatter(la[k], lb[k], s=2.5, c='#C9C9C9', lw=0, rasterized=True)
    mid = np.abs(la - np.median(la)) < .6                  # recipients near the middle, so arrows stay in view
    pick = []
    for q, cls in zip((.12, .27, .42, .58, .73, .88), (0, 1, 0, 1, 0, 1)):
        cand = np.flatnonzero((y == cls) & mid)
        pick.append(cand[np.argmin(np.abs(lb[cand] - np.quantile(lb, q)))])
    for i in pick:
        moves = la[s['donors'][i]] - la[i]                 # the donor with the median move of its J = 5
        j = s['donors'][i][np.argsort(np.abs(moves))[len(moves) // 2]]
        col = DIED if y[i] == 1 else SURV
        ax.annotate('', xy=(la[j], lb[i]), xytext=(la[i], lb[i]),
                    arrowprops=dict(arrowstyle='-|>', color=NOTE, lw=.9, mutation_scale=7, shrinkA=1.5, shrinkB=1.5))
        ax.plot(la[i], lb[i], 'o', ms=3.2, color=col, mec='white', mew=.4, zorder=3)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel(r'note evidence $\ell^a$'); ax.set_ylabel(r'ECG evidence $\ell^b$')
    ax.set_title(r'(d) Swap $a$: $\ell^a_i \to \ell^a_d$, $\ell^b_i$ kept', loc='left')
    ax.text(.03, .97, 'donor of the opposite outcome:\nonly the note coordinate moves', transform=ax.transAxes,
            ha='left', va='top', color=NOTE, fontsize=7, bbox=dict(fc='white', ec='none', alpha=.85, pad=1))

    # (e) what M-BLEND sees: probe estimates from 32-dim noisy hidden states
    ax = axs[1, 1]
    ax.scatter(s['le'][k], s['pe'][k], s=2.5, c=np.where(y[k] == 1, DIED, SURV), alpha=.45, lw=0, rasterized=True)
    r = np.corrcoef(s['le'], s['pe'])[0, 1]
    ax.set_xlabel(r'true model score $\ell^E$'); ax.set_ylabel(r'probe estimate $\hat\ell^E$')
    ax.set_title(r'(e) Probe on hidden state $h \in \mathbb{R}^{32}$', loc='left')
    ax.text(.97, .05, f'r = {r:.2f}\nAUROC {roc_auc_score(y, s["le"]):.2f} → {roc_auc_score(y, s["pe"]):.2f}',
            transform=ax.transAxes, ha='right', va='bottom', color=INK, fontsize=7)

    # (f) the curve from the probe scores reads the weight back
    ax = axs[1, 2]
    c, d, wh = s['c'], s['d'], s['w_hat']
    ax.plot(R.WS, c, '-o', color=LATE, lw=1.1, ms=2.3, label=r'$c(w)$')
    ax.plot([0, wh, wh], [d, d, 0], '--', color=MODEL, lw=.8)
    ax.plot([W_TRUE] * 2, [0, max(c) * 1.05], ':', color=MUTED, lw=.8)
    ax.text(W_TRUE, max(c) * 1.06, 'true $w$', ha='center', va='bottom', color=MUTED, fontsize=7)
    ax.text(.02, d, r'$\mathrm{DS}(\hat\ell^E)$', ha='left', va='bottom', color=MODEL, fontsize=7)
    ax.text(wh - .02, .06 * max(c), rf'$\hat w = {wh:.2f}$', ha='right', va='bottom', color=MODEL, fontsize=7.5)
    ax.set_xlim(0, 1); ax.set_ylim(0, max(c) * 1.18)
    ax.set_xlabel(r'late-fusion weight on $a$, $w$'); ax.set_ylabel('DS')
    ax.set_title(r'(f) Read the weight back', loc='left')
    ax.text(.03, .95, r'$c(w)$, late fusions', transform=ax.transAxes, ha='left', va='top', color=LATE, fontsize=7)

    os.makedirs(a.out, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(f'{a.out}/figS_synthetic_data.{ext}')
    print(f"w_true {W_TRUE}  w_hat {wh:.3f}  DS(model) {d:.3f}  AUROC a {roc_auc_score(y, la):.3f} "
          f"b {roc_auc_score(y, lb):.3f}  probe r {r:.3f}  -> {a.out}/figS_synthetic_data.pdf")


if __name__ == '__main__':
    main()
