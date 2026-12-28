"""Figures of the trained black-box check, drawn from trained_fusion_runs.csv (rows with mode 'attention'); no
network is trained here. Two cohorts are simulated at the size and mortality of the two modality sets, ECG + note
(11,545 stays) and CXR + note (2,438 stays), with true AUROCs set a little above the study's so the probe AUROCs land
near it, and with modality a the note and modality b the signal.
fig_synthetic_blackbox shows (a) how each modality is generated, x ~ N(mu y, 1), and (b) the recovered weight w-hat
against the hidden weight w set in the fusion layer (mean +- SD over networks).
fig_synthetic_curves shows, per cohort and hidden weight w, each network's late-fusion equivalence curve c(w), their
mean, the black box's own DS and the recovered w-hat. Usage: python modality_eda/recovery/figures.py [--out DIR],
which reads DIR/trained_fusion_runs.csv and writes both figures as .pdf and .png to DIR (default data/synthetic).
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import recovery as R  # noqa: E402

SET = {'ECG-like': 'ECG + note', 'CXR-like': 'CXR + note'}    # display names of the two cohorts
COL = {'ECG-like': '#2E6FBA', 'CXR-like': '#D9822B'}           # one colour per set (CVD-checked pair)
SURV, DIED, MUTED = '#9A9A9A', '#C0392B', '#7A7A7A'

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
    'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.edgecolor': '#555555', 'axes.linewidth': .6, 'xtick.color': '#555555', 'ytick.color': '#555555',
    'xtick.major.width': .6, 'ytick.major.width': .6, 'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False, 'legend.fontsize': 6.8, 'savefig.dpi': 300,
})


def inputs(fig, cell):
    """Panel (a): the exact normal densities of x ~ N(mu y, 1) for survivors (y = 0) and deaths (y = 1), one small
    panel per modality, ECG + note cohort."""
    s = R.SETTINGS['ECG-like']
    sub = cell.subgridspec(2, 1, hspace=.35)
    x = np.linspace(-3.5, 4.5, 400)
    axs = [fig.add_subplot(sub[i]) for i in range(2)]
    for ax, auc, name, sym in ((axs[0], s['auc_a'], 'note', 'a'), (axs[1], s['auc_b'], 'ECG', 'b')):
        mu = R.mu_for(auc)
        for m, colour, lab in ((0., SURV, 'survived, $y = 0$'), (mu, DIED, 'died, $y = 1$')):
            d = norm.pdf(x, m, 1)
            ax.fill_between(x, d, color=colour, alpha=.18, lw=0)
            ax.plot(x, d, color=colour, lw=1.1, label=lab)
        ax.annotate('', xy=(mu, .44), xytext=(0, .44), arrowprops=dict(arrowstyle='<->', color='#333333', lw=.7,
                                                                        shrinkA=0, shrinkB=0))
        ax.text(mu / 2, .455, rf'$\mu_{sym} = {mu:.2f}$', ha='center', va='bottom', fontsize=7)
        ax.text(.02, .97, rf'{name}: $x^{sym} \sim \mathcal{{N}}(\mu_{sym}\, y,\ 1)$', transform=ax.transAxes,
                ha='left', va='top', fontsize=7.5)
        ax.set_yticks([]); ax.spines['left'].set_visible(False)
        ax.set_ylim(0, .62); ax.set_xlim(x[0], x[-1])
    axs[0].set_xticklabels([])
    axs[0].set_title('(a) Synthetic inputs (ECG + note)', loc='left')
    axs[0].legend(loc='upper right', handlelength=1, borderaxespad=0, fontsize=6.3)
    axs[1].set_xlabel('modality signal $x$')


def recovered(ax, df):
    """Panel (b): the recovered weight w-hat against the hidden weight w set in the fusion layer, mean +- SD over
    networks per weight."""
    ok = df[df.identifiable.astype(bool) & (df['mode'] == 'attention')]
    ax.plot([0, 1], [0, 1], ':', color=MUTED, lw=.8, label=r'$\hat w = w$', zorder=0)
    for st, j in (('ECG-like', -.008), ('CXR-like', .008)):
        m = ok[ok.setting == st].groupby('dose').w_hat.agg(['mean', 'std'])
        ax.errorbar(m.index + j, m['mean'], yerr=m['std'], fmt='o', color=COL[st], ms=3.4, capsize=1.8,
                    elinewidth=.8, label=SET[st])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect('equal')
    ax.set_xticks([0, .1, .3, .5, .7, .9, 1]); ax.set_xticklabels(['0', '.1', '.3', '.5', '.7', '.9', '1'])
    ax.set_yticks([0, .25, .5, .75, 1]); ax.set_yticklabels(['0', '.25', '.5', '.75', '1'])
    ax.set_xlabel(r'hidden weight set in the fusion, $w$')
    ax.set_ylabel(r'recovered weight, $\hat w$')
    ax.set_title(r'(b) Recovered $\hat w$ against hidden $w$', loc='left')
    ax.legend(loc='upper left', handlelength=1.2, borderaxespad=.1)


def curves(df, out=None):
    """fig_synthetic_curves: one panel per cohort and hidden weight w, with each network's curve c(w) (thin), their
    mean (bold), the black box's mean DS (dashed), the mean recovered w-hat placed on the mean curve (point) and the
    hidden w (dotted)."""
    ok = df[df.identifiable.astype(bool) & (df['mode'] == 'attention')]
    cc = [c for c in df.columns if c.startswith('c_')]
    ws = np.array([float(c[2:]) for c in cc])
    doses = sorted(ok.dose.unique())
    fig, axes = plt.subplots(2, len(doses), figsize=(7.0, 3.3), sharex=True, sharey=True)
    for r, st in enumerate(('ECG-like', 'CXR-like')):
        for k, w in enumerate(doses):
            ax = axes[r, k]
            g = ok[(ok.setting == st) & (ok.dose == w)]
            C = g[cc].to_numpy()
            for row in C:
                ax.plot(ws, row, color=COL[st], lw=.4, alpha=.25)
            m = C.mean(0)
            ax.plot(ws, m, color=COL[st], lw=1.4)
            d = g.ds_model.mean()
            wh = g.w_hat.mean()
            ax.axhline(d, color='#333333', lw=.8, ls='--')
            ax.axvline(w, color=MUTED, lw=.8, ls=':')
            ax.plot([wh], [np.interp(wh, ws, np.maximum.accumulate(m))], 'o', color='#333333', ms=3.5, zorder=4)
            ax.set_title(rf'$w = {w:g}$,  $\hat w = {wh:.2f}$', fontsize=7.5)
            if k == 0:
                ax.set_ylabel(f'{SET[st]}\n$c(w) = \\mathrm{{DS}}(L_w)$')
            if r == 1:
                ax.set_xlabel('late-fusion weight $w$')
            ax.set_xticks([0, .5, 1]); ax.set_xticklabels(['0', '.5', '1'])
    h = [plt.Line2D([], [], color='#777777', lw=.5, alpha=.6, label='$c(w)$, each network'),
         plt.Line2D([], [], color='#777777', lw=1.4, label='$c(w)$, mean'),
         plt.Line2D([], [], color='#333333', lw=.8, ls='--', label='black box $\\mathrm{DS}$, mean'),
         plt.Line2D([], [], color='#333333', marker='o', ls='', ms=3.5, label=r'recovered $\hat w$'),
         plt.Line2D([], [], color=MUTED, lw=.8, ls=':', label='hidden $w$ (set in the fusion)')]
    fig.legend(handles=h, loc='upper center', ncol=5, fontsize=6.8, bbox_to_anchor=(.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, .93), h_pad=.6, w_pad=.4)
    if out:
        for ext in ('pdf', 'png'):
            fig.savefig(f'{out}/fig_synthetic_curves.{ext}')
        print(f'-> {out}/fig_synthetic_curves.pdf')
    return fig


def blackbox(df):
    """fig_synthetic_blackbox: (a) how each modality is generated, (b) recovered w-hat against the hidden w."""
    fig = plt.figure(figsize=(5.6, 2.55))
    gs = fig.add_gridspec(1, 2, left=.03, right=.985, top=.89, bottom=.17, wspace=.3, width_ratios=(1.25, 1))
    inputs(fig, gs[0])
    recovered(fig.add_subplot(gs[1]), df)
    return fig


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default=R.RESULTS)
    a = p.parse_args()
    df = pd.read_csv(f'{a.out}/trained_fusion_runs.csv')
    fig = blackbox(df)
    for ext in ('pdf', 'png'):
        fig.savefig(f'{a.out}/fig_synthetic_blackbox.{ext}')
    ok = df[df.identifiable.astype(bool) & (df['mode'] == 'attention')]
    for st, g in ok.groupby('setting'):
        print(f'{SET[st]}: {len(g)} networks, mean |w_hat - w| {np.mean(np.abs(g.w_hat - g.dose)):.3f}, '
              f'SD per weight {g.groupby("dose").w_hat.std().min():.2f}-{g.groupby("dose").w_hat.std().max():.2f}')
    print(f'-> {a.out}/fig_synthetic_blackbox.pdf')
    curves(df, a.out)


if __name__ == '__main__':
    main()
