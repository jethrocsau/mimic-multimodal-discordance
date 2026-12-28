"""The two recovery tests of the paper in one figure: a weight w set in the fusion of a black box, and the weight
w-hat that M-BLEND reads back from the swaps alone. No network is trained here; the script reads stored runs.

    (a) real representations: each modality's state is a different model's own single-modality readout, so the two
        encoders never met (mixed_models.py, rows with mode 'attention', four pairs);
    (b) simulated representations: each modality lies on one direction of a Gaussian state (trained_fusion.py, rows
        with mode 'attention', two cohorts sized as the two modality sets).

Both panels: mean +- SD of w-hat over the identifiable networks per set weight; dotted, w-hat = w; thin dashed, the
least-squares line of w-hat on w over those networks, with the Spearman rho and Pearson r in the legend. The script also
prints, per pair or cohort, the Spearman rho and Pearson r of w-hat with w, the mean absolute gap and the share of
identifiable networks. Writes fig_recovery_real_simulated.pdf and .png to --out.

    python modality_eda/recovery/real_and_simulated.py --mixed PATH/mixed_models_runs.csv \
        [--simulated data/synthetic/trained_fusion_runs.csv] [--out DIR]
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # the repository root
from mmd.analysis.common import label  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import figures as F  # noqa: E402  (shared style: rcParams, set colours and names)

PAIR_STYLE = {'ecg_notes': ('#2E6FBA', '#7FA8DA'), 'cxr_notes': ('#D9822B', '#EDB57E')}
MARKERS = ('o', 's')
WEIGHTS = (.1, .3, .5, .7, .9)


def stats(g: pd.DataFrame) -> dict:
    ok = g[g.identifiable.astype(bool)]
    return dict(networks=len(g), identifiable=float(g.identifiable.mean()),
                rho=spearmanr(ok.dose, ok.w_hat).statistic, r=pearsonr(ok.dose, ok.w_hat).statistic,
                mae=float(np.mean(np.abs(ok.w_hat - ok.dose))))


def fit_line(ax, g: pd.DataFrame, colour: str):
    """Least-squares line of w-hat on the set weight over the identifiable networks, drawn over the set weights."""
    ok = g[g.identifiable.astype(bool)]
    slope, icept = np.polyfit(ok.dose, ok.w_hat, 1)
    x = np.array([min(WEIGHTS), max(WEIGHTS)])
    ax.plot(x, icept + slope * x, '--', color=colour, lw=.6, alpha=.8, zorder=1)


def tag(s: dict) -> str:
    fmt = lambda v: f'{v:.3f}' if v >= .995 else f'{v:.2f}'  # noqa: E731  (0.997 must not read as 1.00)
    return f'$\\rho$ = {fmt(s["rho"])}, $r$ = {fmt(s["r"])}'


def axes_frame(ax, title: str):
    ax.plot([0, 1], [0, 1], ':', color=F.MUTED, lw=.8, zorder=0)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect('equal')
    ax.set_xticks([0, .1, .3, .5, .7, .9, 1]); ax.set_xticklabels(['0', '.1', '.3', '.5', '.7', '.9', '1'])
    ax.set_yticks([0, .25, .5, .75, 1]); ax.set_yticklabels(['0', '.25', '.5', '.75', '1'])
    ax.set_xlabel(r'weight set in the fusion, $w$')
    ax.set_title(title, loc='left')


def draw(mixed: pd.DataFrame, sim: pd.DataFrame):
    fig, (ax_r, ax_s) = plt.subplots(1, 2, figsize=(5.6, 3.05), gridspec_kw=dict(wspace=.28))
    fig.subplots_adjust(left=.09, right=.99, top=.91, bottom=.34)
    rows = []

    axes_frame(ax_r, '(a) Real representations, two unpaired models')
    pairs = list(dict.fromkeys(mixed.pair))
    seen = {}
    for p in pairs:
        modset, models = p.split(':')
        note, signal = models.split('+')
        k = seen.get(modset, 0); seen[modset] = k + 1
        g = mixed[mixed.pair == p]
        ok = g[g.identifiable.astype(bool)].groupby('dose').w_hat.agg(['mean', 'std'])
        j = (-.018, -.006, .006, .018)[len(rows)]
        sig = 'ECG' if modset == 'ecg_notes' else 'X-ray'
        s = stats(g)
        ax_r.errorbar(ok.index + j, ok['mean'], yerr=ok['std'], fmt=MARKERS[k], color=PAIR_STYLE[modset][k],
                      ms=3, lw=.7, capsize=1.6, elinewidth=.7,
                      label=f'note {label(note)}, {sig} {label(signal)} ({tag(s)})')
        fit_line(ax_r, g, PAIR_STYLE[modset][k])
        rows.append(dict(test='real', unit=p, **s))
    ax_r.set_ylabel(r'recovered weight, $\hat w$')

    axes_frame(ax_s, '(b) Simulated representations')
    for st, j in (('ECG-like', -.008), ('CXR-like', .008)):
        g = sim[sim.setting == st]
        ok = g[g.identifiable.astype(bool)].groupby('dose').w_hat.agg(['mean', 'std'])
        s = stats(g)
        ax_s.errorbar(ok.index + j, ok['mean'], yerr=ok['std'], fmt='o', color=F.COL[st], ms=3, lw=.7,
                      capsize=1.6, elinewidth=.7, label=f'{F.SET[st]} cohort ({tag(s)})')
        fit_line(ax_s, g, F.COL[st])
        rows.append(dict(test='simulated', unit=st, **s))

    h, l = ax_r.get_legend_handles_labels()
    ax_r.legend(h, l, loc='upper left', bbox_to_anchor=(-.02, -.22), ncol=1, fontsize=6, handlelength=1.6)
    ax_s.legend(loc='upper left', bbox_to_anchor=(-.02, -.22), ncol=1, fontsize=6, handlelength=1.6)
    return fig, pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mixed', required=True, help='mixed_models_runs.csv (real representations)')
    p.add_argument('--simulated', default=os.path.join(F.R.RESULTS, 'trained_fusion_runs.csv'))
    p.add_argument('--out', default=F.R.RESULTS)
    a = p.parse_args()
    mixed = pd.read_csv(a.mixed)
    sim = pd.read_csv(a.simulated)
    fig, tab = draw(mixed[mixed['mode'] == 'attention'], sim[sim['mode'] == 'attention'])
    os.makedirs(a.out, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(f'{a.out}/fig_recovery_real_simulated.{ext}')
    with pd.option_context('display.width', 160, 'display.precision', 3):
        print(tab.to_string(index=False))
    print(f'-> {a.out}/fig_recovery_real_simulated.pdf')


if __name__ == '__main__':
    main()
