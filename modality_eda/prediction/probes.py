"""Figure 3 and its held-out tests with the two probes side by side (logistic regression and XGBoost).

Reads audit.csv of two `mmd analyze` runs that differ only in the probe. Each figure is one PNG:

    fig3a_note_misleads.png     key result: model AUROC where the note misleads, against the note bias Δw_1/2
    fig3b_calls_agree.png       control: the same where the note-only and signal-only calls agree
    fig3c_summary.png           every held-out test as Spearman rho, both probes
    fig3d_all_patients.png      model AUROC of every held-out patient (no vote): the effect is diluted
    figS_signal_misleads.png    supplement: the same where the signal misleads

    python modality_eda/prediction/probes.py --lr DIR --xgb DIR --out DIR   (DIR: the folder that holds audit.csv)
"""
import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # the repository root
from modality_eda.common import rho_stats, scatter  # noqa: E402
from modality_eda.prediction.heldout import tests  # noqa: E402
from mmd import fsio  # noqa: E402

PROBES = (('lr', 'Logistic-regression probe'), ('xgb', 'XGBoost probe'))
XLABEL = 'note bias $\\Delta w_{1/2} = \\hat w - 1/2$ (training folds)'
SUMMARY = [  # (row label, test name in heldout.TESTS), in the order of the paper's tests
    ('Test 1: weight without swaps\n(all held-out patients)', 'note weight without swaps'),
    ('Test 2: early − late gap\n(note misleads)', 'early - late fusion gap, note misleads'),
    ('Test 3: held-out AUROC\n(note misleads; primary)', 'model AUROC, note misleads'),
    ('Control: held-out AUROC\n(concordant; expected 0)', 'model AUROC, calls agree'),
    ('All patients, no vote:\nheld-out AUROC (diluted)', 'model AUROC, all patients'),
]


def _share(runs: dict, col: str) -> str:
    s = pd.concat([a[col] / a.n_all for a in runs.values()])
    return f'{100 * s.min():.0f}–{100 * s.max():.0f}%'


def _p(p: float) -> str:
    return 'p < 0.001' if p < .001 else f'p = {p:.3f}'


def pair(runs: dict, y: str, title: str, note: str, ylabel: str = 'held-out model AUROC', ref: float = .5):
    """One panel per probe, same y axis: x = note bias, y = a held-out score."""
    fig, ax = plt.subplots(1, 2, figsize=(10, 5.4), sharey=True)
    fig.subplots_adjust(left=.07, right=.98, top=.85, bottom=.15, wspace=.08)  # before scatter() places the labels
    for i, (k, name) in enumerate(PROBES):
        scatter(ax[i], runs[k], 'excess_balanced', y, f'{"ab"[i]}  {name}', XLABEL, ylabel if i == 0 else '',
                ref=ref)
    ax[0].legend(fontsize=6.5, loc='lower left')
    fig.suptitle(title, fontsize=10, fontweight='bold', x=.01, ha='left')
    fig.text(.01, .01, note, fontsize=6.5, color='grey')
    return fig


def summary(runs: dict):
    """Every held-out test as rho over the 14 models: filled = p < 0.05, open = not; bar = leave-one-out range."""
    t = {k: tests(a).set_index('test') for k, a in runs.items()}
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ys = np.arange(len(SUMMARY))[::-1]
    for (k, name), dy, mk, c in zip(PROBES, (.13, -.13), ('o', 's'), ('#1f4e79', '#c55a11')):
        for yv, (_, test) in zip(ys, SUMMARY):
            r = t[k].loc[test]
            ax.plot([r.loo_min, r.loo_max], [yv + dy] * 2, color=c, lw=1.2, alpha=.6)
            ax.scatter(r.rho, yv + dy, marker=mk, s=55, color=c if r.p < .05 else 'white', edgecolor=c, lw=1.4,
                       zorder=3, label=name if yv == ys[0] else None)
            ax.text(1.04, yv + dy, f'{r.rho:+.2f}  ({_p(r.p)})', va='center', fontsize=7, color=c,
                    transform=ax.get_yaxis_transform())
    ax.axvline(0, color='#999999', lw=.8)
    ax.set_yticks(ys, [s for s, _ in SUMMARY], fontsize=7.5)
    ax.set_xlim(-1.05, 1.05)
    ax.set_xlabel('Spearman ρ over the 14 models (x: $\\hat w$ for the first row, note bias $\\Delta w_{1/2}$ '
                  'for the others)')
    ax.legend(fontsize=7, loc='lower left', bbox_to_anchor=(0, 1), ncol=2)
    ax.set_title('Held-out tests in one view', fontsize=10, fontweight='bold', loc='left', pad=22)
    fig.text(.01, .01, 'Filled = p < 0.05; open = not significant. Bar = rho with one model left out. Rows 2–4 use '
             'only the held-out patients of one vote group (the other models\' consensus call);\nrows 1 and 5 use '
             'every held-out patient.', fontsize=6.5, color='grey')
    fig.tight_layout(rect=(0, .05, .84, 1))
    return fig


def figures(runs: dict) -> dict:
    vote = ('Vote groups: the consensus note-only and signal-only calls of the other models in the set. ')
    return {
        'fig3a_note_misleads': pair(
            runs, 'auroc_misleading', 'Where the note misleads, models with more note bias have a lower AUROC',
            vote + 'Note misleads = the note call is wrong and the signal call is right '
            f'({_share(runs, "n_misleading")} of the held-out patients, by model). x from the training folds only.'),
        'fig3b_calls_agree': pair(
            runs, 'auroc_agree', 'Control: where the calls agree, the note bias does not predict the AUROC',
            vote + f'Calls agree = both calls the same ({_share(runs, "n_agree")} of the held-out patients). '
            'Here the note cannot mislead, so no trend is expected.'),
        'fig3c_summary': summary(runs),
        'fig3d_all_patients': pair(
            runs, 'auroc_all', 'All held-out patients, no vote: the trend is weak and not significant',
            'Every held-out patient. About two thirds have note and signal calls that agree, where the note bias does '
            'not matter, so the effect is diluted; the vote groups are needed to see it.'),
        'figS_signal_misleads': pair(
            runs, 'auroc_sig_misleading', 'Where the signal misleads: models with more note bias tend to do better',
            vote + f'Signal misleads = the signal call is wrong and the note call is right '
            f'({_share(runs, "n_sig_misleading")} of the held-out patients). Expected +.'),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--lr', required=True, help='analysis folder (with audit.csv) of the logistic-regression run')
    p.add_argument('--xgb', required=True, help='analysis folder (with audit.csv) of the XGBoost run')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    runs = {}
    for k in ('lr', 'xgb'):
        t = fsio.read_csv(f'{getattr(a, k)}/audit.csv')
        runs[k] = t[t.identifiable.astype(bool)].reset_index(drop=True)
    for name, fig in figures(runs).items():
        print('saved', fsio.savefig(fig, f'{a.out}/{name}.png', dpi=200))
    for k, r in runs.items():
        print(k, {c: round(rho_stats(r.excess_balanced, r[c], r.modset)['rho'], 3)
                  for c in ('auroc_misleading', 'auroc_agree', 'auroc_all', 'auroc_sig_misleading')})


if __name__ == '__main__':
    main()
