"""Held-out tests of the note weight from the training folds, with rank statistics over models.

Reads audit.csv of `mmd analyze`. Each test is Spearman rho over models, with its leave-one-out range and rho within
each modality set:

    model AUROC, note misleads              x = Δw_1/2 = w-hat - 0.5   expected -
    early - late fusion gap, note misleads  x = Δw_1/2 = w-hat - 0.5   expected -   (also against Δw_MLE)
    model AUROC, calls agree                x = Δw_1/2 = w-hat - 0.5   expected 0   (control)
    early - late fusion gap, calls agree    x = Δw_1/2 = w-hat - 0.5   expected 0   (control)
    note weight without swaps               x = w-hat                 expected +   (all held-out patients, real inputs)
    model AUROC, all patients               x = Δw_1/2 = w-hat - 0.5   (no vote: the effect is diluted)
    early - late fusion gap, all patients   x = Δw_1/2 = w-hat - 0.5   (no vote)

The first four use only the held-out patients of one vote group (the other models' consensus note-only and
signal-only calls); the last three use every held-out patient.

    python modality_eda/validation/heldout.py --cohort v2 [--state answer|prompt|output] [--out DIR]
    -> heldout.csv, heldout_models.csv, heldout.png (summary), heldout_vote_vs_all.png (vote subset vs all patients)
"""
import argparse

import matplotlib.pyplot as plt
import pandas as pd

from _shared import folder, rho_stats, scatter
from mmd import fsio
from mmd.config import load

TESTS = [  # (name, x, y, expected sign)
    ('model AUROC, note misleads', 'excess_balanced', 'auroc_misleading', '-'),
    ('early - late fusion gap, note misleads', 'excess_balanced', 'gap_balanced_misleading', '-'),
    ('early - late fusion gap, note misleads (stacked)', 'excess_weighted', 'gap_weighted_misleading', '-'),
    ('model AUROC, calls agree', 'excess_balanced', 'auroc_agree', '0'),
    ('early - late fusion gap, calls agree', 'excess_balanced', 'gap_balanced_agree', '0'),
    ('note weight without swaps', 'w_hat', 'first_share_real', '+'),
    ('model AUROC, all patients', 'excess_balanced', 'auroc_all', '-'),
    ('early - late fusion gap, all patients', 'excess_balanced', 'gap_balanced_all', '-'),
]
COLUMNS = ['modset', 'model', 'w_hat', 'excess_balanced', 'excess_weighted', 'auroc_misleading',
           'auroc_late_balanced_misleading', 'gap_balanced_misleading', 'gap_weighted_misleading', 'auroc_agree',
           'gap_balanced_agree', 'auroc_all', 'gap_balanced_all', 'first_share_real', 'first_share_real_lo',
           'first_share_real_hi', 'n_all', 'n_misleading', 'n_agree']


def tests(a: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([dict(test=name, x=x, y=y, expected=sign, **rho_stats(a[x], a[y], a.modset))
                         for name, x, y, sign in TESTS])


def chart(a: pd.DataFrame):
    """a-c: only the held-out patients of one vote group (a subset); d: every held-out patient."""
    fig, ax = plt.subplots(2, 2, figsize=(10, 7.9))
    xl = 'note bias $\\Delta w_{1/2} = \\hat w - 1/2$ (training folds)'
    scatter(ax[0, 0], a, 'excess_balanced', 'auroc_misleading', 'a  VOTE SUBSET, note misleads: model AUROC', xl,
            'model AUROC', ref=.5)
    scatter(ax[0, 1], a, 'excess_balanced', 'gap_balanced_misleading',
            'b  VOTE SUBSET, note misleads: early − late fusion gap', xl, 'AUROC: model − its late fusion', ref=0)
    scatter(ax[1, 0], a, 'excess_balanced', 'auroc_agree', 'c  VOTE SUBSET, calls agree (control): model AUROC', xl,
            'model AUROC', ref=.5)
    scatter(ax[1, 1], a, 'w_hat', 'first_share_real', 'd  ALL held-out patients (no vote): note weight without swaps',
            'effective note weight $\\hat w$, from swaps (training folds)', 'note weight, no swaps (held-out)',
            identity=True)
    ax[0, 0].legend(fontsize=6.5)
    pct = lambda c: f'{100 * (a[c] / a.n_all).min():.0f}–{100 * (a[c] / a.n_all).max():.0f}%'
    fig.text(.01, .005, 'a–c use only the held-out patients of one vote group (the other models\' consensus note-only '
             'and signal-only calls): note misleads = note call wrong and signal call right\n'
             f'({pct("n_misleading")} of the held-out patients, by model); calls agree = both calls the same '
             f'({pct("n_agree")}). d uses every held-out patient with the real inputs, without a vote.',
             fontsize=6.5, color='grey')
    fig.tight_layout(rect=(0, .04, 1, 1))
    return fig


def chart_vote_vs_all(a: pd.DataFrame):
    """Columns: the vote subset where the note misleads (left) and all held-out patients (right); rows: the model's
    AUROC and its early - late fusion gap. Shows that the vote isolates the patients where the bias does harm."""
    fig, ax = plt.subplots(2, 2, figsize=(10, 7.9))
    xl = 'note bias $\\Delta w_{1/2} = \\hat w - 1/2$ (training folds)'
    gap = 'AUROC: model − its late fusion'
    scatter(ax[0, 0], a, 'excess_balanced', 'auroc_misleading', 'a  VOTE SUBSET, note misleads: model AUROC', xl,
            'model AUROC', ref=.5)
    scatter(ax[0, 1], a, 'excess_balanced', 'auroc_all', 'b  ALL held-out patients (no vote): model AUROC', xl,
            'model AUROC', ref=.5)
    scatter(ax[1, 0], a, 'excess_balanced', 'gap_balanced_misleading',
            'c  VOTE SUBSET, note misleads: early − late fusion gap', xl, gap, ref=0)
    scatter(ax[1, 1], a, 'excess_balanced', 'gap_balanced_all',
            'd  ALL held-out patients (no vote): early − late gap',
            xl, gap, ref=0)
    ax[0, 0].legend(fontsize=6.5)
    pct = f'{100 * (a.n_misleading / a.n_all).min():.0f}–{100 * (a.n_misleading / a.n_all).max():.0f}%'
    fig.text(.01, .005, f'Vote subset: held-out patients whose consensus note call is wrong, signal call right ({pct} '
             'of the held-out patients, by model). All: every held-out patient of the outer folds, pooled. Gap: model\n'
             'AUROC minus that of its own balanced late fusion on the same patients (< 0: the early fusion is worse).',
             fontsize=6.5, color='grey')
    fig.tight_layout(rect=(0, .04, 1, 1))
    return fig


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cohort', default=None, help='cohort version (default from mmd.toml)')
    p.add_argument('--state', default=None, help='default: analysis.state in mmd.toml')
    p.add_argument('--out', default=None, help='default: validation/ in the state\'s analysis folder')
    a = p.parse_args()
    cfg = load(cohort_version=a.cohort)
    src = folder(cfg, a.state)
    out = a.out or f'{src}/validation'
    audit = fsio.read_csv(f'{src}/audit.csv')
    audit = audit[audit.identifiable.astype(bool)]
    t = tests(audit)
    fsio.write_csv(t.round(4), f'{out}/heldout.csv')
    fsio.write_csv(audit[COLUMNS].round(4), f'{out}/heldout_models.csv')
    print('saved', fsio.savefig(chart(audit), f'{out}/heldout.png', dpi=200))
    print('saved', fsio.savefig(chart_vote_vs_all(audit), f'{out}/heldout_vote_vs_all.png', dpi=200))
    pd.set_option('display.width', 200)
    print(t.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
