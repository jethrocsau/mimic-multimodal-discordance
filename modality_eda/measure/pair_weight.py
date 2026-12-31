"""Agreement between w-hat and the pair-level note weight.

The pair-level weight comes from single swap pairs instead of a ratio of AUROCs: the slope of the model's log-odds
change on the note-only probe's change, as a share of the note and signal slopes (mmd.analysis.pairweight). Reports
the rank agreement of the two estimators over models, and whether the model's shift grows with the size of the
swap (dose-response).

    python modality_eda/measure/pair_weight.py --cohort v2 [--out DIR]
    -> pair_weight_agreement.csv, pair_weight_agreement.png
"""
import argparse
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # the repository root
from modality_eda.common import folder, rho_stats, scatter, set_colour, set_label  # noqa: E402
from mmd import fsio  # noqa: E402
from mmd.config import load  # noqa: E402


def agreement(pw: pd.DataFrame, bins: pd.DataFrame) -> tuple:
    """(per model: w-hat, pair-level share s_pair and their ranks; summary statistics)."""
    t = pw[['modset', 'model', 'w_hat', 'w_hat_lo', 'w_hat_hi', 'first_share', 'first_share_lo', 'first_share_hi',
            'slope_first', 'slope_second', 'n_pairs']].rename(
        columns={'first_share': 's_pair', 'first_share_lo': 's_pair_lo', 'first_share_hi': 's_pair_hi'})
    t['rank_w_hat'], t['rank_s_pair'] = t.w_hat.rank(), t.s_pair.rank()
    st = rho_stats(t.w_hat, t.s_pair, t.modset)
    dose = bins.groupby('model').apply(lambda g: spearmanr(g.sort_values('bin').d_mod, g.sort_values('bin').d_model)[0])
    t['dose_rho'] = t.model.map(dose)
    summary = dict(rank_rho=st['rho'], rank_p=st['p'], loo_min=st['loo_min'], loo_max=st['loo_max'],
                   max_abs_diff=float((t.w_hat - t.s_pair).abs().max()), dose_rho_min=float(dose.min()))
    return t, summary


def chart(t: pd.DataFrame, bins: pd.DataFrame):
    """a: s_pair against w-hat; b: the model's mean shift in each bin of the note-only shift."""
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    scatter(ax[0], t, 'w_hat', 's_pair', 'a  Two estimators of the note weight',
            'effective note weight $\\hat w$ (DS curve)', 'pair-level note share $s_{\\mathrm{pair}}$', identity=True)
    ax[0].legend(loc='lower right', fontsize=6.5)
    sets = list(dict.fromkeys(t.modset))
    for _, r in t.iterrows():                               # one line per model, coloured by set
        g = bins[bins.model == r.model].sort_values('bin')
        ax[1].plot(g.d_mod, g.d_model, marker='o', ms=2.5, lw=1, color=set_colour(r.modset, sets), alpha=.85)
    ax[1].legend(handles=[plt.Line2D([], [], color=set_colour(s, sets), marker='o', ms=3, label=set_label(s))
                          for s in sets], fontsize=6.5, loc='lower right')
    ax[1].axhline(0, color='#bbbbbb', lw=.7, ls=':')
    ax[1].axvline(0, color='#bbbbbb', lw=.7, ls=':')
    ax[1].set_title('b  Dose-response under the note swap', loc='left', fontsize=7.5)
    ax[1].set_xlabel('change in note-only log-odds (bin mean)')
    ax[1].set_ylabel('change in model log-odds (bin mean)')
    fig.tight_layout()
    return fig


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cohort', default=None, help='cohort version (default from mmd.toml)')
    p.add_argument('--out', default=None, help='default: validation/ in the analysis folder')
    a = p.parse_args()
    cfg = load(cohort_version=a.cohort)
    src = folder(cfg)
    out = a.out or f'{src}/validation'
    pw = fsio.read_csv(f'{src}/pair_weight.csv')
    bins = fsio.read_csv(f'{src}/pair_weight_bins.csv')
    bins = bins[bins.model.isin(pw.model) & (bins.swap == 'first')]
    t, summary = agreement(pw, bins)
    fsio.write_csv(t.round(4), f'{out}/pair_weight_agreement.csv')
    print('saved', fsio.savefig(chart(t, bins), f'{out}/pair_weight_agreement.png', dpi=200))
    print({k: round(float(v), 3) for k, v in summary.items()})


if __name__ == '__main__':
    main()
