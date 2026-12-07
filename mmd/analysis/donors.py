"""Donor match: how closely each swap donor resembles its recipient. Donors come from the recipient's own fold and age
band x sex cell, with the opposite outcome (counterfactual, the swaps) or the same outcome (matched, the control);
only the draws that received a model pass are counted. Reports the recipient-donor age gap overall and per age band,
checks the sex, fold, band and outcome matches, and counts how often each donor is reused across recipients.

    table(cfg, modset, level)   one row per (recipient, family, draw); patient-level, kept in memory only
    summary(t)                  per set x family (x age band): age gap, share within 5 / 10 years, match checks, reuse
    chart(t, s)                 age-gap distribution; age gap by age band
    report(cfg, modsets, out)   -> donor_match.csv, fig_donor_match.png (`mmd donor-match`)
"""
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .. import fsio
from ..cohort import AGE_GROUPS, age_group
from .audit import cohort_stays
from .common import set_colour, set_label, style

FAMILIES = {'counterfactual': 'opposite-outcome donor (the swaps)', 'matched': 'same-outcome donor (the control)'}


def table(cfg, modset: str, level: str = 'L3') -> pd.DataFrame:
    d = cfg.cohort_of(modset).cohort_dir(modset)
    c = fsio.read_parquet(f'{d}/cohort_{level}.parquet').set_index('stay_id')
    p = fsio.read_csv(f'{d}/donor_plan_{modset}_{level}.csv')
    p = p[(p.level_id == level) & (p.draw < cfg.n_draws_model) & p.recipient.isin(cohort_stays(cfg, modset, level))]
    r, dn = c.loc[p.recipient], c.loc[p.donor]
    t = pd.DataFrame(dict(modset=modset, family=p.family.to_numpy(), recipient=p.recipient.to_numpy(),
                          donor=p.donor.to_numpy(), draw=p.draw.to_numpy(), pool=p.pool.to_numpy(),
                          age_r=r.age.to_numpy(float), age_d=dn.age.to_numpy(float),
                          sex_r=r.sex.astype(str).to_numpy(), sex_d=dn.sex.astype(str).to_numpy(),
                          fold_r=r.fold.to_numpy(), fold_d=dn.fold.to_numpy(),
                          y_r=r.y.to_numpy(), y_d=dn.y.to_numpy()))
    t['band'] = age_group(t.age_r)
    t['band_d'] = age_group(t.age_d)
    t['gap'] = t.age_d - t.age_r
    return t


def _stats(g: pd.DataFrame) -> dict:
    a = g.gap.abs()
    use = g.groupby('donor').size()
    return dict(recipients=g.recipient.nunique(), pairs=len(g), median_abs_gap=a.median(),
                abs_gap_q1=a.quantile(.25), abs_gap_q3=a.quantile(.75), mean_abs_gap=a.mean(),
                within_5y=(a <= 5).mean(), within_10y=(a <= 10).mean(), max_abs_gap=a.max(),
                same_sex=(g.sex_r == g.sex_d).mean(), same_fold=(g.fold_r == g.fold_d).mean(),
                same_band=(g.band == g.band_d).mean(),
                outcome_as_planned=((g.y_r != g.y_d) if g.family.iloc[0] == 'counterfactual' else (g.y_r == g.y_d)).mean(),
                median_pool=g.pool.median(), min_pool=g.pool.min(),
                distinct_donors=len(use), donor_uses_median=use.median(), donor_uses_max=use.max())


def summary(t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ms, fam), g in t.groupby(['modset', 'family'], sort=False):
        rows.append(dict(modset=ms, family=fam, band='all', **_stats(g)))
        for b in AGE_GROUPS:
            gb = g[g.band == b]
            if len(gb):
                rows.append(dict(modset=ms, family=fam, band=b, **_stats(gb)))
    return pd.DataFrame(rows)


def chart(t: pd.DataFrame, s: pd.DataFrame):
    sets = list(dict.fromkeys(t.modset))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw=dict(width_ratios=(1.1, 1)))
    ax = axes[0]                                         # a: donor - recipient age
    lim = int(np.ceil(t.gap.abs().max() / 5) * 5)
    bins = np.arange(-lim, lim + 1, 2)
    for ms in sets:
        c = set_colour(ms, sets)
        for fam, kw in (('counterfactual', dict(histtype='stepfilled', alpha=.35, lw=0)),
                        ('matched', dict(histtype='step', lw=1.6))):
            g = t[(t.modset == ms) & (t.family == fam)]
            if not len(g):
                continue
            m = s[(s.modset == ms) & (s.family == fam) & (s.band == 'all')].iloc[0]
            ax.hist(g.gap, bins=bins, density=True, color=c, **kw,
                    label=f'{set_label(ms)}, {fam.replace("counterfactual", "opposite").replace("matched", "same")}'
                          f' outcome: median |gap| {m.median_abs_gap:.0f} y, {m.within_10y:.0%} within 10 y')
    ax.axvline(0, color='k', lw=.8)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.45)             # room for the legend above the peak
    ax.set_xlabel('donor age − recipient age (years)')
    ax.set_ylabel('share of donor pairs (density)')
    ax.legend(fontsize=7.5, frameon=False, loc='upper left')
    style(ax, 'a  How far apart in age are recipient and donor?', fontsize=10.5)
    ax = axes[1]                                         # b: |gap| by the recipient's age band, opposite-outcome donors
    w = .36
    for i, ms in enumerate(sets):
        g = t[(t.modset == ms) & (t.family == 'counterfactual')]
        data = [g[g.band == b].gap.abs().to_numpy() for b in AGE_GROUPS]
        pos = np.arange(len(AGE_GROUPS)) + (i - (len(sets) - 1) / 2) * w
        ok = [j for j, x in enumerate(data) if len(x)]
        bp = ax.boxplot([data[j] for j in ok], positions=pos[ok], widths=w * .85, patch_artist=True, showfliers=False,
                        medianprops=dict(color='k', lw=1.4), whiskerprops=dict(color='#555555'),
                        capprops=dict(color='#555555'))
        for b in bp['boxes']:
            b.set(facecolor=set_colour(ms, sets), alpha=.6, edgecolor='#555555')
        for j in ok:
            ax.text(pos[j], -1.2, f'{g[g.band == AGE_GROUPS[j]].recipient.nunique():,}', ha='center', va='top',
                    fontsize=7, color='grey')
    ax.set_xticks(range(len(AGE_GROUPS)), [f'{b}\n(band width {_width(b)})' for b in AGE_GROUPS], fontsize=8.5)
    ax.set_ylim(bottom=-4.5)
    ax.set_xlabel("recipient's age band (numbers: recipients)")
    ax.set_ylabel('|donor age − recipient age| (years)')
    h = [plt.Rectangle((0, 0), 1, 1, fc=set_colour(ms, sets), alpha=.6, ec='#555555', label=set_label(ms)) for ms in sets]
    ax.legend(handles=h, fontsize=8, frameon=False, loc='upper right')
    style(ax, 'b  Age gap by age band (opposite-outcome donors)', fontsize=10.5)
    fig.text(.01, .005, f'Donors are drawn from the recipient\'s own fold and age band × sex cell ({t.draw.nunique()} '
                        'per recipient, with replacement), so the age match is only as close as the band. Recipients of the discordance '
                        'analysis, L3. Boxes: quartiles; whiskers: 1.5 × IQR, outliers not shown.',
             fontsize=7.5, color='grey', wrap=True)
    fig.tight_layout(rect=(0, .04, 1, 1))
    return fig


def _width(b: str) -> str:
    lo, _, hi = b.partition('-')
    return f'{int(hi) - int(lo) + 1} y' if hi else 'open'


def report(cfg, modsets: Iterable[str], out: str, level: str = 'L3') -> pd.DataFrame:
    t = pd.concat([table(cfg, ms, level) for ms in modsets], ignore_index=True)
    s = summary(t)
    fsio.write_csv(s, f'{out}/donor_match.csv')
    fig = chart(t, s)
    print('saved', fsio.savefig(fig, f'{out}/fig_donor_match.png', dpi=170))
    plt.close(fig)
    return s
