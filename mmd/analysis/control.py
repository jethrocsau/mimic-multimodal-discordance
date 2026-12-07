"""Same-outcome control (Figure S3, an extension of Figure 2): how much of the loss under a swap comes from the
input belonging to another patient rather than from it pointing to the other outcome. For a two-modality set with
modalities first and second (common.pair: the note first when the set has one), each modality is swapped in from a
donor of the same fold, age band and sex with the opposite outcome (the swap of Figures 2 and 3) or with the same
outcome (the control), and the discordance sensitivity (DS) of the model and of its equal-weight late fusion is
computed for both. A DS near 0 under the same-outcome swap means the score measures conflict about the outcome, not a
generic mismatch. Reads the saved per-stay scores; 95% intervals by outcome-stratified stay bootstrap.

    one, table(cfg, modset, state)       one model's row per swapped modality; every model of a set
    chart(t)                             Figure S3: DS under both swaps of the first modality, model and late fusion
    report(cfg, modsets, out, state)     -> same_outcome.csv, figS3_same_outcome.png (`mmd same-outcome`)
"""
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .. import fsio
from .common import Saved, boot_index, ds, label, mod_name, models as set_models, set_colour, set_label, style

CSV, PNG = 'same_outcome.csv', 'figS3_same_outcome.png'
LOOK = {('model', 'opposite'): dict(marker='o', color='#f47230', mfc='#f47230'),
        ('model', 'same'): dict(marker='o', color='#f47230', mfc='white'),
        ('late', 'opposite'): dict(marker='s', color='#222222', mfc='#222222'),
        ('late', 'same'): dict(marker='s', color='#222222', mfc='white')}
NAMES = {'model': 'model (early fusion)', 'late': 'equal-weight late fusion'}


def one(cfg, model: str, modset: str, state: str, level: str = 'L3', n_boot: int = 300) -> list:
    """One row per swapped modality: DS of the model and of its late fusion under the opposite- and the
    same-outcome swap, each with a 95% bootstrap interval."""
    s = Saved(cfg, model, modset, state, level)
    idx = boot_index(s.y, n_boot)
    ref = {'model': s.joint, 'late': s.bench}
    swapped = {('model', 'opposite'): s.joint_cf, ('model', 'same'): s.joint_same,
               ('late', 'opposite'): s.bench_cf, ('late', 'same'): s.bench_same}
    rows = []
    for mod in (s.first, s.second):
        r = dict(modset=modset, model=model, label=label(model), readout=s.readout, level_id=level, n=len(s.y),
                 swapped=mod, position='first' if mod == s.first else 'second')
        for (who, swap), cf in swapped.items():
            k = f'ds_{who}_{swap}'
            v = [ds(s.y[i], ref[who][i], cf[mod][i]) for i in idx]
            r[k] = ds(s.y, ref[who], cf[mod])
            r[f'{k}_lo'], r[f'{k}_hi'] = np.nanpercentile(v, [2.5, 97.5])
        rows.append(r)
    return rows


def table(cfg, modset: str, state: str, models=None, level: str = 'L3', n_boot: int = 300) -> pd.DataFrame:
    return pd.DataFrame([r for m in set_models(modset, models, cfg)
                         for r in one(cfg, m, modset, state, level, n_boot)])


def chart(t: pd.DataFrame):
    """Rows: models, grouped by set. x: DS when the first modality is swapped in from an opposite-outcome donor
    (filled) or a same-outcome donor (open), for the model (circles) and its equal-weight late fusion (squares)."""
    d = t[t.position == 'first'].reset_index(drop=True)
    sets = list(dict.fromkeys(d.modset))
    y, pos = 0., []
    for i, r in d.iterrows():
        if i and r.modset != d.modset[i - 1]:
            y += .7
        pos.append(-y)
        y += 1
    fig, ax = plt.subplots(figsize=(8.5, .48 * y + 1.6))
    off = {('model', 'opposite'): .15, ('late', 'opposite'): .05, ('model', 'same'): -.05, ('late', 'same'): -.15}
    for i, r in d.iterrows():
        for (who, swap), dy in off.items():
            k = f'ds_{who}_{swap}'
            lk = LOOK[(who, swap)]
            ax.errorbar(r[k], pos[i] + dy, xerr=[[r[k] - r[f'{k}_lo']], [r[f'{k}_hi'] - r[k]]], ls='', ms=6.5,
                        marker=lk['marker'], color=lk['color'], mfc=lk['mfc'], mec=lk['color'], mew=1.3, capsize=2,
                        elinewidth=1)
    ax.axvline(0, color='#bbbbbb', lw=.9)
    ax.set_yticks(pos, [r.label for r in d.itertuples()], fontsize=8.5)
    for tick, ms in zip(ax.get_yticklabels(), d.modset):
        tick.set_color(set_colour(ms, sets))
    first = mod_name(d['swapped'].iloc[0])
    ax.set_xlabel(f'DS, {first} swapped (share of the AUROC above chance lost)')
    style(ax, f'Same-outcome control: the {first} swapped in from another patient', fontsize=10.5, pad=30)
    h = [plt.Line2D([], [], ls='', ms=7, mec=LOOK[k]['color'], mew=1.3, marker=LOOK[k]['marker'],
                    color=LOOK[k]['color'], mfc=LOOK[k]['mfc'],
                    label=f'{NAMES[k[0]]}, {"opposite" if k[1] == "opposite" else "same"}-outcome donor')
         for k in (('model', 'opposite'), ('late', 'opposite'), ('model', 'same'), ('late', 'same'))]
    ax.legend(handles=h, fontsize=7.5, frameon=False, loc='lower left', bbox_to_anchor=(0, 1), ncol=2)
    n = ' and '.join(f'{int(g.n.iloc[0]):,} {set_label(ms)}' for ms, g in d.groupby('modset', sort=False))
    fig.text(.01, .005, f'Tier {d.level_id.iloc[0]}, 1-year mortality; {n} stays. Donors share the recipient\'s fold, '
                        'age band and sex; 5 draws. DS = (AUROC − mean AUROC with the swap) / (AUROC − 0.5). '
                        'Bars: 95% bootstrap.', fontsize=7, color='grey', wrap=True)
    fig.tight_layout(rect=(0, .04, 1, 1))
    return fig


def report(cfg, modsets: Iterable[str], out: str, state: str, models=None, level: str = 'L3',
           n_boot: int = 300) -> pd.DataFrame:
    t = pd.concat([table(cfg, ms, state, models, level, n_boot) for ms in modsets], ignore_index=True)
    fsio.write_csv(t, f'{out}/{CSV}')
    fig = chart(t)
    print('saved', fsio.savefig(fig, f'{out}/{PNG}', dpi=170))
    plt.close(fig)
    return t
