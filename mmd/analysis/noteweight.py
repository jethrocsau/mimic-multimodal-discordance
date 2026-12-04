"""Modality bias (Figure 2): each model's excess discordance sensitivity on one scale from -1 to +1, from the saved
per-stay scores (no vectors, no refitting).

For a swap of modality m (an opposite-outcome donor's m in place of the stay's own), three discordance sensitivities
on the same stays and donors, from the model's own evidence:

    DS_m        the model (its early fusion)
    DS_m^LF     the equal-weight late fusion of the single-modality probes (the expected DS: no bias)
    DS_m^only   the m-only probe (a model that reads only m)
    and 0       a model that ignores m (swapping m changes nothing)

Excess DS_m is the model's position on the line  ignores m (0) -- balanced (DS_m^LF) -- only m (DS_m^only):

    DS_m >= DS_m^LF:  (DS_m - DS_m^LF) / (DS_m^only - DS_m^LF)     0 .. +1 (+1: as m-led as reading m alone)
    DS_m <  DS_m^LF:  (DS_m - DS_m^LF) / DS_m^LF                   -1 .. 0 (-1: ignores m)

For a two-modality set, the note lean is the excess DS of the note swap, and minus the excess DS of the signal swap:
two estimates of one bias on one scale (-1 only the ECG / X-ray, 0 balanced, +1 only the note). 95% intervals:
outcome-stratified stay bootstrap.

    one(cfg, model, modset, state)       one model's row
    table(cfg, modset, state)            one row per model
    chart(t, state)                      the figure
    report(cfg, modsets, out, state)     -> <out>/modality_bias.csv, fig2_modality_bias.png (`mmd note-weight`)
"""
from typing import Iterable, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .. import fsio
from ..modsets import NOTE
from .common import ORDER, SET_COLOUR, SET_LABEL, TWINS, Saved, boot_index, ds, label, models as set_models, position, style

N_BOOT = 300
CSV, PNG = 'modality_bias.csv', 'fig2_modality_bias.png'


def one(cfg, model: str, modset: str, state: str, level: str = 'L3', n_boot: int = N_BOOT) -> dict:
    s = Saved(cfg, model, modset, state, level)
    y = s.y
    # each swap: the model, the late fusion, and the swapped modality's own probe (its donor score recovered from the
    # late fusion: bench_cf = (other modality's own score + donor's score) / 2)
    swaps = {}
    for mod, own, other in ((NOTE, s.note, s.signal), (s.sig, s.signal, s.note)):
        donor = 2 * s.bench_cf[mod] - other[:, None]
        swaps[mod] = (s.joint_cf[mod], s.bench_cf[mod], own, donor)

    def lean(i):
        out = {}
        for mod, (j_cf, b_cf, own, donor) in swaps.items():
            d, lf, only = ds(y[i], s.joint[i], j_cf[i]), ds(y[i], s.bench[i], b_cf[i]), ds(y[i], own[i], donor[i])
            out[mod] = (d, lf, only, position(d, lf, only))
        return out

    full = lean(np.arange(len(y)))
    boot = [lean(i) for i in boot_index(y, n_boot)]
    row = dict(modset=modset, model=model, label=label(model), readout=s.readout, level_id=level, n=len(y),
               auroc=roc_auc_score(y, s.joint))
    for mod, key, sign in ((NOTE, 'note', 1), (s.sig, 'signal', -1)):
        d, lf, only, pos = full[mod]
        bs = np.array([sign * b[mod][3] for b in boot])
        row.update({f'ds_{key}': d, f'ds_lf_{key}': lf, f'ds_only_{key}': only, f'excess_{key}': pos,
                    f'lean_{key}': sign * pos, f'lean_{key}_lo': np.percentile(bs, 2.5),
                    f'lean_{key}_hi': np.percentile(bs, 97.5)})
    return row


def table(cfg, modset: str, state: str, models=None, level: str = 'L3', n_boot: int = N_BOOT) -> pd.DataFrame:
    return pd.DataFrame([one(cfg, m, modset, state, level, n_boot) for m in set_models(modset, models, cfg)])


def chart(t: pd.DataFrame, state: str = '', level: str = 'L3'):
    """Note lean per model from the note swap (filled) and from the ECG / X-ray swap (open), 95% intervals; AUROC on
    the right; brackets join the twin models."""
    sets = [ms for ms in ORDER if ms in set(t.modset)] + sorted(set(t.modset) - set(ORDER))
    order = [m for ms in sets for m in sorted(t[t.modset == ms].model,
             key=lambda x: ORDER.get(ms, []).index(x) if x in ORDER.get(ms, []) else len(ORDER.get(ms, [])))]
    r_ = t.set_index('model')
    ys = {m: len(order) - i + 0.6 * (len(sets) - 1 - sets.index(r_.loc[m, 'modset'])) for i, m in enumerate(order)}
    fig, ax = plt.subplots(figsize=(9.8, 0.6 * len(order) + 1.4))
    for m in order:
        r, y = r_.loc[m], ys[m]
        c = SET_COLOUR.get(r.modset, 'grey')
        for key, dy, kw in (('note', .12, dict(fmt='o', color=c, mec='k', ms=9)),
                            ('signal', -.14, dict(fmt='D', color=c, mfc='white', mec=c, ms=6))):
            v = r[f'lean_{key}']
            ax.errorbar(v, y + dy, xerr=[[v - r[f'lean_{key}_lo']], [r[f'lean_{key}_hi'] - v]], capsize=2.5, lw=1.4, **kw)
        ax.text(1.62, y, f'{r.auroc:.2f}', va='center', fontsize=9, color='#444444')
    for (a, b), xm, llm in zip(TWINS, (1.3, 1.43), ('Llama', 'Gemma')):     # twins: same LLM, ECG fused differently
        if a in ys and b in ys:
            ax.plot([xm, xm + .025, xm + .025, xm], [ys[a], ys[a], ys[b], ys[b]], color='#999999', lw=1, clip_on=False)
            ax.text(xm + .04, (ys[a] + ys[b]) / 2, llm, rotation=90, va='center', ha='left', fontsize=7.5, color='#777777')
    ax.axvline(0, color='k', lw=1, ls='--')
    ax.set_yticks(list(ys.values()))
    ax.set_yticklabels([label(m) for m in ys], fontsize=9)
    ax.set_xlim(-1.08, 1.22)
    ax.spines['bottom'].set_bounds(-1, 1)
    ax.set_xticks([-1, -.5, 0, .5, 1])
    ax.set_xticklabels(['−1\nonly the ECG / X-ray', '−0.5', '0\nbalanced\n(late fusion)', '+0.5', '+1\nonly the note'])
    ax.text(1.62, max(ys.values()) + .8, 'AUROC', fontsize=8.5, ha='left', color='#444444', clip_on=False)
    ax.set_xlabel('excess discordance sensitivity: which modality the model follows (95% interval)')
    style(ax, 'Which modality does each model follow?')
    h = [plt.Line2D([], [], marker='o', ls='', color=SET_COLOUR[ms], mec='k', ms=8) for ms in sets if ms in SET_COLOUR]
    h += [plt.Line2D([], [], marker='o', ls='', color='#bbbbbb', mec='k', ms=8),
          plt.Line2D([], [], marker='D', ls='', mfc='white', mec='#777777', ms=6)]
    ax.legend(h, [SET_LABEL[ms] for ms in sets if ms in SET_COLOUR] + ['from the note swap', 'from the ECG / X-ray swap'],
              loc='upper left', bbox_to_anchor=(0, .9), frameon=False, fontsize=8)
    fig.text(.01, .005, f'{level}{", " + state + " state" if state else ""}, 1-year mortality. Excess DS: where the model\'s '
                        'discordance sensitivity (an opposite-outcome patient\'s note, or ECG / X-ray, swapped in) sits between '
                        'a model that ignores that modality, the equal-weight late fusion of the model\'s own single-modality '
                        'probes (0) and the probe of that modality alone. The ECG / X-ray swap is sign-flipped onto the same '
                        'axis. Brackets: twin models with the same language model, the ECG fed in by cross-attention (Flamingo) '
                        'or as prompt tokens (SP).', fontsize=6.6, color='grey', wrap=True)
    fig.tight_layout(rect=(0, .07, .88, 1))
    return fig


def report(cfg, modsets: Iterable[str], out: str, state: str, models=None, level: str = 'L3',
           n_boot: int = N_BOOT) -> pd.DataFrame:
    tabs = [table(cfg, ms, state, models, level, n_boot) for ms in modsets]
    t = pd.concat([x for x in tabs if len(x)], ignore_index=True)
    fsio.write_csv(t, f'{out}/{CSV}')
    fig = chart(t, state, level)
    print('saved', fsio.savefig(fig, f'{out}/{PNG}', dpi=170))
    plt.close(fig)
    return t


def redraw(out: str, state: str = '', level: str = 'L3') -> Optional[str]:
    """The figure again from <out>/modality_bias.csv (no recomputation)."""
    fig = chart(fsio.read_csv(f'{out}/{CSV}'), state, level)
    path = fsio.savefig(fig, f'{out}/{PNG}', dpi=170)
    plt.close(fig)
    return path
