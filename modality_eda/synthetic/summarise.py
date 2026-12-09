"""Summary of the synthetic recovery sweep (recovery.py): one table and one figure.

    recovery    per setting and true weight: mean w-hat, its bias, the SD over replicates, the share identifiable and
                the coverage of the 95% interval (identifiable replicates)
    departures  per setting, kind, strength and true weight: mean w-hat - w and the model's AUROC
    weak        per second-modality AUROC: the share identifiable and the coverage when identifiable

    python modality_eda/synthetic/summarise.py [--out DIR]
    -> synthetic_summary.csv, fig_synthetic_recovery.png
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'synthetic'))
SET_COLOUR = {'ECG-like': '#2a78d6', 'CXR-like': '#eb6834'}
KIND_LABEL = {'monotone': 'monotone transform', 'noise': 'noise per input (x late-fusion SD)',
              'outside': 'information outside both modalities', 'interaction': 'centred interaction'}


def summary(t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (sweep, st, kind, w, g, ab), d in t.groupby(['sweep', 'setting', 'kind', 'w_true', 'strength', 'auc_b_true']):
        ok = d[d.identifiable.astype(bool)]
        cover = ((ok.lo <= w) & (w <= ok.hi)).mean() if sweep != 'departures' and len(ok) else np.nan
        rows.append(dict(sweep=sweep, setting=st, kind=kind, w_true=w, strength=g, auc_b_true=ab, reps=len(d),
                         w_hat_mean=d.w_hat.mean(), bias=d.w_hat.mean() - w, w_hat_sd=d.w_hat.std(),
                         bias_identifiable=ok.w_hat.mean() - w if len(ok) else np.nan,
                         share_identifiable=d.identifiable.astype(bool).mean(), coverage=cover,
                         ci_width=(ok.hi - ok.lo).mean() if sweep != 'departures' and len(ok) else np.nan,
                         auroc_model=d.auroc_model.mean(), auroc_a=d.auroc_a.mean(), auroc_b=d.auroc_b.mean()))
    return pd.DataFrame(rows)


def chart(s: pd.DataFrame):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    a = ax[0]
    r = s[s.sweep == 'recovery']
    for st, g in r.groupby('setting'):
        g = g.sort_values('w_true')
        a.errorbar(g.w_true + (.008 if st == 'CXR-like' else -.008), g.w_hat_mean, yerr=1.96 * g.w_hat_sd, fmt='o-',
                   color=SET_COLOUR[st], ms=6, lw=1.5, capsize=3,
                   label=f'{st}: coverage {g.coverage.mean():.0%}, identifiable {g.share_identifiable.mean():.0%}')
    a.plot([0, 1], [0, 1], ls=':', color='#888888', lw=1)
    a.set(xlim=(0, 1), ylim=(0, 1), xlabel='true weight on the first modality', ylabel='ŵ (mean ± 1.96 SD over replicates)')
    a.set_title('a  Recovery through the study\'s probes', loc='left', fontweight='bold', fontsize=10)
    a.legend(fontsize=7.5, frameon=False, loc='upper left')

    a = ax[1]
    d = s[s.sweep == 'departures']
    styles = {'noise': '-', 'outside': '--', 'interaction': '-.'}
    for (st, kind), g in d[d.w_true == .7].groupby(['setting', 'kind']):
        if kind == 'monotone':
            continue
        g = g.sort_values('strength')
        a.plot(g.strength, g.bias, styles[kind], marker='o', ms=4, color=SET_COLOUR[st], lw=1.4,
               label=f'{st}, {KIND_LABEL[kind]}')
    a.axhline(0, color='#888888', lw=1)
    a.set(xlabel='strength of the departure', ylabel='ŵ − true weight (true weight 0.7)')
    a.set_title('b  Models that are not a late fusion', loc='left', fontweight='bold', fontsize=10)
    a.legend(fontsize=6.5, frameon=False, loc='lower left')

    a = ax[2]
    k = s[s.sweep == 'weak'].sort_values('auc_b_true')
    a.plot(k.auc_b_true, k.share_identifiable, 'o-', color='#444444', lw=1.5, label='share identifiable')
    a.plot(k.auc_b_true, k.coverage, 's--', color=SET_COLOUR['CXR-like'], lw=1.5,
           label='coverage of the 95% interval, when identifiable')
    a.set(ylim=(-.03, 1.03), xlabel='true AUROC of the second modality', ylabel='share of replicates')
    a.set_title('c  A weak second modality (CXR-like, w = 0.7)', loc='left', fontweight='bold', fontsize=10)
    a.legend(fontsize=7.5, frameon=False, loc='center right')
    for x in ax:
        x.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    return fig


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default=RESULTS)
    a = p.parse_args()
    t = pd.read_csv(f'{a.out}/synthetic_runs.csv')
    s = summary(t)
    s.to_csv(f'{a.out}/synthetic_summary.csv', index=False)
    fig = chart(s)
    fig.savefig(f'{a.out}/fig_synthetic_recovery.png', dpi=160)
    pd.set_option('display.width', 220)
    cols = ['setting', 'w_true', 'w_hat_mean', 'bias', 'w_hat_sd', 'share_identifiable', 'coverage', 'ci_width',
            'auroc_a', 'auroc_b', 'auroc_model']
    print('recovery\n', s[s.sweep == 'recovery'][cols].round(3).to_string(index=False))
    print('\ndepartures\n', s[s.sweep == 'departures'][['setting', 'kind', 'w_true', 'strength', 'bias', 'w_hat_sd',
                                                       'auroc_model']].round(3).to_string(index=False))
    print('\nweak\n', s[s.sweep == 'weak'][['auc_b_true', 'auroc_b', 'share_identifiable', 'coverage', 'bias_identifiable',
                                            'ci_width']].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
