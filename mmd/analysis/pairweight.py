"""Pair-level weight (Figure S2, an extension of Figure 2): the weight on each modality from individual swaps,
without a ratio of AUROC differences. For a two-modality set with modalities first and second (common.pair: the note
first when the set has one), the change in the model's log-odds over every (stay, opposite-outcome donor) pair is
regressed on the change in the swapped modality's own probe log-odds; the first modality's share is
slope_first / (slope_first + slope_second), 0.5 for the equal-weight late fusion and 1 for a model that reads only the
first modality. Pairs binned by the size of the probe change give a dose-response curve, and the shares are
rank-correlated with Figure 2's weight w-hat (note_weight.csv in the same folder). Reads the saved per-stay scores; 95%
intervals by outcome-stratified stay bootstrap.

    one, table(cfg, modset, state)     one model's row and bins; one row per model
    chart(t, bins)                     Figure S2: share vs w-hat, and the dose-response of the first modality's swap
    report(cfg, modsets, out, state)   -> pair_weight.csv, pair_weight_bins.csv, figS2_pair_weight.png
                                          (`mmd pair-weight`, after `mmd note-weight` into the same folder)
"""
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .. import fsio
from .common import (Saved, boot_index, label, mod_name, models as set_models, place_labels, set_colour, set_label,
                     style)

N_BINS = 10
CSV, BINS_CSV, PNG = 'pair_weight.csv', 'pair_weight_bins.csv', 'figS2_pair_weight.png'
PALETTE = ['#2a78d6', '#1baf7a', '#eb6834', '#9467bd', '#c9a227', '#d62728', '#17becf', '#8c564b']


def _slope(x, y) -> float:
    x, y = x - x.mean(), y - y.mean()
    v = (x * x).sum()
    return float((x * y).sum() / v) if v > 0 else np.nan


def pairs(s: Saved) -> dict:
    """{mod: (d_model, d_mod)}, each n_stays x draws: the model's and the swapped modality's own probe change."""
    return {mod: (s.joint_cf[mod] - s.joint[:, None], s.donor[mod] - own[:, None])
            for mod, own in ((s.first, s.first_only), (s.second, s.second_only))}


def one(cfg, model: str, modset: str, state: str, level: str = 'L3', n_boot: int = 300) -> tuple:
    """(one row for the model, its dose-response bins)."""
    s = Saved(cfg, model, modset, state, level)
    p = pairs(s)

    def fit(i):
        sl = {}
        for mod, (dm, dx) in p.items():
            a, b = dx[i].ravel(), dm[i].ravel()
            ok = np.isfinite(a) & np.isfinite(b)
            sl[mod] = _slope(a[ok], b[ok])
        tot = sl[s.first] + sl[s.second]
        return sl[s.first], sl[s.second], sl[s.first] / tot if np.isfinite(tot) and tot != 0 else np.nan

    full = fit(np.arange(len(s.y)))
    boot = np.array([fit(i) for i in boot_index(s.y, n_boot)])
    lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    row = dict(modset=modset, model=model, label=label(model), readout=s.readout, level_id=level, first=s.first,
               second=s.second, n_stays=len(s.y), n_pairs=int(np.isfinite(p[s.first][0]).sum()),
               slope_first=full[0], slope_first_lo=lo[0], slope_first_hi=hi[0], slope_second=full[1],
               slope_second_lo=lo[1], slope_second_hi=hi[1], first_share=full[2], first_share_lo=lo[2],
               first_share_hi=hi[2])
    bins = []
    for mod, key in ((s.first, 'first'), (s.second, 'second')):
        dm, dx = p[mod]
        a, b = dx.ravel(), dm.ravel()
        ok = np.isfinite(a) & np.isfinite(b)
        a, b = a[ok], b[ok]
        edges = np.unique(np.quantile(a, np.linspace(0, 1, N_BINS + 1)))
        k = np.clip(np.searchsorted(edges, a, side='right') - 1, 0, len(edges) - 2)
        for j in range(len(edges) - 1):
            m = k == j
            if m.any():
                bins.append(dict(modset=modset, model=model, label=label(model), swap=key, bin=j, n=int(m.sum()),
                                 d_mod=float(a[m].mean()), d_model=float(b[m].mean()),
                                 d_model_se=float(b[m].std(ddof=1) / np.sqrt(m.sum())) if m.sum() > 1 else np.nan))
    return row, bins


def table(cfg, modset: str, state: str, models=None, level: str = 'L3', n_boot: int = 300) -> tuple:
    got = [one(cfg, m, modset, state, level, n_boot) for m in set_models(modset, models, cfg)]
    return pd.DataFrame([r for r, _ in got]), pd.DataFrame([b for _, bs in got for b in bs])


def with_weight(t: pd.DataFrame, nw: pd.DataFrame) -> pd.DataFrame:
    """The pair-level table with Figure 2's w-hat, its interval and whether it is identifiable."""
    cols = ['model', 'w_hat', 'w_hat_lo', 'w_hat_hi', 'identifiable']
    return t.drop(columns=[c for c in cols[1:] if c in t], errors='ignore').merge(nw[cols], on='model', how='left')


def agreement(t: pd.DataFrame) -> dict:
    """Spearman correlation of the pair-level share with w-hat over the identifiable models, overall and per set."""
    k = t[t.identifiable.astype(bool)]
    out = dict(rho=np.nan, p=np.nan, n=len(k))
    if len(k) > 2:
        r = spearmanr(k.first_share, k.w_hat)
        out.update(rho=float(r.statistic), p=float(r.pvalue))
    for ms, g in k.groupby('modset', sort=False):
        out[f'rho_{ms}'] = float(spearmanr(g.first_share, g.w_hat).statistic) if len(g) > 2 else np.nan
    return out


def chart(t: pd.DataFrame, bins: pd.DataFrame):
    """a: pair-level share against Figure 2's w-hat (bars: 95% intervals; open at the right edge: w-hat not
    identifiable); one panel per set: mean model change per decile of the first modality's own probe change, one
    line per model, with the equal-weight late fusion (dotted, d_model = d_mod / 2)."""
    sets = list(dict.fromkeys(t.modset))
    fig, axes = plt.subplots(1, 1 + len(sets), figsize=(5.6 * (1 + len(sets)), 5.2))
    ax = axes[0]
    first = mod_name(t['first'].iloc[0])
    k, u = t[t.identifiable.astype(bool)], t[~t.identifiable.astype(bool)]
    for r in k.itertuples():
        ax.errorbar(r.w_hat, r.first_share, xerr=[[r.w_hat - r.w_hat_lo], [r.w_hat_hi - r.w_hat]],
                    yerr=[[r.first_share - r.first_share_lo], [r.first_share_hi - r.first_share]], fmt='o', ms=8,
                    color=set_colour(r.modset, sets), mec='k', mew=.8, capsize=2, elinewidth=1, zorder=3)
    for r in u.itertuples():
        ax.plot(1.02, r.first_share, 'o', ms=8, mfc='white', mec=set_colour(r.modset, sets), mew=1.5, zorder=3)
    ax.plot([0, 1], [0, 1], ls=':', color='#999999', lw=1)
    ax.axhline(.5, color='#bbbbbb', lw=.8)
    ax.axvline(.5, color='#bbbbbb', lw=.8)
    ax.set_xlim(0, 1.06)
    ax.set_ylim(0, 1.06)
    ag = agreement(t)
    ax.text(.03, .97, f'ρ = {ag["rho"]:+.2f}  (p = {ag["p"]:.3f}, {ag["n"]} models)', transform=ax.transAxes,
            ha='left', va='top', fontsize=8.5, bbox=dict(boxstyle='round,pad=.3', fc='white', ec='#dddddd'))
    ax.set_xlabel(f'ŵ, {first} weight of the matching late fusion (Figure 2)')
    ax.set_ylabel(f'{first} share from swap pairs\n(0.5 = equal-weight late fusion)')
    style(ax, 'a', fontweight='bold', fontsize=11)
    for c, ms in enumerate(sets, start=1):
        ax = axes[c]
        g_set = t[t.modset == ms]
        b = bins[(bins.modset == ms) & (bins.swap == 'first')]
        for i, m in enumerate(g_set.model):
            g = b[b.model == m]
            ax.errorbar(g.d_mod, g.d_model, yerr=1.96 * g.d_model_se, marker='o', ms=3.5, lw=1.2, capsize=2,
                        color=PALETTE[i % len(PALETTE)], label=label(m))
        if len(b):
            xs = np.linspace(b.d_mod.min(), b.d_mod.max(), 2)
            ax.plot(xs, xs / 2, ls=':', color='k', lw=1.2, label='equal-weight late fusion')
        ax.axhline(0, color='#bbbbbb', lw=.8)
        ax.axvline(0, color='#bbbbbb', lw=.8)
        ax.set_xlabel(f'change in the {first}-only probe (log-odds, decile mean)')
        ax.set_ylabel('change in the model (log-odds)')
        style(ax, f'{"abcdef"[c]}  {set_label(ms)}: {first} swapped', fontsize=10.5)
        ax.legend(fontsize=7, frameon=False)
    fig.text(.01, .005, f'Tier {t.level_id.iloc[0]}, 1-year mortality. Every (stay, opposite-outcome donor) pair. Share = '
                        f'slope of the model\'s change on the {first}-only probe\'s change under the {first} swap / '
                        '(that + the same slope under the other modality\'s swap). Dose-response: pairs binned by '
                        'deciles of the swapped probe\'s change; bars: 95% interval of the mean. ρ: Spearman over the '
                        'identifiable models.', fontsize=7, color='grey', wrap=True)
    fig.tight_layout(rect=(0, .05, 1, 1))
    place_labels(axes[0], k.w_hat.to_numpy(), k.first_share.to_numpy(), k.label)
    place_labels(axes[0], np.full(len(u), 1.02), u.first_share.to_numpy(), [f'{v}\n(ŵ not identifiable)' for v in u.label],
                 fontsize=6.5, color='#6b6b6b')
    return fig


def report(cfg, modsets: Iterable[str], out: str, state: str, models=None, level: str = 'L3',
           n_boot: int = 300) -> pd.DataFrame:
    got = [table(cfg, ms, state, models, level, n_boot) for ms in modsets]
    t = pd.concat([a for a, _ in got if len(a)], ignore_index=True)
    bins = pd.concat([b for _, b in got if len(b)], ignore_index=True)
    t = with_weight(t, fsio.read_csv(f'{out}/note_weight.csv'))
    fsio.write_csv(t, f'{out}/{CSV}')
    fsio.write_csv(bins, f'{out}/{BINS_CSV}')
    fig = chart(t, bins)
    print('saved', fsio.savefig(fig, f'{out}/{PNG}', dpi=170))
    plt.close(fig)
    ag = agreement(t)
    within = ', '.join(f'{k[4:]} {v:+.2f}' for k, v in ag.items() if k.startswith('rho_'))
    print(f'first-modality share vs w-hat: Spearman rho {ag["rho"]:+.2f} (p {ag["p"]:.3f}, {ag["n"]} models); '
          f'within set: {within}')
    return t
