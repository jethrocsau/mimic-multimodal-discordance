"""Early vs late fusion (Figure 1). For a two-modality set with modalities first and second (common.pair: the note
first when the set has one), each model's probe on its hidden state after reading both together (early fusion) is
compared with the late fusion of a first-only and a second-only probe, using the model's own encoder of the second
modality or another model's or a standalone encoder swapped in. Each row also has the stacked (weighted) late fusion
and the first-only and second-only AUROCs; differences use a paired, outcome-stratified stay bootstrap. Reads only
the saved per-stay scores of `mmd discordance`.

    table(cfg, modset)                 one row per (model, readout, second-modality source, tier)
    fig1(t), fig1b(t)                  early vs late fusion with the model's own encoder; with every encoder swapped in
    report(cfg, modsets, out, state)   -> swap_<set>.csv, swap_summary.csv, swap_levels.png, fig1_early_vs_late.png,
                                          fig1b_encoder_swap.png (`mmd swap`)
"""
from typing import Dict, Iterable, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .. import fsio
from ..models.base import all_models
from .common import (ANSWER_CLF, ORDER, SET_LABEL, STATES, clf_of, label, mod_name, pair, scores_path, stacked, style,
                     tier_folds, weight_share)
from .discordance import ENCODER, PREFUSION

COLOURS = {'early': '#2a78d6', 'native': '#1baf7a', 'swap': '#eb6834', 'weighted': '#1baf7a', 'first': '#b07cc6',
           'second': '#c9a227'}
HATCH = dict(hatch='\\\\\\', colour='#0d6b4d')                 # weighted late fusion: the late-fusion green, hatched
ENC_COLOURS = ['#7f7f7f', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#17becf']


def models_with_scores(cfg, modset: str) -> list:
    return sorted(m for m in all_models() if fsio.exists(scores_path(cfg, m, modset)))


def _second_sources(standalone: bool) -> Dict[str, str]:
    """benchmark -> label of the second-modality sources to swap in besides the models' own encoders."""
    if not standalone:
        return {}
    from .encoders import ENCODERS
    return {ENCODER + k: e.label for k, e in ENCODERS.items() if not e.mimic_exposure}


class Scores:
    """One set's saved per-stay log-odds, per tier: second-only scores per source, first-only scores and early fusion
    per model."""

    def __init__(self, cfg, modset: str, models: Optional[Iterable[str]] = None, clf: Optional[str] = None,
                 standalone: bool = False, readouts=None):
        clf = clf or clf_of('answer', cfg)
        self.modset, self.clf = modset, clf
        self.late = getattr(cfg, 'late_fusion', PREFUSION)   # 'own': per-readout sources; no encoder swaps
        self.models = sorted(models or models_with_scores(cfg, modset))
        extra = _second_sources(standalone) if self.late == PREFUSION else {}
        self.second: Dict[tuple, pd.Series] = {}          # (source, tier) -> second-only score by stay
        self.first: Dict[tuple, pd.Series] = {}           # (model, tier) -> first-only score by stay
        self.mods: tuple = ()                             # (first, second) modality keys
        self.early: Dict[tuple, pd.Series] = {}           # (model, tier, readout) -> score by stay
        self.y: Dict[str, pd.Series] = {}                 # tier -> outcome by stay
        self.folds: Dict[str, pd.Series] = {}             # tier -> fold by stay
        for m in self.models:
            s_all = fsio.read_parquet(scores_path(cfg, m, modset))
            s = s_all[s_all.clf == clf]
            self.mods = ka, kb = pair(s['mod'].unique())
            b = s[(s.track != 'model') & (s.arm == 'without')]
            if self.late == PREFUSION:
                ro = sorted(b.readout.unique())[0]         # the prefusion sources are the same for every readout
            else:                                          # 'own' reads the early fusion's readout: one per model
                ro = [r for r in sorted(b[b.benchmark == self.late].readout.unique()) if not readouts or r in readouts]
                if len(ro) != 1:
                    raise ValueError(f'{m}: late fusion {self.late!r} needs one readout (pass a state), got {ro}')
                ro = ro[0]
            b = b[b.readout == ro]
            for lv, g in b[b.benchmark == self.late].groupby('level_id'):
                self.second[(m, lv)] = g[g['mod'] == ka].set_index('stay_id').score    # without ka = only kb
                self.first[(m, lv)] = g[g['mod'] == kb].set_index('stay_id').score
                self.y.setdefault(lv, g.drop_duplicates('stay_id').set_index('stay_id').y)
            for bench, src in extra.items():
                for lv, g in b[b.benchmark == bench].groupby('level_id'):
                    self.second.setdefault((src, lv), g[g['mod'] == ka].set_index('stay_id').score)
            e = s_all[s_all.clf.isin([clf, ANSWER_CLF]) & (s_all.track == 'model') & (s_all.arm == 'reference')]   # + the answer
            for (lv, r), g in e.groupby(['level_id', 'readout']):
                self.early[(m, lv, r)] = g.set_index('stay_id').score
        self.levels = sorted(self.y)
        self.folds = {lv: tier_folds(cfg, modset, lv) for lv in self.levels}
        self.extra = sorted(set(extra.values()))


def _auroc(y, v, i=None):
    return roc_auc_score(y if i is None else y[i], v if i is None else v[i])


def table(cfg, modset: str, models=None, first_from: Optional[str] = None, standalone: bool = False,
          readouts=None, n_boot: int = 300, seed: int = 0, sc: Optional[Scores] = None,
          margin: float = -0.01, clf: Optional[str] = None) -> pd.DataFrame:
    """One row per (tier, model, readout, second-modality source): AUROCs of early fusion, late fusion, the
    first-only and second-only scores, and late - early with its bootstrap 95% interval, non-inferior when its lower
    end is above `margin`. first_from: one model's first-only score for every model (default: each model's own).
    readouts: names to keep (default: every post-fusion readout). clf: the classifier the scores were read with
    (default: common.clf_of('answer'))."""
    sc = sc or Scores(cfg, modset, models, clf=clf, standalone=standalone, readouts=readouts)
    rows = []
    for k, lv in enumerate(sc.levels):
        here = [m for m in sc.models if (m, lv) in sc.second]
        sources = here + [x for x in sc.extra if (x, lv) in sc.second]
        st = sorted(set.intersection(*[set(sc.second[(s, lv)].index) for s in sources]))
        y = sc.y[lv].loc[st].to_numpy()
        folds = sc.folds[lv].reindex(st).to_numpy()
        rng = np.random.default_rng([seed, k])            # one draw per tier, shared by every comparison (paired)
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        idx = [np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(n_boot)]
        sec = {s: sc.second[(s, lv)].loc[st].to_numpy() for s in sources}
        for m in here:
            nm = first_from or m
            if (nm, lv) not in sc.first:
                continue
            fst = sc.first[(nm, lv)].loc[st].to_numpy()
            weighted = {s: stacked(y, folds, np.column_stack([fst, sec[s]])) for s in sources}
            boot_auc = lambda v: np.array([_auroc(y, v, i) for i in idx])
            b_first = boot_auc(fst)
            for (mm, l, r), ev in sc.early.items():
                if mm != m or l != lv or (readouts and r not in readouts):
                    continue
                ev = ev.loc[st].to_numpy()
                a_early = _auroc(y, ev)
                b_early = np.array([_auroc(y, ev, i) for i in idx])
                ci = lambda b: tuple(np.percentile(b - b_early, [2.5, 97.5]))
                d_first = ci(b_first)
                for s in (sources if sc.late == PREFUSION else [m]):   # 'own': the model's own sources only
                    late = (sec[s] + fst) / 2
                    lo, hi = ci(boot_auc(late))
                    a_late = _auroc(y, late)
                    wl, _, w = weighted[s]
                    w_lo, w_hi = ci(boot_auc(wl))
                    s_lo, s_hi = ci(boot_auc(sec[s]))
                    rows.append(dict(modset=modset, level_id=lv, model=m, readout=r, first=sc.mods[0],
                                     second=sc.mods[1], second_source=s, native=(s == m), standalone=s in sc.extra,
                                     first_from=nm, n=len(st),
                                     died=int(y.sum()), auroc_early=a_early, auroc_late=a_late,
                                     auroc_first_only=_auroc(y, fst), auroc_second_only=_auroc(y, sec[s]),
                                     diff=a_late - a_early, diff_lo=lo, diff_hi=hi,
                                     noninferior=bool(lo > margin), superior=bool(lo > 0), inferior=bool(hi < 0),
                                     auroc_late_weighted=_auroc(y, wl), first_weight=w[0], second_weight=w[1],
                                     first_share=weight_share(w),
                                     diff_weighted=_auroc(y, wl) - a_early, diff_weighted_lo=w_lo, diff_weighted_hi=w_hi,
                                     diff_first=_auroc(y, fst) - a_early, diff_first_lo=d_first[0],
                                     diff_first_hi=d_first[1], diff_second=_auroc(y, sec[s]) - a_early,
                                     diff_second_lo=s_lo, diff_second_hi=s_hi))
    return pd.DataFrame(rows)


def summary(t: pd.DataFrame) -> pd.DataFrame:
    """Per set x tier x (native / swapped): how often late fusion is non-inferior, better, or worse."""
    kind = np.where(t.native, 'native', np.where(t.standalone, 'standalone', 'swapped'))
    g = t.assign(kind=kind).groupby(['modset', 'level_id', 'kind'])
    return pd.DataFrame({'comparisons': g.size(), 'median_early': g.auroc_early.median(),
                         'median_late': g.auroc_late.median(), 'median_diff': g['diff'].median(),
                         'noninferior': g.noninferior.mean(), 'superior': g.superior.mean(),
                         'inferior': g.inferior.mean()}).reset_index()


def levels_chart(t: pd.DataFrame):
    """Per set and tier: early fusion, native late fusion and swapped late fusion, one dot per model (x readout)."""
    sets = [s for s in SET_LABEL if s in set(t.modset)] + sorted(set(t.modset) - set(SET_LABEL))
    fig, axes = plt.subplots(1, len(sets), figsize=(6.5 * len(sets), 4.6), squeeze=False)
    for ax, ms in zip(axes[0], sets):
        d = t[t.modset == ms]
        levels = sorted(d.level_id.unique())
        for i, lv in enumerate(levels):
            g = d[d.level_id == lv]
            groups = [(g.drop_duplicates(['model', 'readout']).auroc_early, 'early'),
                      (g[g.native].drop_duplicates(['model', 'first_from']).auroc_late, 'native'),
                      (g[~g.native].drop_duplicates(['model', 'first_from', 'second_source']).auroc_late, 'swap')]
            for j, (v, k) in enumerate(groups):
                if not len(v):
                    continue
                x, c = i * 4 + j, COLOURS[k]
                ax.boxplot([v], positions=[x], widths=0.6, patch_artist=True, showfliers=False,
                           boxprops=dict(facecolor=c + '55', edgecolor=c), medianprops=dict(color=c, lw=2.5),
                           whiskerprops=dict(color=c), capprops=dict(color=c))
                ax.scatter(x + np.random.default_rng(j).uniform(-.15, .15, len(v)), v, s=14, color=c, zorder=3)
        ax.set_xticks([i * 4 + 1 for i in range(len(levels))])
        ax.set_xticklabels(levels)
        ax.axhline(.5, ls=':', c='grey')
        ax.set_ylabel('AUROC')
        ax.grid(axis='y', alpha=.3)
        style(ax, SET_LABEL.get(ms, ms))
    handles = [plt.Rectangle((0, 0), 1, 1, fc=COLOURS[k] + '55', ec=COLOURS[k]) for k in ('early', 'native', 'swap')]
    n = mod_name(t['first'].iloc[0])
    fig.legend(handles, ['early fusion (probe on the model reading both)', f'late fusion: own encoder + {n}',
                         f'late fusion: another encoder + {n}'], loc='upper center', ncol=3, frameon=False)
    fig.text(.5, .01, f'Same stays, folds and probe design throughout. Late fusion = mean log-odds of a probe on the '
                      f'encoder and a {n} probe. Encoders not trained on MIMIC.', ha='center', fontsize=8, color='grey')
    fig.tight_layout(rect=(0, .04, 1, .92))
    return fig


def _one_readout(t: pd.DataFrame) -> pd.DataFrame:
    """One readout per model (the first in STATES order) for the per-model figures."""
    pref = [r for st in STATES.values() for r in st]
    rank = t.readout.map(lambda r: pref.index(r) if r in pref else len(pref))
    keep = t.assign(_r=rank).groupby(['modset', 'model'])._r.transform('min') == rank
    return t[keep]


def _rows(t: pd.DataFrame) -> list:
    sets = [m for m in ORDER if m in set(t.modset)] + sorted(set(t.modset) - set(ORDER))
    out = []
    for ms in sets:
        have = set(t[t.modset == ms].model)
        out += [(ms, m) for m in ORDER.get(ms, []) if m in have] + [(ms, m) for m in sorted(have - set(ORDER.get(ms, [])))]
    return out


FIG1_DIFFS = (('diff', 'native', 'o'), ('diff_weighted', 'weighted', 's'), ('diff_first', 'first', '^'),
              ('diff_second', 'second', 'v'))


def _fig1_bars(t: pd.DataFrame) -> tuple:
    """(column, colour key, legend text) of the Figure 1 bars, named after the set's modalities."""
    n, s = mod_name(t['first'].iloc[0]), ' / '.join(dict.fromkeys(mod_name(m) for m in t['second']))
    return (('auroc_early', 'early', f'early fusion: the model reads {n} + {s}'),
            ('auroc_late', 'native', f'late fusion, equal weights: ({s}-only + {n}-only) / 2'),
            ('auroc_late_weighted', 'weighted', 'late fusion, weighted'),
            ('auroc_first_only', 'first', f'{n} only (probe on the {n}-only input)'),
            ('auroc_second_only', 'second', f'{s} only (probe on the {s}-only input)'))


def fig1(t: pd.DataFrame, level: str = 'L3', suffix: str = '', margin: float = -0.01):
    """Figure 1: per model, AUROC of early fusion, of late fusion with its OWN encoder (equal-weight and
    weighted), and of the first-only and second-only probes (left); each one's AUROC minus early fusion's
    with its 95% paired stay-bootstrap interval (right)."""
    nat = _one_readout(t[(t.level_id == level) & t.native])
    rows = _rows(nat)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 7), gridspec_kw=dict(width_ratios=[1.45, 1]))
    sets = list(dict.fromkeys(ms for ms, _ in rows))
    gap = {ms: 0.6 * (len(sets) - 1 - i) for i, ms in enumerate(sets)}
    ys = [len(rows) - 1 - i + gap[ms] for i, (ms, _) in enumerate(rows)]
    bars = [b for b in _fig1_bars(nat) if b[0] in nat]
    w = .84 / len(bars)
    for i, ((ms, m), y) in enumerate(zip(rows, ys)):
        r = nat[(nat.modset == ms) & (nat.model == m)].iloc[0]
        for j, (col, key, _) in enumerate(bars):
            x = i - .42 + w * (j + .5)
            if key == 'weighted':                       # hatch in a darker green under the usual black outline
                a1.bar(x, r[col] - .5, w, bottom=.5, color=COLOURS[key], edgecolor=HATCH['colour'], lw=0,
                       hatch=HATCH['hatch'])
                a1.bar(x, r[col] - .5, w, bottom=.5, fill=False, edgecolor='k', lw=.5)
            else:
                a1.bar(x, r[col] - .5, w, bottom=.5, color=COLOURS[key], edgecolor='k', lw=.5)
        for j, (col, key, mk) in enumerate(d for d in FIG1_DIFFS if d[0] in r):
            yy = y + (1.5 - j) * .17
            eb = a2.errorbar(r[col], yy, xerr=[[r[col] - r[col + '_lo']], [r[col + '_hi'] - r[col]]], fmt=mk,
                             color=COLOURS[key], mec='k', ms=6.5, capsize=2.5, lw=1.2)
            if key == 'weighted':
                eb[2][0].set_linestyle('--')
    a1.set_xticks(range(len(rows)))
    a1.set_xticklabels([label(m) for _, m in rows], rotation=35, ha='right', fontsize=8.5)
    top = max(nat[c].max() for c, _, _ in bars)
    a1.set_ylim(.5, top + .05)
    a1.set_ylabel(f'AUROC ({level})')
    start = 0
    for ms in sets:
        n = sum(1 for s_, _ in rows if s_ == ms)
        a1.text(start + n / 2 - .5, a1.get_ylim()[1], SET_LABEL.get(ms, ms), ha='center', va='bottom', fontsize=9)
        if start:
            a1.axvline(start - .5, color='#cccccc', lw=1)
        start += n
    patch = lambda k: ((plt.Rectangle((0, 0), 1, 1, fc=COLOURS[k], ec=HATCH['colour'], lw=0, hatch=HATCH['hatch']),
                        plt.Rectangle((0, 0), 1, 1, fill=False, ec='k', lw=.5)) if k == 'weighted'
                       else plt.Rectangle((0, 0), 1, 1, fc=COLOURS[k], ec='k'))
    a1.legend([patch(k) for _, k, _ in bars], [txt for _, _, txt in bars],
              loc='upper center', bbox_to_anchor=(.5, -.36), ncol=2, fontsize=7.5, frameon=False)
    a2.set_yticks(ys)
    a2.set_yticklabels([label(m) for _, m in rows], fontsize=8.5)
    a2.axvline(0, color='k', lw=1)
    a2.axvline(margin, color='grey', ls='--', lw=1)
    a2.set_xlabel('AUROC − early fusion AUROC (95% interval)\n> 0: better than early fusion')
    a2.legend([plt.Line2D([], [], marker=mk, ls='--' if k == 'weighted' else '-', color=COLOURS[k], mec='k')
               for _, k, mk in FIG1_DIFFS],
              ['late, equal weights', 'late, weighted'] + [txt.split(' (')[0] for _, k, txt in bars
                                                            if k in ('first', 'second')], fontsize=7.5,
              loc='upper center', bbox_to_anchor=(.5, -.36), ncol=2, frameon=False)
    style(a1, 'a', pad=14, fontweight='bold')                  # titles are set in the paper
    style(a2, 'b', pad=14, fontweight='bold')
    fig.text(.01, .005, f'{level}{suffix}, logistic-regression probes, same stays and folds throughout. Weighted late fusion: '
                        f'logistic regression of the outcome on the two single-modality log-odds, cross-fitted on the folds. '
                        f'Grey dashed line: non-inferiority margin {margin}. Interval: paired, outcome-stratified stay bootstrap.',
             fontsize=7, color='grey')
    fig.tight_layout(rect=(0, .03, 1, 1))
    return fig


def fig1b(t: pd.DataFrame, level: str = 'L3', suffix: str = '', margin: float = -0.01):
    """Figure 1b: per model, AUROC of early fusion and of late fusion with EVERY model encoder of the set (own:
    hatched / diamond; the first-only score is always the model's own) (left), and every late - early (right)."""
    d = _one_readout(t[(t.level_id == level) & ~t.standalone])
    sets = [ms for ms in ORDER if ms in set(d.modset)] + sorted(set(d.modset) - set(ORDER))
    sizes = [d[d.modset == ms].model.nunique() for ms in sets]
    fig, axes = plt.subplots(len(sets), 2, figsize=(17, 2 + 1.6 * sum(sizes)), squeeze=False,
                             gridspec_kw=dict(width_ratios=[1.6, 1], height_ratios=sizes))
    for (a1, a2), ms in zip(axes, sets):
        g = d[d.modset == ms]
        models = [m for _, m in _rows(g)]
        off = sum(sizes[:sets.index(ms)])
        colour = {m: ENC_COLOURS[(off + j) % len(ENC_COLOURS)] for j, m in enumerate(models)}
        w = .8 / (len(models) + 1)
        for i, m in enumerate(models):
            gm = g[g.model == m]
            a1.bar(i - .4 + w / 2, gm.auroc_early.iloc[0] - .5, w, bottom=.5, color=COLOURS['early'], edgecolor='k', lw=.4)
            for j, e in enumerate(models):
                r = gm[gm.second_source == e]
                if not len(r):
                    continue
                r, own = r.iloc[0], e == m
                a1.bar(i - .4 + w / 2 + w * (j + 1), r.auroc_late - .5, w, bottom=.5, color=colour[e], edgecolor='k',
                       lw=1.6 if own else .4, hatch='//' if own else None)
                y = len(models) - 1 - i + (j - (len(models) - 1) / 2) * .14
                a2.errorbar(r['diff'], y, xerr=[[r['diff'] - r.diff_lo], [r.diff_hi - r['diff']]], fmt='D' if own else 'o',
                            color=colour[e], mec='k', ms=7 if own else 5, capsize=2, lw=1.6 if own else 1)
        a1.set_xticks(range(len(models)))
        a1.set_xticklabels([label(m) for m in models], fontsize=8.5, rotation=20, ha='right')
        a1.set_ylim(.5, g[['auroc_late', 'auroc_early']].max().max() + .02)
        a1.set_ylabel(f'AUROC ({level})')
        style(a1, f'{SET_LABEL.get(ms, ms)}: original model vs late fusion with each encoder', fontsize=10)
        a2.set_yticks(range(len(models)))
        a2.set_yticklabels([label(m) for m in models[::-1]], fontsize=8.5)
        a2.axvline(0, color='k', lw=1)
        a2.axvline(margin, color='grey', ls='--', lw=1)
        a2.set_xlabel('late − early fusion AUROC (95% interval)')
        style(a2, f'{SET_LABEL.get(ms, ms)}: difference per encoder', fontsize=10)
        h = [plt.Rectangle((0, 0), 1, 1, fc=COLOURS['early'], ec='k')] + [plt.Rectangle((0, 0), 1, 1, fc=colour[e], ec='k') for e in models]
        a1.legend(h, ['early fusion (original model)'] + [f'late fusion, encoder of {label(e)}' for e in models], fontsize=7,
                  frameon=False, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    fig.text(.01, .005, f"{level}{suffix}. Late fusion = mean log-odds of a probe on the chosen encoder and the model's own "
                        f"{mod_name(t['first'].iloc[0])} probe. Hatched / diamond: the model's own encoder. Dashed: non-inferiority margin {margin}.",
             fontsize=7, color='grey')
    fig.tight_layout(rect=(0, .02, 1, 1))
    return fig


def report(cfg, modsets: Iterable[str], out: str, first_from: Optional[str] = None, standalone: bool = False,
           readouts=None, n_boot: int = 300, level: str = 'L3', state: Optional[str] = None,
           models=None, margin: float = -0.01) -> pd.DataFrame:
    """Every set's table -> <out>/swap_<set>.{csv,parquet}, the summary -> swap_summary.csv, and the figures.
    state ('answer' / 'prompt' / 'output'): that state's readouts, read with its classifier (common.clf_of), only
    (unless `readouts` is given). models: per set, only these
    (default: the models of common.ORDER where the set has them; else every model with saved scores)."""
    readouts = readouts or (list(STATES[state]) if state else None)
    tabs = []
    for ms in modsets:
        have = models_with_scores(cfg, ms)
        use = [m for m in (models or ORDER.get(ms) or have) if m in have]
        t = table(cfg, ms, models=use, first_from=first_from, standalone=standalone, readouts=readouts, n_boot=n_boot,
                  margin=margin, clf=clf_of(state, cfg) if state else None)
        if not len(t):
            print(f'{ms}: no saved discordance scores with the {cfg.late_fusion} late fusion')
            continue
        fsio.write_csv(t, f'{out}/swap_{ms}.csv')
        fsio.write_parquet(t, f'{out}/swap_{ms}.parquet')
        tabs.append(t)
    if not tabs:
        return pd.DataFrame()
    t = pd.concat(tabs, ignore_index=True)
    fsio.write_csv(summary(t), f'{out}/swap_summary.csv')
    suffix = f', {state} state' if state else ''
    figs = [('swap_levels', levels_chart(t)), ('fig1_early_vs_late', fig1(t, level, suffix, margin))]
    if cfg.late_fusion == PREFUSION:                       # encoder swaps exist only for the prefusion late fusion
        figs.append(('fig1b_encoder_swap', fig1b(t, level, suffix, margin)))
    for name, fig in figs:
        print('saved', fsio.savefig(fig, f'{out}/{name}.png', dpi=170))
        plt.close(fig)
    return t
