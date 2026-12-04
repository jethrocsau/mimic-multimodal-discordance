"""Late fusion with swapped signal encoders against each model's native early fusion, from the saved per-stay scores
of the discordance analysis (discordance.analyse -> results/<model>/<set>/discordance_scores): no vectors are read and
no probe is refitted, so it only needs `mmd discordance` to have run (with the prefusion benchmark).

Every model of a set is analysed on one shared cohort with one fold partition per tier, so the cross-fitted,
Platt-calibrated log-odds its `prefusion` benchmark stored are comparable across models:

    signal score   S's 'without n' arm          the probe on encoder S's pre-fusion vector, signal-only input
    note score     M's 'without <signal>' arm   the probe on M's prompt state, note-only input
    late fusion    (signal score of S + note score of M) / 2      S = M: the native late fusion (prefusion benchmark)
    early fusion   M's model track, reference input               the probe on M's hidden state reading both

The note score is M's own by default (only the encoder changes), or one fixed model's (`note_from`). With
`standalone`, standalone encoders (analysis.encoders, `encoder:<name>` benchmarks) not trained on MIMIC are swapped
in too. Per (model, readout, encoder, tier): AUROCs and a paired, outcome-stratified stay bootstrap of late - early:
`noninferior` (lower bound > MARGIN) and `superior` (lower bound > 0).

    table(cfg, modset)   one row per comparison (and the signal-only / note-only AUROCs)
    fig1(t)              Figure 1: per model, early fusion vs late fusion with its own encoder, and late - early
    fig1b(t)             Figure 1b: the same with every encoder of the set swapped in (the note score stays the model's)
    report(cfg, modsets, out, state)   -> <out>/swap_<set>.{csv,parquet}, swap_summary.csv, swap_levels.png,
                         fig1_early_vs_late.png, fig1b_encoder_swap.png (`mmd swap`)
"""
from typing import Dict, Iterable, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .. import fsio
from ..models.base import all_models
from ..modsets import NOTE
from .common import ANSWER_CLF, LR, ORDER, SET_LABEL, STATES, label, scores_path, style
from .discordance import ENCODER, PREFUSION

MARGIN = -0.01
N_BOOT = 300
COLOURS = {'early': '#2a78d6', 'native': '#1baf7a', 'swap': '#eb6834'}
ENC_COLOURS = ['#7f7f7f', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#17becf']


def models_with_scores(cfg, modset: str) -> list:
    return sorted(m for m in all_models() if fsio.exists(scores_path(cfg, m, modset)))


def _signal_sources(standalone: bool) -> Dict[str, str]:
    """benchmark -> label of the signal sources to swap in besides the models' own encoders."""
    if not standalone:
        return {}
    from .encoders import ENCODERS
    return {ENCODER + k: e.label for k, e in ENCODERS.items() if not e.mimic_exposure}


class Scores:
    """One set's saved per-stay log-odds, per tier: signal scores per source, note scores and early fusion per model."""

    def __init__(self, cfg, modset: str, models: Optional[Iterable[str]] = None, clf: str = LR,
                 standalone: bool = False):
        self.modset, self.clf = modset, clf
        self.models = sorted(models or models_with_scores(cfg, modset))
        extra = _signal_sources(standalone)
        self.signal: Dict[tuple, pd.Series] = {}          # (source, tier) -> score by stay
        self.note: Dict[tuple, pd.Series] = {}            # (model, tier) -> score by stay
        self.early: Dict[tuple, pd.Series] = {}           # (model, tier, readout) -> score by stay
        self.y: Dict[str, pd.Series] = {}                 # tier -> outcome by stay
        for m in self.models:
            s_all = fsio.read_parquet(scores_path(cfg, m, modset))
            s = s_all[s_all.clf == clf]
            sig = [x for x in s['mod'].unique() if x and x != NOTE][0]
            b = s[(s.track != 'model') & (s.arm == 'without')]
            ro = sorted(b.readout.unique())[0]             # a benchmark's sources are the same for every readout
            b = b[b.readout == ro]
            for lv, g in b[b.benchmark == PREFUSION].groupby('level_id'):
                self.signal[(m, lv)] = g[g['mod'] == NOTE].set_index('stay_id').score
                self.note[(m, lv)] = g[g['mod'] == sig].set_index('stay_id').score
                self.y.setdefault(lv, g.drop_duplicates('stay_id').set_index('stay_id').y)
            for bench, label in extra.items():
                for lv, g in b[b.benchmark == bench].groupby('level_id'):
                    self.signal.setdefault((label, lv), g[g['mod'] == NOTE].set_index('stay_id').score)
            e = s_all[s_all.clf.isin([clf, ANSWER_CLF]) & (s_all.track == 'model') & (s_all.arm == 'reference')]   # + the answer
            for (lv, r), g in e.groupby(['level_id', 'readout']):
                self.early[(m, lv, r)] = g.set_index('stay_id').score
        self.levels = sorted(self.y)
        self.extra = sorted(set(extra.values()))


def _auroc(y, v, i=None):
    return roc_auc_score(y if i is None else y[i], v if i is None else v[i])


def table(cfg, modset: str, models=None, note_from: Optional[str] = None, standalone: bool = False,
          readouts=None, n_boot: int = N_BOOT, seed: int = 0, sc: Optional[Scores] = None) -> pd.DataFrame:
    """One row per (tier, model, readout, signal source): AUROCs of early fusion, late fusion, the signal-only and
    note-only scores, and late - early with its bootstrap 95% interval. note_from: one model's note score for every
    model (default: each model's own). readouts: names to keep (default: every post-fusion readout)."""
    sc = sc or Scores(cfg, modset, models, standalone=standalone)
    rows = []
    for k, lv in enumerate(sc.levels):
        here = [m for m in sc.models if (m, lv) in sc.signal]
        sources = here + [x for x in sc.extra if (x, lv) in sc.signal]
        st = sorted(set.intersection(*[set(sc.signal[(s, lv)].index) for s in sources]))
        y = sc.y[lv].loc[st].to_numpy()
        rng = np.random.default_rng([seed, k])            # one draw per tier, shared by every comparison (paired)
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        idx = [np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(n_boot)]
        sig = {s: sc.signal[(s, lv)].loc[st].to_numpy() for s in sources}
        for m in here:
            nm = note_from or m
            if (nm, lv) not in sc.note:
                continue
            note = sc.note[(nm, lv)].loc[st].to_numpy()
            for (mm, l, r), ev in sc.early.items():
                if mm != m or l != lv or (readouts and r not in readouts):
                    continue
                ev = ev.loc[st].to_numpy()
                a_early = _auroc(y, ev)
                b_early = np.array([_auroc(y, ev, i) for i in idx])
                for s in sources:
                    late = (sig[s] + note) / 2
                    d = np.array([_auroc(y, late, i) for i in idx]) - b_early
                    lo, hi = np.percentile(d, [2.5, 97.5])
                    a_late = _auroc(y, late)
                    rows.append(dict(modset=modset, level_id=lv, model=m, readout=r, signal_source=s,
                                     native=(s == m), standalone=s in sc.extra, note_from=nm, n=len(st),
                                     died=int(y.sum()), auroc_early=a_early, auroc_late=a_late,
                                     auroc_signal_only=_auroc(y, sig[s]), auroc_note_only=_auroc(y, note),
                                     diff=a_late - a_early, diff_lo=lo, diff_hi=hi,
                                     noninferior=bool(lo > MARGIN), superior=bool(lo > 0), inferior=bool(hi < 0)))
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
                      (g[g.native].drop_duplicates(['model', 'note_from']).auroc_late, 'native'),
                      (g[~g.native].drop_duplicates(['model', 'note_from', 'signal_source']).auroc_late, 'swap')]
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
    handles = [plt.Rectangle((0, 0), 1, 1, fc=COLOURS[k] + '55', ec=COLOURS[k]) for k in COLOURS]
    fig.legend(handles, ['early fusion (probe on the model reading both)', 'late fusion: own encoder + note',
                         "late fusion: another encoder + note"], loc='upper center', ncol=3, frameon=False)
    fig.text(.5, .01, 'Same stays, folds and probe design throughout. Late fusion = mean log-odds of a signal probe and '
                      'a note probe. Encoders not trained on MIMIC.', ha='center', fontsize=8, color='grey')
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


def fig1(t: pd.DataFrame, level: str = 'L3', note: str = ''):
    """Figure 1: per model, AUROC of early fusion and of late fusion with its OWN encoder (left), and late - early
    with its 95% paired stay-bootstrap interval (right)."""
    nat = _one_readout(t[(t.level_id == level) & t.native])
    rows = _rows(nat)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw=dict(width_ratios=[1.25, 1]))
    sets = list(dict.fromkeys(ms for ms, _ in rows))
    gap = {ms: 0.5 * (len(sets) - 1 - i) for i, ms in enumerate(sets)}
    ys = [len(rows) - 1 - i + gap[ms] for i, (ms, _) in enumerate(rows)]
    for i, ((ms, m), y) in enumerate(zip(rows, ys)):
        r = nat[(nat.modset == ms) & (nat.model == m)].iloc[0]
        a1.bar(i - .2, r.auroc_early - .5, .38, bottom=.5, color=COLOURS['early'], edgecolor='k', lw=.5)
        a1.bar(i + .2, r.auroc_late - .5, .38, bottom=.5, color=COLOURS['native'], edgecolor='k', lw=.5)
        a2.errorbar(r['diff'], y, xerr=[[r['diff'] - r.diff_lo], [r.diff_hi - r['diff']]], fmt='o',
                    color=COLOURS['native'], mec='k', ms=8, capsize=3)
    a1.set_xticks(range(len(rows)))
    a1.set_xticklabels([label(m) for _, m in rows], rotation=35, ha='right', fontsize=8.5)
    a1.set_ylim(.5, max(nat.auroc_late.max(), nat.auroc_early.max()) + .03)
    a1.set_ylabel(f'AUROC ({level})')
    start = 0
    for ms in sets:
        n = sum(1 for s_, _ in rows if s_ == ms)
        a1.text(start + n / 2 - .5, a1.get_ylim()[1], SET_LABEL.get(ms, ms), ha='center', va='bottom', fontsize=9)
        if start:
            a1.axvline(start - .5, color='#cccccc', lw=1)
        start += n
    a1.legend([plt.Rectangle((0, 0), 1, 1, fc=COLOURS['early'], ec='k'), plt.Rectangle((0, 0), 1, 1, fc=COLOURS['native'], ec='k')],
              ['early fusion: the model reads note + signal', 'late fusion: own encoder + own note score'],
              loc='upper right', fontsize=8, frameon=False)
    a2.set_yticks(ys)
    a2.set_yticklabels([label(m) for _, m in rows], fontsize=8.5)
    a2.axvline(0, color='k', lw=1)
    a2.axvline(MARGIN, color='grey', ls='--', lw=1)
    a2.set_xlabel('late − early fusion AUROC (95% interval)\n> 0: late fusion better')
    style(a1, 'AUROC: early vs late fusion', pad=14)
    style(a2, 'Difference', pad=14)
    fig.text(.01, .005, f'{level}{note}, logistic-regression probes, same stays and folds for both. Dashed: non-inferiority '
                        f'margin {MARGIN}. Interval: paired, outcome-stratified stay bootstrap.', fontsize=7, color='grey')
    fig.tight_layout(rect=(0, .03, 1, 1))
    return fig


def fig1b(t: pd.DataFrame, level: str = 'L3', note: str = ''):
    """Figure 1b: per model, AUROC of early fusion and of late fusion with EVERY model encoder of the set (own:
    hatched / diamond; the note score is always the model's own) (left), and every late - early (right)."""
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
                r = gm[gm.signal_source == e]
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
        a2.axvline(MARGIN, color='grey', ls='--', lw=1)
        a2.set_xlabel('late − early fusion AUROC (95% interval)')
        style(a2, f'{SET_LABEL.get(ms, ms)}: difference per encoder', fontsize=10)
        h = [plt.Rectangle((0, 0), 1, 1, fc=COLOURS['early'], ec='k')] + [plt.Rectangle((0, 0), 1, 1, fc=colour[e], ec='k') for e in models]
        a1.legend(h, ['early fusion (original model)'] + [f'late fusion, encoder of {label(e)}' for e in models], fontsize=7,
                  frameon=False, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    fig.text(.01, .005, f"{level}{note}. Late fusion = mean log-odds of a signal probe on the chosen encoder and the model's own "
                        f"note probe. Hatched / diamond: the model's own encoder. Dashed: non-inferiority margin {MARGIN}.",
             fontsize=7, color='grey')
    fig.tight_layout(rect=(0, .02, 1, 1))
    return fig


def report(cfg, modsets: Iterable[str], out: str, note_from: Optional[str] = None, standalone: bool = False,
           readouts=None, n_boot: int = N_BOOT, level: str = 'L3', state: Optional[str] = None,
           models=None) -> pd.DataFrame:
    """Every set's table -> <out>/swap_<set>.{csv,parquet}, the summary -> swap_summary.csv, and the figures.
    state ('answer' / 'prompt'): that state's readouts only (unless `readouts` is given). models: per set, only these
    (default: the paper's models, common.ORDER, where the set has them; else every model with saved scores)."""
    readouts = readouts or (list(STATES[state]) if state else None)
    tabs = []
    for ms in modsets:
        have = models_with_scores(cfg, ms)
        use = [m for m in (models or ORDER.get(ms) or have) if m in have]
        t = table(cfg, ms, models=use, note_from=note_from, standalone=standalone, readouts=readouts, n_boot=n_boot)
        if not len(t):
            print(f'{ms}: no saved discordance scores with the prefusion benchmark')
            continue
        fsio.write_csv(t, f'{out}/swap_{ms}.csv')
        fsio.write_parquet(t, f'{out}/swap_{ms}.parquet')
        tabs.append(t)
    if not tabs:
        return pd.DataFrame()
    t = pd.concat(tabs, ignore_index=True)
    fsio.write_csv(summary(t), f'{out}/swap_summary.csv')
    note = f', {state} state' if state else ''
    for name, fig in (('swap_levels', levels_chart(t)), ('fig1_early_vs_late', fig1(t, level, note)),
                      ('fig1b_encoder_swap', fig1b(t, level, note))):
        print('saved', fsio.savefig(fig, f'{out}/{name}.png', dpi=170))
        plt.close(fig)
    return t
