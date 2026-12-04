"""Fusion and discordance across the zoo, from the discordance tables only (discordance.analyse ->
results/zoo/discordance{,_model}): one cohort, one probe design, real donors.

Terms (every model x tier; probes are Readout.estimator, logistic regression):

    best single modality            the highest AUROC of the model's own single-modality probes: its encoder, its
                                    signal-only and note-only states (standalone encoders excluded)
    early fusion                    the model reads signal + note; the probe on its prompt state (auroc_reference)
    late fusion (LLM)               the own benchmark: average log-odds of the probes on the model's signal-only and
                                    note-only prompt states
    late fusion (encoder + note)    the prefusion benchmark: average log-odds of the probes on the signal encoder's
                                    output (before the LLM) and on the note-only prompt state
    discordance sensitivity (DS)    (AUROC − AUROC with modality m from an opposite-outcome donor) / (AUROC − 0.5):
                                    0 = a conflicting m changes nothing, 1 = back to chance, 2 = the outcome flips
    expected DS                     the same for late fusion (encoder + note): what the evidence before fusion warrants
    ΔAUROC                          early fusion − late fusion (encoder + note)

Figures (report -> <out>/fusion_*.{csv,png}, `mmd fusion`):

    fusion_levels      which fusion level works: AUROC per tier, one box per fusion level (across models)
    fusion_excess      how the models handle conflict (every tier): the note's excess DS (vs late fusion (encoder +
                       note)) per set, one box per stage (prompt state, answer state, answer), and the AUROC lost by
                       fusing (early − late fusion (encoder + note)) against it, one least-squares line

Tables: fusion_levels, fusion_ds, fusion_value (ΔAUROC with every discordance measure per model x tier) and
fusion_stats (least-squares fits: early against each late fusion; ΔAUROC against each measure).
A readout is reliable where capture >= MIN_CAPTURE and the benchmark is valid; others are drawn faded.
"""
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import spearmanr

from .. import fsio
from ..modsets import NOTE
from .discordance import BENCHMARK_CLF, ENCODER, FULL_DOSE, OWN, PREFUSION

INK, SUB, MUTED, GRID, SURF = '#0b0b0b', '#52514e', '#8a8984', '#e4e3df', '#fcfcfb'
EARLY, LATE_LLM, LATE_ENC, BEST = ('early fusion', 'late fusion (LLM)', 'late fusion (encoder + note)',
                                   'best single modality')
LEVEL_COLOURS = {BEST: '#b5b4ae', EARLY: '#2a78d6', LATE_LLM: '#eb6834', LATE_ENC: '#1baf7a'}
EXTRA_COLOURS = ['#7d5fd3', '#eda100', '#e87ba4', '#008300', '#52514e', '#00a3c4', '#b5651d', '#8c564b']


def late_label(benchmark: str) -> str:
    """The display name of a benchmark's late fusion: own, prefusion, or a standalone encoder + note."""
    if benchmark.startswith(ENCODER):
        from .encoders import get
        return f'late fusion ({get(benchmark[len(ENCODER):]).label} + note)'
    return {OWN: LATE_LLM, PREFUSION: LATE_ENC}[benchmark]


def level_colours(columns) -> dict:
    """The fixed fusion levels, then one colour per standalone-encoder late fusion present in `columns`."""
    extra = sorted(c for c in columns if c.startswith('late fusion (') and c not in LEVEL_COLOURS)
    return {**LEVEL_COLOURS, **{c: EXTRA_COLOURS[i % len(EXTRA_COLOURS)] for i, c in enumerate(extra)}}
STAGES = ('prompt state', 'answer state', 'answer')
STAGE_COLOURS = {'prompt state': '#2a78d6', 'answer state': '#1baf7a', 'answer': '#eb6834'}
EXCESS_RANGE = (-2.0, 2.0)                 # drawn range; values beyond it sit on the edge as triangles


def set_label(modset: str) -> str:
    """'ecg_notes' -> 'ECG + notes'."""
    head, *rest = modset.split('_')
    return ' + '.join([head.upper(), *rest])


def model_label(model: str) -> str:
    return model.replace('opentslm-', '').replace('-11b', '')


def stage_of(readout: str) -> Optional[str]:
    """The prompt state, the answer state (mean over the answer tokens), the answer itself; None otherwise."""
    if readout == 'answer':
        return 'answer'
    if readout.startswith('prompt'):
        return 'prompt state'
    if readout.startswith('answer mean state'):
        return 'answer state'
    return None


def _frames(t: pd.DataFrame) -> pd.DataFrame:
    """The stage readouts (logistic regression; the answer has no classifier) at full dose, with stage, role (signal
    | note) and set label."""
    t = t.assign(stage=t.readout.map(stage_of))
    t = t[t.stage.notna() & ((t.readout == 'answer') | t.clf.str.startswith(BENCHMARK_CLF)) & (t.dose == FULL_DOSE)]
    t = t.assign(pair=t.modset.map(set_label))
    return t.assign(role=np.where(t['mod'] == NOTE, 'note', 'signal')) if 'mod' in t else t


def _reliable(per_model: pd.DataFrame, benchmark: str = PREFUSION) -> pd.DataFrame:
    m = _frames(per_model)
    m = m[m.benchmark == benchmark]
    return m.assign(reliable=~m.low_capture & m.benchmark_valid)[['modset', 'model', 'level_id', 'stage', 'reliable']]


# ── tables ───────────────────────────────────────────────────────────────────
def fusion_table(per_mod: pd.DataFrame) -> pd.DataFrame:
    """Per model x set x level: AUROC of the best single modality, early fusion and both late fusions."""
    t = _frames(per_mod)
    t = t[t.stage == 'prompt state']
    key = ['pair', 'modset', 'model', 'level_id']
    early = t.groupby(key).auroc_reference.first().rename(EARLY)
    late = t.pivot_table(index=key, columns='benchmark', values='expected_auroc_reference', aggfunc='first')
    single = t.pivot_table(index=key, columns=['benchmark', 'role'], values='expected_auroc_only', aggfunc='first')
    single.columns = [f'{b} {r} only' for b, r in single.columns]
    out = pd.concat([early, late.rename(columns=late_label), single], axis=1)
    # each model's own inputs only (its encoder, its signal-only and note-only states): a standalone encoder is a
    # different model, reported as its own late fusion
    out[BEST] = out[[c for c in out if c.endswith(' only') and c.split(' ')[0] in (OWN, PREFUSION)]].max(axis=1)
    return out.reset_index()


def ds_table(per_mod: pd.DataFrame, per_model: pd.DataFrame) -> pd.DataFrame:
    """Per model x set x level x stage x modality: DS, its expected value (late fusion (encoder + note)), the excess,
    and whether the readout is reliable."""
    t = _frames(per_mod)
    t = t[t.benchmark == PREFUSION][['pair', 'modset', 'model', 'level_id', 'stage', 'role', 'auroc_reference',
                                     'discordance_sensitivity', 'expected_discordance_sensitivity',
                                     'excess_discordance_sensitivity']]
    t = t.rename(columns={'auroc_reference': 'auroc'})
    return t.merge(_reliable(per_model), on=['modset', 'model', 'level_id', 'stage'], how='left')



def value_table(ds: pd.DataFrame, fusion: pd.DataFrame, per_mod: pd.DataFrame) -> pd.DataFrame:
    """Per model x set x level (prompt state): ΔAUROC and every discordance measure of the signal and the note: DS,
    excess DS against each late fusion."""
    t = _frames(per_mod)
    t = t[t.stage == 'prompt state']
    key = ['modset', 'model', 'level_id']
    xs = t.pivot_table(index=key, columns=['benchmark', 'role'], values='excess_discordance_sensitivity',
                       aggfunc='first')
    xs.columns = [f'excess DS vs {late_label(b)}, {r}' for b, r in xs.columns]
    p = ds[ds.stage == 'prompt state']
    d = p.pivot_table(index=key, columns='role', values='discordance_sensitivity', aggfunc='first')
    d.columns = [f'DS, {r}' for r in d.columns]
    rel = p.drop_duplicates(key).set_index(key).reliable
    f = fusion.assign(dAUROC=fusion[EARLY] - fusion[LATE_ENC]).set_index(key)[['pair', 'dAUROC']]
    return pd.concat([d, xs], axis=1).join(rel).join(f).reset_index()


def fit(x, y) -> dict:
    """Least squares y = intercept + slope x, R², Spearman ρ."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3:
        return dict(n=len(x), slope=np.nan, intercept=np.nan, r2=np.nan, rho=np.nan, p=np.nan)
    slope, intercept = np.polyfit(x, y, 1)
    rho, p = spearmanr(x, y)
    return dict(n=len(x), slope=slope, intercept=intercept, r2=np.corrcoef(x, y)[0, 1] ** 2, rho=rho, p=p)


def stats_table(fusion: pd.DataFrame, value: pd.DataFrame) -> pd.DataFrame:
    """Least-squares fits: early fusion on each late fusion (per set; all tiers and L3; mean gap = early − late), and
    ΔAUROC on each discordance measure (reliable frames)."""
    rows = []
    for pair, g in fusion.groupby('pair'):
        for level, h in (('all', g), ('L3', g[g.level_id == 'L3'])):
            for late in [c for c in level_colours(fusion.columns) if c.startswith('late fusion') and h[c].notna().any()]:
                rows.append(dict(fit='early fusion ~ ' + late, pair=pair, level=level,
                                 mean_gap=float((h[EARLY] - h[late]).mean()), **fit(h[late], h[EARLY])))
    v = value[value.reliable.fillna(False).astype(bool)]
    for col in [c for c in value if c.startswith(('DS,', 'excess DS'))]:
        rows.append(dict(fit='dAUROC ~ ' + col, pair='all', level='all', **fit(v[col], v.dAUROC)))
    return pd.DataFrame(rows)


# ── charts ───────────────────────────────────────────────────────────────────
def _style(ax, title):
    ax.set_title(title, fontsize=10, color=INK, loc='left')
    ax.tick_params(labelsize=8, colors=SUB, length=0)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.set_axisbelow(True)


def _box(ax, x, v, colour, width, rng):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return
    ax.boxplot(v, positions=[x], widths=width, patch_artist=True, showfliers=False, whis=(0, 100),
               boxprops=dict(facecolor=colour, edgecolor=colour, alpha=0.35, lw=1.2),
               medianprops=dict(color=colour, lw=2.5), whiskerprops=dict(color=colour, lw=1.2),
               capprops=dict(color=colour, lw=1.2), zorder=2)
    ax.scatter(x + rng.uniform(-0.035, 0.035, len(v)), v, s=16, color=colour, edgecolors=SURF, lw=0.6, zorder=3)


def fusion_chart(fusion: pd.DataFrame):
    """Which fusion level works: AUROC per tier, one box per fusion level (across models)."""
    pairs, levels = sorted(fusion.pair.unique()), sorted(fusion.level_id.unique())
    fig, axes = plt.subplots(1, len(pairs), figsize=(5.6 * len(pairs), 4.8), facecolor=SURF, sharey=True,
                             squeeze=False)
    colours = LEVEL_COLOURS
    rng = np.random.default_rng(0)
    for ax, pair in zip(axes[0], pairs):
        t = fusion[fusion.pair == pair]
        here = {c: v for c, v in colours.items() if t[c].notna().any()}
        k = len(here)
        width = 0.8 / k - 0.04
        for i, lv in enumerate(levels):
            for j, (col, colour) in enumerate(here.items()):
                _box(ax, i + (j - (k - 1) / 2) * (width + 0.04), t.loc[t.level_id == lv, col], colour, width, rng)
        for b in np.arange(0.5, len(levels) - 0.5):
            ax.axvline(b, color=GRID, lw=0.8)
        ax.axhline(0.5, color=MUTED, lw=1, ls=':', zorder=1)
        ax.set_xticks(range(len(levels)))
        ax.set_xticklabels(levels, fontsize=9, color=SUB)
        ax.set_xlim(-0.5, len(levels) - 0.5)
        ax.grid(axis='y', color=GRID, lw=0.6)
        _style(ax, pair)
    axes[0, 0].set_ylabel('AUROC', fontsize=9, color=SUB)
    fig.legend(handles=[Patch(facecolor=c, edgecolor=c, alpha=0.7, label=l) for l, c in colours.items()],
               loc='upper center', ncol=min(len(colours), 4), frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.86 if len(colours) <= 4 else 0.8, bottom=0.08, wspace=0.05)
    return fig


NOTE_XS = 'excess DS vs late fusion (encoder + note), note'
SET_COLOURS = {'CXR + notes': '#7d5fd3', 'ECG + notes': '#eda100'}


def _excess_dot(ax, xs, other, colour, reliable, s=40, xs_on_x=True):
    """One readout's excess DS `xs` (on the x axis, or on y), filled if reliable, hollow if not; beyond EXCESS_RANGE
    as a triangle on the edge."""
    lo, hi = EXCESS_RANGE
    marker = 'o' if lo <= xs <= hi else ('>' if xs > hi else '<') if xs_on_x else ('^' if xs > hi else 'v')
    xy = (np.clip(xs, lo, hi), other) if xs_on_x else (other, np.clip(xs, lo, hi))
    ax.scatter(*xy, s=s, marker=marker, facecolors=colour if reliable else SURF, edgecolors=colour, linewidths=1.3,
               zorder=3)


def excess_chart(ds: pd.DataFrame, value: pd.DataFrame):
    """How the models handle conflict, from the note's excess discordance sensitivity (against late fusion (encoder +
    note); the signal's is its mirror image), every tier:
      left panels  direction and where it enters: per set, one box per stage (prompt state, answer state, answer);
                   > 0 = a conflicting note sways the model more than the evidence before fusion warrants
      right panel  its cost: AUROC lost by fusing (early fusion − late fusion (encoder + note)) against it, prompt
                   state, one dot per model x tier, one least-squares line
    Boxes and the line use the reliable readouts; unreliable ones are drawn hollow."""
    t = ds[(ds.role == 'note') & ds.excess_discordance_sensitivity.notna()]
    pairs = sorted(t.pair.unique())
    stages = [s for s in STAGES if s in set(t.stage)]
    lo, hi = EXCESS_RANGE
    fig, axes = plt.subplots(1, len(pairs) + 1, figsize=(4.0 * len(pairs) + 5.0, 4.6), facecolor=SURF,
                             gridspec_kw=dict(width_ratios=[1] * len(pairs) + [1.35]))
    rng = np.random.default_rng(0)
    for i, (ax, pair) in enumerate(zip(axes, pairs)):
        g = t[t.pair == pair]
        ax.axhline(0, color=MUTED, lw=1, zorder=1)
        for j, stage in enumerate(stages):
            h = g[g.stage == stage]
            ok = h.reliable.fillna(False).astype(bool)
            v = h.excess_discordance_sensitivity[ok].clip(lo, hi)
            colour = STAGE_COLOURS[stage]
            ax.boxplot(v, positions=[j], widths=0.5, patch_artist=True, showfliers=False, whis=(0, 100),
                       boxprops=dict(facecolor=colour, edgecolor=colour, alpha=0.3, lw=1.2),
                       medianprops=dict(color=colour, lw=2.5), whiskerprops=dict(color=colour, lw=1.2),
                       capprops=dict(color=colour, lw=1.2), zorder=2)
            for x, r in zip(h.excess_discordance_sensitivity, ok):
                _excess_dot(ax, x, j + rng.uniform(-0.12, 0.12), colour, r, s=22, xs_on_x=False)
            ax.text(j, hi + 0.12, f'median {v.median():+.2f}', ha='center', va='bottom', fontsize=7.5, color=SUB)
        ax.set_xticks(range(len(stages)))
        ax.set_xticklabels(stages, fontsize=8.5, color=SUB)
        ax.set_ylim(lo - 0.15, hi + 0.45)
        ax.grid(axis='y', color=GRID, lw=0.6)
        _style(ax, f'{pair}: does the note sway it too much?')
        ax.title.set_fontsize(9.5)
        ax.set_ylabel('excess discordance sensitivity of the note' if i == 0 else '', fontsize=9, color=SUB)

    ax = axes[-1]
    v = value.dropna(subset=[NOTE_XS, 'dAUROC'])
    ok = v.reliable.fillna(False).astype(bool)
    ax.axhline(0, color=MUTED, lw=1, zorder=1)
    ax.axvline(0, color=MUTED, lw=1, zorder=1)
    for x, y, pair, r in zip(v[NOTE_XS], v.dAUROC, v.pair, ok):
        _excess_dot(ax, x, y, SET_COLOURS.get(pair, INK), r, s=46)
    f = fit(v.loc[ok, NOTE_XS], v.loc[ok, 'dAUROC'])
    xx = np.array([v.loc[ok, NOTE_XS].min(), v.loc[ok, NOTE_XS].max()])
    ax.plot(xx, f['intercept'] + f['slope'] * xx, color=INK, lw=1.5, zorder=2)
    ax.text(0.98, 0.97, f"slope {f['slope']:+.3f} AUROC per unit\nR² {f['r2']:.2f}, n {f['n']}, p {f['p']:.3f}",
            transform=ax.transAxes, ha='right', va='top', fontsize=8, color=SUB)
    ax.set_xlim(lo - 0.15, hi + 0.15)
    ax.grid(color=GRID, lw=0.6)
    ax.set_xlabel('excess discordance sensitivity of the note (prompt state)', fontsize=9, color=SUB)
    ax.set_ylabel('AUROC: early fusion − late fusion (encoder + note)', fontsize=9, color=SUB)
    _style(ax, 'Does it cost AUROC?')
    ax.title.set_fontsize(9.5)
    h = [Line2D([], [], ls='', marker='o', ms=7, mfc=c, mec=c, label=f'{p} (right panel)')
         for p, c in SET_COLOURS.items() if p in set(v.pair)]
    h.append(Line2D([], [], ls='', marker='o', ms=7, mfc=SURF, mec=MUTED, mew=1.3,
                    label='unreliable readout (left out of the boxes and the line)'))
    fig.legend(handles=h, loc='upper center', ncol=len(h), frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.5, 0.005, 'Every tier (L1-L3). Excess DS > 0: a conflicting note sways the model more than the evidence '
             'before fusion warrants. Triangles: beyond the drawn range.', ha='center', va='bottom', fontsize=7.5,
             color=MUTED)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.17, wspace=0.28)
    return fig



TIER_COLOURS = {'L1': '#9ec5f0', 'L2': '#4f95e0', 'L3': '#1b4f9c'}


def encoders_chart(fusion: pd.DataFrame):
    """Where to read the signal: per set, one row per fusion (early fusion, then a late fusion with the note for each
    signal source: the model's LLM, the model's own encoder, each standalone encoder), x = AUROC (median across
    models), one dot per tier. * = the encoder was trained on MIMIC images."""
    from .encoders import ENCODERS
    exposed = {f'late fusion ({e.label} + note)' for e in ENCODERS.values() if e.mimic_exposure}
    cols = [EARLY] + [c for c in level_colours(fusion.columns) if c.startswith('late fusion')]
    t = fusion.groupby(['pair', 'level_id'])[cols].median().reset_index().melt(
        id_vars=['pair', 'level_id'], var_name='fusion', value_name='auroc').dropna(subset=['auroc'])
    pairs = sorted(t.pair.unique())
    top = t.level_id.max()
    order = {p: t[(t.pair == p) & (t.level_id == top) & (t.fusion != EARLY)].sort_values('auroc').fusion.tolist() + [EARLY]
             for p in pairs}

    def name(c):
        if c == EARLY:
            return 'early fusion: each model reads both'
        if c == LATE_LLM:
            return "late: each model's LLM, signal only"
        if c == LATE_ENC:
            return "late: each model's own encoder"
        return f"late: {c[len('late fusion ('):-len(' + note)')]}" + (' *' if c in exposed else '')

    fig, axes = plt.subplots(1, len(pairs), figsize=(6.4 * len(pairs), 0.42 * max(map(len, order.values())) + 1.8),
                             facecolor=SURF, sharex=True, squeeze=False)
    for ax, pair in zip(axes[0], pairs):
        rows = order[pair]
        ax.axhspan(len(rows) - 1.5, len(rows) - 0.5, color=GRID, alpha=0.5, zorder=0)    # the early-fusion row
        for lv, colour in TIER_COLOURS.items():
            g = t[(t.pair == pair) & (t.level_id == lv)].set_index('fusion').reindex(rows)
            ax.scatter(g.auroc, range(len(rows)), s=52, color=colour, edgecolors=SURF, lw=0.8, zorder=3, label=lv)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([name(c) for c in rows], fontsize=8.5, color=SUB)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.grid(axis='x', color=GRID, lw=0.6)
        ax.set_xlabel('AUROC (median across the models)', fontsize=9, color=SUB)
        models = ', '.join(sorted(fusion[fusion.pair == pair].model.map(model_label).unique()))
        _style(ax, f'{pair}\nmodels: {models}')
        ax.title.set_fontsize(9)
    axes[0, 0].legend(loc='lower right', frameon=False, fontsize=8, title='tier', title_fontsize=8)
    fig.text(0.5, 0.005, 'Every row is computed per model, then the median is taken. Late fusion = average log-odds of '
             'a probe on the signal source and a probe on that model reading the note alone.\n'
             '* the encoder was trained on MIMIC images (not on outcomes).', ha='center', va='bottom', fontsize=7.5,
             color=MUTED)
    fig.subplots_adjust(left=0.2, right=0.98, top=0.86, bottom=0.2, wspace=0.55)
    return fig


def report(per_mod: pd.DataFrame, per_model: pd.DataFrame, out: str) -> dict:
    """Every table and figure -> <out>/fusion_*.{csv,png}. Returns the tables."""
    fusion = fusion_table(per_mod)
    ds = ds_table(per_mod, per_model)
    value = value_table(ds, fusion, per_mod)
    tables = dict(levels=fusion, ds=ds, value=value, stats=stats_table(fusion, value))
    for name, t in tables.items():
        fsio.write_csv(t, f'{out}/fusion_{name}.csv')
    figs = [('levels', fusion_chart(fusion)), ('excess', excess_chart(ds, value))]
    if any(c.startswith('late fusion (') and c not in LEVEL_COLOURS for c in fusion.columns):
        figs.append(('encoders', encoders_chart(fusion)))
    for name, fig in figs:
        print('saved', fsio.savefig(fig, f'{out}/fusion_{name}.png', dpi=160))
        plt.close(fig)
    return tables
