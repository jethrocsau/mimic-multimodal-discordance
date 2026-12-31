"""Helpers shared by the figure modules. Every analysis takes a two-modality set and calls its modalities first and
second (pair: the note first when the set has one); a late fusion is w * first-only + (1 - w) * second-only of
single-modality probes. Here: which state each analysis reads (STATES: 'answer' and 'prompt' hidden states, or
'output', the model's own yes / no log-odds), the default models of each set in display order with labels and colours,
a model's saved per-stay scores (Saved), discordance sensitivity DS = (AUROC - mean AUROC with a swapped modality) /
(AUROC - 0.5), the late-fusion curve (its DS over a grid of w) and the weight at which it meets a given DS, the
stacked late fusion (a logistic regression on the two single-modality log-odds, cross-fitted on the folds) and
bootstrap utilities.

    pair, set_label, set_colour, mod_name        the two modalities of a set and how figures name them
    Saved                                        one model's cross-fitted log-odds at one tier, aligned on its stays
    ds                                           discordance sensitivity
    w_grid, fusion_curve, read_w, identifiable   the late-fusion curve and the weight read from it
    stacked, weight_share                        the stacked late fusion and its first-modality share
    regression_share                             a modality's share of a least-squares fit of one score on two
    boot_index, auroc_ci, paired_ci              outcome-stratified stay bootstrap
    place_labels, free_corner                    point labels that avoid the points and each other
"""
from typing import Optional

import numpy as np
import pandas as pd
from matplotlib.transforms import Bbox
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from .. import fsio
from ..modsets import MOD_NAMES, NOTE, canonical

LR = 'Logistic regression'
STATES = {'answer': ('answer mean state', 'answer mean state (SP)'),
          'prompt': ('prompt mean state', 'prompt last state (SP)'),
          'output': ('answer',)}
ANSWER_CLF = 'no probe (answer log-odds)'     # the clf of the answer frame (its benchmarks are logistic regression)


def clf_of(state: str, cfg=None) -> str:
    """The classifier a state's early fusion is read with: none for 'output', else cfg.probe_clf (default LR)."""
    return ANSWER_CLF if state == 'output' else (getattr(cfg, 'probe_clf', None) or LR)
# The -xattn names are the TSLM-Flamingo adapters with the cached media on during decoding (mmd/models/opentslm.py);
# a run holds either the old or the -xattn name of each, as models without saved scores in a run are skipped.
ORDER = {'ecg_notes': ['chatts-8b', 'opentslm-flamingo', 'opentslm-flamingo-xattn', 'opentslm-flamingo-gemma',
                       'opentslm-flamingo-gemma-xattn', 'opentslm-flamingo-gemma270m',
                       'opentslm-flamingo-gemma270m-xattn', 'opentslm-sp', 'opentslm-sp-gemma270m-rpad',
                       'opentslm-sp-lfm3'],
         'cxr_notes': ['llava-med', 'huatuogpt-vision-7b', 'bimedix2-4b', 'med-flamingo', 'gemma3-4b',
                       'llama3.2-vision-11b', 'qwen2.5-vl-7b']}
LABEL = {'chatts-8b': 'ChatTS-8B', 'opentslm-flamingo': 'TSLM-Flamingo (Llama)',
         'opentslm-flamingo-gemma': 'TSLM-Flamingo (Gemma)', 'opentslm-sp': 'TSLM-SP (Llama)',
         'opentslm-sp-gemma': 'TSLM-SP (Gemma)', 'llava-med': 'LLaVA-Med', 'gemma3-4b': 'Gemma 3 4B',
         'llama3.2-vision-11b': 'Llama 3.2 Vision', 'qwen2.5-vl-7b': 'Qwen2.5-VL 7B',
         'opentslm-sp-gemma270m-rpad': 'TSLM-SP (Gemma 270M)', 'opentslm-flamingo-gemma270m': 'TSLM-Flamingo (Gemma 270M)',
         'huatuogpt-vision-7b': 'HuatuoGPT-Vision 7B', 'bimedix2-4b': 'BiMediX2 4B', 'med-flamingo': 'Med-Flamingo 9B',
         'opentslm-sp-lfm3': 'TSLM-SP (LFM3 1.7B)', 'opentslm-flamingo-xattn': 'TSLM-Flamingo (Llama)',
         'opentslm-flamingo-gemma-xattn': 'TSLM-Flamingo (Gemma)',
         'opentslm-flamingo-gemma270m-xattn': 'TSLM-Flamingo (Gemma 270M)'}
SET_LABEL = {'ecg_notes': 'ECG + note', 'cxr_notes': 'CXR + note'}
SET_COLOUR = {'ecg_notes': '#e8a317', 'cxr_notes': '#8a5cc2'}
EXTRA_SET_COLOURS = ('#2a9d8f', '#d1495b', '#6c757d', '#3d5a80')
NAME = {**MOD_NAMES, 'x': 'X-ray'}             # how figures name a modality
TWINS = (('opentslm-flamingo', 'opentslm-sp'), ('opentslm-flamingo-gemma270m', 'opentslm-sp-gemma270m-rpad'))


def label(model: str) -> str:
    return LABEL.get(model, model)


def pair(mods) -> tuple:
    """The two modalities a set is analysed on, (first, second): the note first when the set has one, else in the
    modality order. Sets of any other size are refused."""
    mods = canonical(m for m in mods if isinstance(m, str) and m)
    if len(mods) != 2:
        raise ValueError(f'the analysis takes two-modality sets; got {len(mods)} modalities {mods}')
    return (NOTE, mods[0]) if NOTE in mods else mods


def mod_name(key: str) -> str:
    return NAME.get(key, key)


REF_NAME = {'balanced': 'balanced reference', 'weighted': 'MLE reference'}
REF_FUSION = {'balanced': 'the balanced late fusion, w = 1/2',
              'weighted': 'the MLE (stacked) late fusion, w = $w_{\\mathrm{MLE}}$'}
BIAS_SYMBOL = {'balanced': '$\\Delta w_{1/2} = \\hat w - 1/2$',
               'weighted': '$\\Delta w_{\\mathrm{MLE}} = \\hat w - w_{\\mathrm{MLE}}$'}


def bias_label(first: str, ref: str = 'balanced') -> str:
    """The paper's name for the multimodal bias towards the first modality against one reference: 'note bias
    Δw_1/2 = ŵ - 1/2' (balanced reference) or 'note bias Δw_MLE = ŵ - w_MLE' (MLE reference: the stacked,
    maximum-likelihood late fusion). The data columns keep their names: excess_balanced, excess_weighted."""
    return f'{first} bias {BIAS_SYMBOL[ref]}'


def set_label(modset: str, cfg=None) -> str:
    """'ecg_notes' -> 'ECG + note'; a set without a default label is named from its modalities (with cfg)."""
    if modset in SET_LABEL or cfg is None:
        return SET_LABEL.get(modset, modset)
    return ' + '.join(mod_name(m) for m in canonical(pair(cfg.modset(modset).mods)))


def set_colour(modset: str, sets=()) -> str:
    """A set's colour; sets without a default colour take the next of EXTRA_SET_COLOURS in the order of `sets`."""
    if modset in SET_COLOUR:
        return SET_COLOUR[modset]
    extra = [m for m in sets if m not in SET_COLOUR]
    return EXTRA_SET_COLOURS[extra.index(modset) % len(EXTRA_SET_COLOURS)] if modset in extra else EXTRA_SET_COLOURS[0]


def models(modset: str, given=None, cfg=None) -> list:
    """The set's models in figure order. `given`: only these, plus any of them outside the default list (ORDER) that have
    saved scores for this set. With `cfg`, only models with saved scores, and for a set outside ORDER every model
    that has them."""
    has = (lambda m: fsio.exists(scores_path(cfg, m, modset))) if cfg is not None else (lambda m: True)
    if modset in ORDER:
        order = ORDER[modset]
    else:                                              # a set without a default list: every model with scores
        from ..models.base import all_models
        order = sorted(all_models()) if cfg is not None else []
    extra = [m for m in (given or []) if m not in order and cfg is not None and has(m)]
    return [m for m in order if (not given or m in given) and has(m)] + extra


def readout_of(names, state: str) -> str:
    """The one name among `names` that is `state`'s readout."""
    hit = [n for n in names if n in STATES[state]]
    if len(hit) != 1:
        raise ValueError(f'no single {state}-state readout among {sorted(names)}')
    return hit[0]


def style(ax, title: Optional[str] = None, **kw):
    if title:
        ax.set_title(title, loc='left', **kw)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


OFFSETS = ((6, 5, 'left', 'bottom'), (6, -5, 'left', 'top'), (-6, 5, 'right', 'bottom'), (-6, -5, 'right', 'top'),
           (0, 9, 'center', 'bottom'), (0, -9, 'center', 'top'), (10, 0, 'left', 'center'),
           (-10, 0, 'right', 'center'), (14, 12, 'left', 'bottom'), (-14, -12, 'right', 'top'))


def place_labels(ax, xs, ys, texts, fontsize: float = 7, radius: float = 7, **kw):
    """Label points so labels overlap neither the points, the axes' other text nor each other: each label takes the
    first of OFFSETS (points from its point) that is free and inside the axes, else the first. Call after the layout
    is final."""
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    pts = ax.transData.transform(np.column_stack([xs, ys]))
    taken = [Bbox.from_extents(x - radius, y - radius, x + radius, y + radius) for x, y in pts]
    taken += [o.get_window_extent(r) for o in ax.texts]
    box = ax.get_window_extent(r)

    def put(x, y, t, dx, dy, ha, va):
        a = ax.annotate(t, (x, y), xytext=(dx, dy), textcoords='offset points', ha=ha, va=va, fontsize=fontsize, **kw)
        return a, a.get_window_extent(r)

    for x, y, t in zip(xs, ys, texts):
        for off in OFFSETS:
            a, e = put(x, y, t, *off)
            if not any(e.overlaps(b) for b in taken) and box.contains(e.x0, e.y0) and box.contains(e.x1, e.y1):
                break
            a.remove()
        else:
            a, e = put(x, y, t, *OFFSETS[0])
        taken.append(e)


def free_corner(ax, xs, ys) -> tuple:
    """(x, y, va) in axes coordinates of the right-hand corner with fewer points: top or bottom right."""
    p = ax.transAxes.inverted().transform(ax.transData.transform(np.column_stack([xs, ys])))
    right = p[:, 0] > .45
    top, bottom = int(((p[:, 1] > .7) & right).sum()), int(((p[:, 1] < .3) & right).sum())
    return (.98, .97, 'top') if top < bottom else (.98, .03, 'bottom')


def scores_path(cfg, model: str, modset: str) -> str:
    return f'{cfg.results_dir(model, modset)}/discordance_scores.parquet'


def tier_folds(cfg, modset: str, level: str) -> pd.Series:
    """stay_id -> fold of one tier: the fixed folds of the set's cohort version (cfg.cohort_of), the one its
    embeddings were run on."""
    c = fsio.read_parquet(f'{cfg.cohort_of(modset).cohort_dir(modset)}/cohort_{level}.parquet')
    return c.set_index('stay_id').fold


def _stack_lr():
    return LogisticRegression(C=1e6, max_iter=1000)


def stacked(y, folds, X, *alts) -> tuple:
    """The weighted late fusion, cross-fitted: for each fold k a logistic regression of y on the columns of X (the
    single-modality log-odds, one column per modality) fitted on the other folds, applied to fold k.
    alts: the same columns under a perturbation (n x columns, or n x draws x columns), scored with fold k's fit.
    -> (scores for X, [scores for each alt], mean fitted weights over folds (one per column))."""
    y, folds, X = np.asarray(y), np.asarray(folds), np.asarray(X, float)
    out, alt_out, W = np.full(len(y), np.nan), [np.full(np.shape(a)[:-1], np.nan) for a in alts], []
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        if len(np.unique(y[tr])) < 2:
            continue
        lr = _stack_lr().fit(X[tr], y[tr])
        w, b = lr.coef_[0], lr.intercept_[0]
        out[te] = X[te] @ w + b
        for a, o in zip(alts, alt_out):
            o[te] = np.asarray(a, float)[te] @ w + b
        W.append(w)
    return out, alt_out, np.mean(W, 0)


def weight_share(w) -> float:
    """The first modality's share of the stacked weights (w_first, w_second): 0.5 = equal weights."""
    return float(w[0] / (w[0] + w[1])) if (w[0] + w[1]) != 0 else np.nan


def regression_share(target, a, b) -> float:
    """a's share of a least-squares fit of target on a and b (with an intercept): b_a / (b_a + b_b); 0.5 when target
    follows a and b equally, 1 when it follows a only."""
    X = np.column_stack([np.ones(len(a)), a, b])
    ok = np.isfinite(X).all(1) & np.isfinite(target)
    coef = np.linalg.lstsq(X[ok], np.asarray(target)[ok], rcond=None)[0]
    return float(coef[1] / (coef[1] + coef[2])) if (coef[1] + coef[2]) != 0 else np.nan


def paired_ci(y, a, b, idx) -> tuple:
    """AUROC(a) - AUROC(b) on the same stays, and its interval over the bootstrap index arrays `idx`."""
    d = [roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]) for i in idx if len(set(y[i])) == 2]
    return roc_auc_score(y, a) - roc_auc_score(y, b), *np.percentile(d, [2.5, 97.5])


class Saved:
    """One model's saved cross-fitted log-odds at one tier, for one state's readout, aligned on its stays. The set's
    two modalities are `first` and `second` (pair); first_only and second_only are the late-fusion benchmark's
    (cfg.late_fusion) scores on the input with only that modality. Also y; joint (model track,
    reference input) and joint_cf[mod] (draws: an opposite-outcome donor's `mod` swapped in); bench, the equal-weight
    late fusion, and bench_cf[mod] under each swap; the donor's own single-modality score behind each swap
    (donor[mod], recovered from bench_cf); joint_same[mod] and bench_same[mod], the same under a same-outcome donor's
    `mod`; the folds and the weighted late fusion (stacked(): wbench, wbench_cf[mod], weights)."""

    def __init__(self, cfg, model: str, modset: str, state: str, level: str = 'L3', clf: Optional[str] = None):
        s = fsio.read_parquet(scores_path(cfg, model, modset))
        s = s[(s.level_id == level) & (s.clf == (clf or clf_of(state, cfg)))]
        self.readout = readout_of(s.readout.unique(), state)
        s = s[s.readout == self.readout]
        self.first, self.second = pair(s['mod'].unique())
        self.late = getattr(cfg, 'late_fusion', 'prefusion')
        mt, bt = s[s.track == 'model'], s[(s.track != 'model') & (s.benchmark == self.late)]
        ref = mt[mt.arm == 'reference'].set_index('stay_id')
        self.stays = ref.index.to_numpy()
        self.y = ref.y.to_numpy().astype(int)
        get = lambda g, arm, mod=None: g[(g.arm == arm) & ((g['mod'] == mod) if mod else True)] \
            .set_index('stay_id').score.reindex(self.stays).to_numpy()
        cf = lambda g, mod, arm='counterfactual': g[(g.arm == arm) & (g['mod'] == mod)] \
            .pivot_table(index='stay_id', columns='draw', values='score').reindex(self.stays).to_numpy()
        self.joint, self.bench = get(mt, 'reference'), get(bt, 'reference')
        a, b = self.first, self.second
        self.first_only, self.second_only = get(bt, 'without', b), get(bt, 'without', a)   # without b = only a
        self.joint_cf = {m: cf(mt, m) for m in (a, b)}
        self.bench_cf = {m: cf(bt, m) for m in (a, b)}
        self.joint_same = {m: cf(mt, m, 'matched') for m in (a, b)}
        self.bench_same = {m: cf(bt, m, 'matched') for m in (a, b)}
        # bench_cf[m] = (the other modality's own score + the donor's m score) / 2
        self.donor = {a: 2 * self.bench_cf[a] - self.second_only[:, None],
                      b: 2 * self.bench_cf[b] - self.first_only[:, None]}
        self.folds = tier_folds(cfg, modset, level).reindex(self.stays).to_numpy()
        X = np.column_stack([self.first_only, self.second_only])
        alt = {a: np.stack([self.donor[a], np.repeat(self.second_only[:, None], self.donor[a].shape[1], 1)], -1),
               b: np.stack([np.repeat(self.first_only[:, None], self.donor[b].shape[1], 1), self.donor[b]], -1)}
        self.wbench, (cf_a, cf_b), self.weights = stacked(self.y, self.folds, X, alt[a], alt[b])
        self.wbench_cf = {a: cf_a, b: cf_b}

    def series(self, name: str) -> pd.Series:
        return pd.Series(getattr(self, name), index=self.stays)


def ds(y, ref, cf) -> float:
    """Discordance sensitivity: (AUROC_ref - mean over draws of AUROC_swapped) / (AUROC_ref - 0.5)."""
    a = roc_auc_score(y, ref)
    return (a - np.mean([roc_auc_score(y, cf[:, j]) for j in range(cf.shape[1])])) / (a - .5)


def w_grid(step: float) -> np.ndarray:
    """The late-fusion weights 0, step, ..., 1; the step must divide 0.5 (the balanced late fusion is on the grid)."""
    n = int(round(1 / step))
    if not np.isclose(n * step, 1) or n % 2:
        raise ValueError(f'w_step = {step}: use a step that divides 0.5, e.g. 0.05')
    return np.round(np.linspace(0, 1, n + 1), 10)


def fusion_curve(y, a, b, ws, a_cf=None, b_cf=None) -> np.ndarray:
    """DS of the late fusions w * a + (1 - w) * b, one per w in ws, when a is swapped (a_cf: the donors' a scores,
    n x draws) or b is (b_cf)."""
    out = []
    for w in ws:
        cf = w * a_cf + (1 - w) * b[:, None] if a_cf is not None else w * a[:, None] + (1 - w) * b_cf
        out.append(ds(y, w * a + (1 - w) * b, cf))
    return np.array(out)


def read_w(ws, curve, d: float, rising: bool = True) -> float:
    """The weight w at which the late-fusion curve reaches DS d, by linear interpolation of the curve made monotone in
    its direction (rising when the first modality is swapped, falling when the second is); 0 or 1 beyond its ends;
    NaN when the curve or d is not finite."""
    ws, curve = np.asarray(ws, float), np.asarray(curve, float)
    if not (np.isfinite(curve).all() and np.isfinite(d)):
        return np.nan
    if rising:
        return float(np.interp(d, np.maximum.accumulate(curve), ws, left=0., right=1.))
    c = np.minimum.accumulate(curve)
    return float(np.interp(d, c[::-1], ws[::-1], left=1., right=0.))


def identifiable(ws, curve, rising: bool = True) -> bool:
    """Whether a weight can be read from the curve: its DS at w = 0, 0.5 and 1 is finite and moves in its direction
    from one to the next."""
    ws, curve = np.asarray(ws, float), np.asarray(curve, float)
    d0, d5, d1 = (curve[np.isclose(ws, w)][0] for w in (0., .5, 1.))
    if not np.isfinite([d0, d5, d1]).all():
        return False
    return bool(d0 < d5 < d1) if rising else bool(d0 > d5 > d1)


def boot_index(y, n_boot: int, seed: int = 0) -> list:
    """Outcome-stratified stay bootstrap: n_boot index arrays."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    return [np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(n_boot)]


def auroc_ci(y, s, n_boot: int = 1000, seed: int = 0) -> tuple:
    """AUROC and its 95% outcome-stratified bootstrap interval."""
    v = [roc_auc_score(y[i], s[i]) for i in boot_index(y, n_boot, seed)]
    return (roc_auc_score(y, s), *np.percentile(v, [2.5, 97.5]))

