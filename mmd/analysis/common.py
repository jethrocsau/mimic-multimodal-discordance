"""What the paper figures share: the hidden state each figure reads (STATES), the models in figure order, their labels
and colours, and the saved per-stay scores of the discordance analysis (results/<model>/<set>/discordance_scores).

    state 'answer'   answer mean state (answer mean state (SP) for OpenTSLM): the main analysis
    state 'prompt'   prompt mean state (prompt last state (SP)): the sensitivity analysis
    state 'output'   the model's own answer (its yes / no log-odds), no probe: what a user would see
"""
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .. import fsio
from ..modsets import NOTE

LR = 'Logistic regression'
STATES = {'answer': ('answer mean state', 'answer mean state (SP)'),
          'prompt': ('prompt mean state', 'prompt last state (SP)'),
          'output': ('answer',)}
ANSWER_CLF = 'no probe (answer log-odds)'     # the clf of the answer frame (its benchmarks are logistic regression)


def clf_of(state: str) -> str:
    return ANSWER_CLF if state == 'output' else LR
ORDER = {'ecg_notes': ['chatts-8b', 'opentslm-flamingo', 'opentslm-flamingo-gemma', 'opentslm-sp', 'opentslm-sp-gemma'],
         'cxr_notes': ['llava-med', 'gemma3-4b', 'llama3.2-vision-11b']}
LABEL = {'chatts-8b': 'ChatTS-8B', 'opentslm-flamingo': 'TSLM-Flamingo (Llama)',
         'opentslm-flamingo-gemma': 'TSLM-Flamingo (Gemma)', 'opentslm-sp': 'TSLM-SP (Llama)',
         'opentslm-sp-gemma': 'TSLM-SP (Gemma)', 'llava-med': 'LLaVA-Med', 'gemma3-4b': 'Gemma 3 4B',
         'llama3.2-vision-11b': 'Llama 3.2 Vision'}
SET_LABEL = {'ecg_notes': 'ECG + note', 'cxr_notes': 'CXR + note'}
SET_COLOUR = {'ecg_notes': '#e8a317', 'cxr_notes': '#8a5cc2'}
TWINS = (('opentslm-flamingo', 'opentslm-sp'), ('opentslm-flamingo-gemma', 'opentslm-sp-gemma'))


def label(model: str) -> str:
    return LABEL.get(model, model)


def models(modset: str, given=None, cfg=None) -> list:
    """The set's models in figure order. `given`: only these, plus any of them outside the paper's list that have
    saved scores for this set (checked when `cfg` is given; else only the paper's models are kept)."""
    order = ORDER.get(modset, [])
    extra = [m for m in (given or []) if m not in order and cfg is not None and fsio.exists(scores_path(cfg, m, modset))]
    return [m for m in order if not given or m in given] + extra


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


def scores_path(cfg, model: str, modset: str) -> str:
    return f'{cfg.results_dir(model, modset)}/discordance_scores.parquet'


class Saved:
    """One model's saved cross-fitted log-odds at one tier, for one state's readout, aligned on its stays:
    y; joint (model track, reference input) and joint_cf[mod] (draws: a donor's `mod` swapped in); the prefusion
    benchmark's note-only and signal-only scores and its late fusion under each swap (bench_cf[mod])."""

    def __init__(self, cfg, model: str, modset: str, state: str, level: str = 'L3', clf: Optional[str] = None):
        s = fsio.read_parquet(scores_path(cfg, model, modset))
        s = s[(s.level_id == level) & (s.clf == (clf or clf_of(state)))]
        self.readout = readout_of(s.readout.unique(), state)
        s = s[s.readout == self.readout]
        self.sig = [x for x in s['mod'].unique() if x and x != NOTE][0]
        mt, bt = s[s.track == 'model'], s[(s.track != 'model') & (s.benchmark == 'prefusion')]
        ref = mt[mt.arm == 'reference'].set_index('stay_id')
        self.stays = ref.index.to_numpy()
        self.y = ref.y.to_numpy().astype(int)
        get = lambda g, arm, mod=None: g[(g.arm == arm) & ((g['mod'] == mod) if mod else True)] \
            .set_index('stay_id').score.reindex(self.stays).to_numpy()
        cf = lambda g, mod: g[(g.arm == 'counterfactual') & (g['mod'] == mod)] \
            .pivot_table(index='stay_id', columns='draw', values='score').reindex(self.stays).to_numpy()
        self.joint, self.bench = get(mt, 'reference'), get(bt, 'reference')
        self.note, self.signal = get(bt, 'without', self.sig), get(bt, 'without', NOTE)   # 'without x' = only the other
        self.joint_cf = {m: cf(mt, m) for m in (NOTE, self.sig)}
        self.bench_cf = {m: cf(bt, m) for m in (NOTE, self.sig)}

    def series(self, name: str) -> pd.Series:
        return pd.Series(getattr(self, name), index=self.stays)


def ds(y, ref, cf) -> float:
    """Discordance sensitivity: (AUROC_ref - mean over draws of AUROC_swapped) / (AUROC_ref - 0.5)."""
    a = roc_auc_score(y, ref)
    return (a - np.mean([roc_auc_score(y, cf[:, j]) for j in range(cf.shape[1])])) / (a - .5)


def excess(y, joint, joint_cf, bench, bench_cf) -> float:
    """Excess discordance sensitivity: the model's DS minus the late fusion's DS under the same swaps."""
    return ds(y, joint, joint_cf) - ds(y, bench, bench_cf)


def position(d: float, lf: float, only: float) -> float:
    """Excess DS on one scale: where DS d sits on the line  ignores the swapped modality (0) -- equal-weight late
    fusion (lf) -- that modality's probe alone (only):  -1 .. 0 .. +1."""
    return (d - lf) / (only - lf) if d >= lf else (d - lf) / lf


def boot_index(y, n_boot: int, seed: int = 0) -> list:
    """Outcome-stratified stay bootstrap: n_boot index arrays."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    return [np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(n_boot)]


def auroc_ci(y, s, n_boot: int = 1000, seed: int = 0) -> tuple:
    """AUROC and its 95% outcome-stratified bootstrap interval."""
    v = [roc_auc_score(y[i], s[i]) for i in boot_index(y, n_boot, seed)]
    return (roc_auc_score(y, s), *np.percentile(v, [2.5, 97.5]))

