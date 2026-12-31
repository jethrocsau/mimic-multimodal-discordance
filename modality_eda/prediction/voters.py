"""Held-out tests with one fixed partition of the held-out patients: do the results depend on who votes?

The main method (mmd analyze, heldout.py) groups each held-out patient by the consensus of the OTHER models' note-only
and signal-only calls, so the tested model never votes on its own groups (leave-one-out voters). This check rebuilds
the groups from the consensus of ALL models in the set, so that every tested model is scored on the same patients
(fixed voters), and runs the same tests on both partitions: the model's AUROC and its early - late fusion gap where
the note misleads, where the signal misleads and where the calls agree (control), each as Spearman rho over models
against the note bias Δw_1/2 from the training folds. The fixed consensus includes the tested model's own calls,
which can make its own groups harder for it, so it is the sensitivity check and not the main method.

Reads audit.csv and the audit cache of `mmd analyze` (the inner-cross-fitted unimodal log-odds of the training folds,
which set each outer fold's Youden thresholds) and the saved scores of every model (Saved).

    MMD_RESULTS_RUN=<run> python modality_eda/prediction/voters.py --cohort v2 [--state answer] [--out DIR]
    -> voters.csv (the tests, both partitions), voters_models.csv (per model: AUROC, gap and n per group)
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # the repository root
from modality_eda.common import folder, rho_stats  # noqa: E402
from mmd import fsio  # noqa: E402
from mmd.analysis import audit as AU  # noqa: E402
from mmd.analysis.common import Saved, models as set_models, tier_folds  # noqa: E402
from mmd.config import load  # noqa: E402

VOTERS = ('loo', 'fixed')                                        # the other models only; every model in the set
GROUPS = ('misleading', 'sig_misleading', 'agree')
TESTS = [  # (name, y, expected sign)
    ('model AUROC, note misleads', 'auroc_misleading', '-'),
    ('early - late fusion gap, note misleads', 'gap_misleading', '-'),
    ('model AUROC, signal misleads', 'auroc_sig_misleading', '+'),
    ('early - late fusion gap, signal misleads', 'gap_sig_misleading', '+'),
    ('model AUROC, calls agree', 'auroc_agree', '0'),
    ('early - late fusion gap, calls agree', 'gap_agree', '0'),
]


def groups(calls_a: np.ndarray, calls_b: np.ndarray, truth: np.ndarray) -> dict:
    """The three held-out groups from the consensus note-only (a) and signal-only (b) calls."""
    return dict(misleading=(calls_a != calls_b) & (calls_a != truth), sig_misleading=(calls_a != calls_b) & (calls_b != truth),
                agree=calls_a == calls_b)


def per_model(cfg, modset: str, state: str) -> list:
    """Per model and voters: the AUROC and early - late fusion gap in each group, over the pooled outer folds."""
    models = set_models(modset, None, cfg)
    nest = {m: fsio.read_parquet(AU.cache_path(cfg, m, modset, state)) for m in models}
    saved = {m: Saved(cfg, m, modset, state, 'L3') for m in models}
    common = sorted(set.intersection(*[set(s.stays) for s in saved.values()]))
    folds = tier_folds(cfg, modset, 'L3').loc[common]
    y_all = saved[models[0]].series('y')
    S = {m: {k: s.series(k) for k in ('joint', 'first_only', 'second_only', 'bench')} for m, s in saved.items()}
    P = {v: {m: {k: [] for k in ('y', 's', 'bench', *GROUPS)} for m in models} for v in VOTERS}
    for k in sorted(folds.unique()):
        # the thresholds: Youden on the mean unimodal log-odds of the voters over the training folds' audit rows
        aud = {m: nest[m][nest[m].outer == k] for m in models}
        A = sorted(set.intersection(*[set(a.stay_id) for a in aud.values()]))
        base = {m: a.drop_duplicates('stay_id').set_index('stay_id').loc[A] for m, a in aud.items()}
        yA = base[models[0]].y.to_numpy()
        T = folds.index[folds.to_numpy() == k]                   # this outer fold's held-out stays
        yT = y_all.loc[T].to_numpy().astype(int)
        truth = yT.astype(bool)

        def calls(voters: list) -> dict:
            mean = lambda key: np.mean([S[o][key].loc[T].to_numpy() for o in voters], axis=0)
            a = mean('first_only') > AU.youden(yA, np.mean([base[o].note.to_numpy() for o in voters], axis=0))
            b = mean('second_only') > AU.youden(yA, np.mean([base[o].signal.to_numpy() for o in voters], axis=0))
            return groups(a, b, truth)

        fixed = calls(models)
        for m in models:
            for v, g in (('loo', calls([o for o in models if o != m])), ('fixed', fixed)):
                p = P[v][m]
                p['y'].append(yT)
                p['s'].append(S[m]['joint'].loc[T].to_numpy())
                p['bench'].append(S[m]['bench'].loc[T].to_numpy())
                for key in GROUPS:
                    p[key].append(g[key])
    from sklearn.metrics import roc_auc_score
    out = []
    for v in VOTERS:
        for m in models:
            p = {k: np.concatenate(x) for k, x in P[v][m].items()}
            r = dict(modset=modset, model=m, voters=v, n_all=len(p['y']))
            for g in GROUPS:
                y, s, b = p['y'][p[g]], p['s'][p[g]], p['bench'][p[g]]
                r[f'auroc_{g}'] = roc_auc_score(y, s)
                r[f'gap_{g}'] = roc_auc_score(y, s) - roc_auc_score(y, b)
                r[f'n_{g}'] = int(p[g].sum())
            out.append(r)
    return out


def tests(t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for v in VOTERS:
        d = t[t.voters == v]
        for name, y, sign in TESTS:
            rows.append(dict(voters=v, test=name, y=y, expected=sign, **rho_stats(d.excess_balanced, d[y], d.modset)))
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cohort', default=None, help='cohort version (default from mmd.toml)')
    p.add_argument('--state', default=None, help='default: analysis.state in mmd.toml')
    p.add_argument('--out', default=None, help='default: validation/ in the state\'s analysis folder')
    a = p.parse_args()
    cfg = load(cohort_version=a.cohort)
    state = a.state or cfg.analysis_state
    src = folder(cfg, a.state)
    out = a.out or f'{src}/validation'
    audit = fsio.read_csv(f'{src}/audit.csv').set_index('model')
    t = pd.DataFrame([r for ms in cfg.analysis_modsets for r in per_model(cfg, ms, state)])
    t['w_hat'] = t.model.map(audit.w_hat)
    t['excess_balanced'] = t.model.map(audit.excess_balanced)
    t = t[t.model.map(audit.identifiable).astype(bool)]
    fsio.write_csv(t.round(4), f'{out}/voters_models.csv')
    r = tests(t)
    fsio.write_csv(r.round(4), f'{out}/voters.csv')
    pd.set_option('display.width', 200)
    print(r.round(3).to_string(index=False))
    print(t.groupby('voters')[['auroc_misleading', 'auroc_agree']].mean().round(3).to_string())


if __name__ == '__main__':
    main()
