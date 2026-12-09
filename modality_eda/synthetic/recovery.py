"""Synthetic recovery test of the effective weight w-hat: simulated models whose weight on the first modality is set,
read with the study's own estimator (mmd.analysis.common: ds, fusion_curve, read_w, identifiable, boot_index) and,
in the probe sweeps, the same probe (mmd.analysis.discordance.probe_estimator: standardise, logistic regression
C = 0.1, Platt-calibrated by an inner 3-fold cross-validation, cross-fitted over 5 folds).

Each simulated stay has an outcome y and two modalities. A modality's true evidence is the exact log-odds of a
Gaussian signal x ~ N(mu * y, 1), so it is calibrated and its AUROC is Phi(mu / sqrt 2). Under the swap of the first
modality, each stay receives that modality from J donors with the opposite outcome (drawn with replacement).

Two levels:
    evidence  the model is a function of the true evidence and is read on the true evidence (no probes): tests the
              curve and its inverse alone. An exact late fusion is recovered by construction here, so this level is
              used only for departures from a late fusion.
    probe     hidden states are simulated: each single-modality state holds its evidence along one direction among
              D noise dimensions, and the joint state holds the model's combined score likewise. The three log-odds
              are then estimated by cross-fitted probes, as in the study, and the swapped states are scored by the
              frozen probes. Tests the whole estimator, probe error included.

Sweeps:
    recovery    probe level, the model a late fusion w * l_a + (1 - w) * l_b of the true evidence: bias of w-hat and
                coverage of its 95% bootstrap interval, ECG-like (n 11,545, 16.7% deaths) and CXR-like
                (n 2,438, 25.3%), with probe AUROCs near the study's
    departures  evidence level, at w = 0.5 and 0.7: (i) a monotone transform of the late fusion, (ii) noise drawn
                fresh for every input, (iii) information from outside both modalities' evidence that the swap leaves
                in place, (iv) a centred interaction between the modalities
    weak        probe level, CXR-like, w = 0.7: the second modality weakens towards chance; how often the
                identifiability rule gives a weight, and its coverage when it does

    python modality_eda/synthetic/recovery.py [--out DIR] [--reps R] [--boot B] [--jobs N] [--only recovery,...]
    -> synthetic_runs.csv (one row per simulation)
"""
import argparse
import os
import sys
import time
import warnings
import zlib

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from mmd.analysis.common import boot_index, ds, fusion_curve, identifiable, read_w, w_grid  # noqa: E402
from mmd.analysis.discordance import probe_estimator  # noqa: E402

RESULTS = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'synthetic'))
# default output folder: <repo>/data/synthetic (simulated data only; the scripts stay in modality_eda/synthetic)
J = 5                       # donors per stay with a model pass, as in the study
K = 5                       # folds
D = 32                      # hidden-state width (one signal direction, the rest noise)
STATE_NOISE = .3            # SD of the noise on every dimension, against a standardised score on the signal direction
IN_ORDER = .975             # share of bootstrap resamples whose curve must rise through w = 0, 0.5, 1
WS = w_grid(.05)
SETTINGS = {                # true AUROCs set a little above the study's, so the probe AUROCs land near the study's
    'ECG-like': dict(n=11545, prev=.167, auc_a=.73, auc_b=.71),
    'CXR-like': dict(n=2438, prev=.253, auc_a=.66, auc_b=.62),
}


def mu_for(auc: float) -> float:
    """The mean shift of a unit-variance Gaussian signal with this AUROC."""
    return float(np.sqrt(2) * norm.ppf(auc))


def evidence(x, mu, prev):
    """The exact log-odds of y given x ~ N(mu * y, 1): calibrated."""
    return mu * x - mu * mu / 2 + np.log(prev / (1 - prev))


def simulate(rng, n, prev, auc_a, auc_b, auc_z=.65):
    """One cohort: outcomes, folds, both modalities' true evidence, the donors (n x J, opposite outcome) and an extra
    signal z that neither modality holds."""
    y = (rng.random(n) < prev).astype(int)
    folds = rng.integers(0, K, n)
    ma, mb, mz = mu_for(auc_a), mu_for(auc_b), mu_for(auc_z)
    la = evidence(rng.normal(ma * y, 1), ma, prev)
    lb = evidence(rng.normal(mb * y, 1), mb, prev)
    z = evidence(rng.normal(mz * y, 1), mz, prev)
    donors = np.empty((n, J), int)
    for k in range(K):                                     # donors share the recipient's fold
        f = folds == k
        pos, neg = np.flatnonzero(f & (y == 1)), np.flatnonzero(f & (y == 0))
        idx = np.flatnonzero(f)
        donors[idx] = np.where(y[idx, None] == 1, rng.choice(neg, (len(idx), J)), rng.choice(pos, (len(idx), J)))
    return y, folds, la, lb, donors, z


def combine(kind, w, la, lb, z, rng, strength, ref):
    """A model's combined score. la may be n x J (swapped). ref: (SD of the unswapped late fusion, mean of la, mean
    of lb), so the noise scale and the interaction's centring do not change under the swap."""
    sd, ma, mb = ref
    bb = lb if la.ndim == 1 else lb[:, None]
    zz = z if la.ndim == 1 else z[:, None]
    late = w * la + (1 - w) * bb
    if kind == 'late':
        return late
    if kind == 'monotone':                                 # strictly increasing: ranks unchanged
        return np.tanh(late / 2)
    if kind == 'noise':                                    # fresh for every input; strength x the late fusion's SD
        return late + rng.normal(0, strength * sd, late.shape)
    if kind == 'outside':                                  # information neither modality holds, kept under the swap
        return late + strength * zz
    if kind == 'interaction':                              # centred, so the linear weights stay w and 1 - w
        return late + strength * (la - ma) * (bb - mb)
    raise ValueError(kind)


def state(score, direction, rng, scale):
    """A hidden state (n x D, or n x J x D): the score, standardised by `scale` (the unswapped score's mean and SD),
    along `direction`, with isotropic noise on every dimension."""
    m, sd = scale
    return ((score - m) / sd)[..., None] * direction + rng.normal(0, STATE_NOISE, score.shape + (D,))


def probe_scores(y, folds, X, X_cf=None):
    """Cross-fitted log-odds from the study's probe; X_cf (n x J x D), when given, is scored by the frozen probe of
    each stay's fold."""
    make = probe_estimator('Logistic regression', LogisticRegression(C=0.1, max_iter=2000), 0)
    out = np.full(len(y), np.nan)
    out_cf = None if X_cf is None else np.full(X_cf.shape[:2], np.nan)
    logit = lambda p: np.log(np.clip(p, 1e-9, 1 - 1e-9)) - np.log1p(-np.clip(p, 1e-9, 1 - 1e-9))
    for k in range(K):
        tr, te = folds != k, folds == k
        est = make(int(tr.sum()), X.shape[1]).fit(X[tr], y[tr])
        out[te] = logit(est.predict_proba(X[te])[:, 1])
        if X_cf is not None:
            Z = X_cf[te].reshape(-1, X.shape[1])
            out_cf[te] = logit(est.predict_proba(Z)[:, 1]).reshape(-1, X_cf.shape[1])
    return out, out_cf


def estimate(y, la, lb, la_cf, le, le_cf, n_boot, seed):
    """w-hat as in the study: the full-sample estimate, whether it is identifiable (full sample and >= 97.5% of
    resamples), and its 95% bootstrap interval."""
    c = fusion_curve(y, la, lb, WS, a_cf=la_cf)
    d = ds(y, le, le_cf)
    out = dict(w_hat=read_w(WS, c, d), ds_model=d, auroc_model=roc_auc_score(y, le), auroc_a=roc_auc_score(y, la),
               auroc_b=roc_auc_score(y, lb), lo=np.nan, hi=np.nan, in_order=np.nan, identifiable=identifiable(WS, c))
    if not n_boot:
        return out
    ok_b, wh_b = [], []
    for i in boot_index(y, n_boot, seed):
        cb = fusion_curve(y[i], la[i], lb[i], WS, a_cf=la_cf[i])
        ok_b.append(identifiable(WS, cb))
        wh_b.append(read_w(WS, cb, ds(y[i], le[i], le_cf[i])))
    out['lo'], out['hi'] = np.nanpercentile(wh_b, [2.5, 97.5])
    out['in_order'] = float(np.mean(ok_b))
    out['identifiable'] = bool(out['identifiable'] and out['in_order'] >= IN_ORDER)
    return out


def one(sweep, level, setting, kind, w, strength, rep, n_boot, auc_b=None):
    warnings.filterwarnings('ignore')
    s = dict(SETTINGS[setting])
    if auc_b is not None:
        s['auc_b'] = auc_b
    rng = np.random.default_rng(zlib.crc32(repr((sweep, level, setting, kind, w, strength, rep, auc_b)).encode()))
    y, folds, la, lb, donors, z = simulate(rng, **s)
    la_d = la[donors]
    ref = (float(np.std(w * la + (1 - w) * lb)), float(la.mean()), float(lb.mean()))
    le = combine(kind, w, la, lb, z, rng, strength, ref)
    le_cf = combine(kind, w, la_d, lb, z, rng, strength, ref)
    if level == 'probe':                                   # hidden states, then the study's probes
        u = rng.normal(size=(3, D))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        sc = lambda v: (float(v.mean()), float(v.std()))
        ha, hb, he = state(la, u[0], rng, sc(la)), state(lb, u[1], rng, sc(lb)), state(le, u[2], rng, sc(le))
        ha_cf = ha[donors]                                 # the donor's own single-modality state
        he_cf = state(le_cf, u[2], rng, sc(le))
        la, la_d = probe_scores(y, folds, ha, ha_cf)
        lb, _ = probe_scores(y, folds, hb)
        le, le_cf = probe_scores(y, folds, he, he_cf)
    r = estimate(y, la, lb, la_d, le, le_cf, n_boot, seed=rep)
    return dict(sweep=sweep, level=level, setting=setting, kind=kind, w_true=w, strength=strength,
                auc_b_true=s['auc_b'], rep=rep, **r)


def jobs(only, reps, boot):
    out = []
    if 'recovery' in only:
        for st in SETTINGS:
            for w in (.1, .3, .5, .7, .9):
                out += [('recovery', 'probe', st, 'late', w, 0., r, boot) for r in range(reps)]
    if 'departures' in only:
        grid = {'monotone': [0.], 'noise': [.5, 1., 2.], 'outside': [.25, .5, 1.], 'interaction': [.1, .2, .4]}
        for st in SETTINGS:
            for w in (.5, .7):
                for kind, strengths in grid.items():
                    out += [('departures', 'evidence', st, kind, w, g, r, 0) for g in strengths for r in range(reps)]
    if 'weak' in only:
        for ab in (.50, .53, .56, .59, .62):
            out += [('weak', 'probe', 'CXR-like', 'late', .7, 0., r, boot, ab) for r in range(reps)]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default=RESULTS)
    p.add_argument('--reps', type=int, default=30)
    p.add_argument('--boot', type=int, default=100)
    p.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument('--only', default='recovery,departures,weak')
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    todo = jobs(a.only.split(','), a.reps, a.boot)
    t0 = time.time()
    print(f'{len(todo)} simulations on {a.jobs} workers', flush=True)
    rows = Parallel(n_jobs=a.jobs, verbose=5)(delayed(one)(*j) for j in todo)
    pd.DataFrame(rows).to_csv(f'{a.out}/synthetic_runs.csv', index=False)
    print(f'done in {(time.time() - t0) / 60:.1f} min -> {a.out}/synthetic_runs.csv', flush=True)


if __name__ == '__main__':
    main()
