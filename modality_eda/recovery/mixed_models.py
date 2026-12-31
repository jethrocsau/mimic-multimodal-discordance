"""Test 1b: the trained black-box check (trained_fusion.py) on real single-modality readouts of two different models.

Each modality's state is a real model's readout on that modality alone (the study's "only" arm, answer state): the
note from one model and the ECG or X-ray from another, standardised and projected to D components (fitted on the
pretraining folds only). The black box, its modes (attention: a fixed mix plus noise; corrupt / corrupt_note: a
learned lean), the probes, the study's own donors and the white-box truths (swap share, gradient share along a
logistic-regression direction) are those of trained_fusion.py; every network trains for the same fixed epochs, as
early stopping leaves the fixed-mix network at chance on these weaker states. Reads the stored readouts and the run's
shared cohort (MMD_RESULTS_RUN); writes only to --out: mixed_models_runs.csv, mixed_models_summary.csv,
fig_mixed_models.png, mixed_models_settings.json.

    MMD_RESULTS_RUN=fusion_2026-12-11_14models python modality_eda/recovery/mixed_models.py --cohort v2 \
        [--pairs ecg_notes:opentslm-sp+chatts-8b,...] [--modes attention,corrupt,corrupt_note] [--reps 20] \
        [--pre-folds 2] [--jobs N] [--out DIR|gs://...] [--smoke]
"""
import argparse
import dataclasses
import json
import os
import platform
import subprocess
import sys
import time
import warnings
import zlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # the repository root
from mmd import fsio  # noqa: E402
from mmd.analysis.audit import cohort_stays  # noqa: E402
from mmd.analysis.common import STATES, ds, fusion_curve, identifiable, label, pair, read_w, w_grid  # noqa: E402
from mmd.analysis.discordance import Matrix, probe_estimator  # noqa: E402
from mmd.config import load  # noqa: E402
from mmd.zoo import Zoo  # noqa: E402

D = 32                                  # components kept per modality (the Gaussian check's state width)
MIX_NOISE = .3                          # SD per dimension of the noise added after the fixed mix (as trained_fusion)
DELTA = .1                              # finite-difference step in log-odds, for the gradient share
EPOCHS = 40                             # training epochs of every network (fresh corruption each, corrupt modes)
WS = w_grid(.05)
CORRUPT = (0., .15, .3, .45, .6, .75, .9)
DOSES = {'attention': (.1, .3, .5, .7, .9), 'corrupt': CORRUPT, 'corrupt_note': CORRUPT}
PAIRS = ('ecg_notes:opentslm-sp+chatts-8b', 'ecg_notes:chatts-8b+opentslm-flamingo',
         'cxr_notes:llava-med+llama3.2-vision-11b', 'cxr_notes:qwen2.5-vl-7b+gemma3-4b')
RESULTS = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'synthetic',
                                        'mixed_models'))


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# ── the states: two models' single-modality readouts on the study's shared stays ─────────────────────────────────
def parse_pair(s: str) -> tuple:
    """'ecg_notes:opentslm-sp+chatts-8b' -> (modset, note model, signal model)."""
    modset, models = s.split(':')
    a, b = models.split('+')
    return modset, a, b


def readout(d, records) -> Matrix:
    """The answer-state vectors of `records` from one model's store, reading only the chunks that hold them."""
    spec = next(s for s in d.adapter.readouts if s.name in STATES['answer'])
    recs = list(records)
    run = d.store.load(keys=[spec.key], records=set(recs), chunks=d.store.chunks_for(d.store.load_index(), recs))
    if run is None or spec.key not in run:
        raise ValueError(f'{d.name}: {spec.name} is not stored for these records')
    return Matrix(run['record'], run[spec.key].reshape(len(run['record']), -1))


def load_pair(cfg, modset: str, note_model: str, signal_model: str, level: str = 'L3') -> dict:
    """Outcome, fold, both models' single-modality states and the note model's donors (n x J stay positions), on the
    run's shared stays of the set that both models stored and whose donors are all among them."""
    zoo, stays = Zoo(cfg.cohort_of(modset)), cohort_stays(cfg, modset, level)
    da, db = zoo.discordance_data(note_model, modset, [level]), zoo.discordance_data(signal_model, modset, [level])
    first, second = pair(da.modset.mods)
    tier = da.tiers[level]

    def only(d, m):
        a = d.arms[(d.arms.arm == 'only') & (d.arms['mod'] == m) & d.arms.stay_id.isin(stays)]
        return a.drop_duplicates('stay_id').set_index('stay_id').record

    on, os_ = only(da, first), only(db, second)
    cf = da.arms[(da.arms.arm == 'counterfactual') & (da.arms['mod'] == first) & da.arms.stay_id.isin(stays)]
    donors = cf.pivot_table(index='stay_id', columns='draw', values='donor', aggfunc='first').dropna()
    st = np.array(sorted(set(on.index) & set(os_.index) & set(donors.index)))
    log(f'{modset}: {len(st):,} stays with both states and donors; loading {label(note_model)} on the {first} '
        f'and {label(signal_model)} on the {second}')
    Ma, Mb = readout(da, on.loc[st]), readout(db, os_.loc[st])
    ok = Ma.have(on.loc[st]) & Mb.have(os_.loc[st])
    st = st[ok]
    pos = pd.Series(np.arange(len(st)), index=st)
    dn = donors.loc[st].to_numpy().astype(int)
    keep = np.isin(dn, st).all(1)
    st, dn = st[keep], dn[keep]
    pos = pd.Series(np.arange(len(st)), index=st)
    out = dict(modset=modset, note_model=note_model, signal_model=signal_model, stay_id=st,
               y=tier.labels.loc[st].to_numpy().astype(int), fold=tier.folds.loc[st].to_numpy().astype(int),
               Xa=Ma(on.loc[st]).astype(np.float32), Xb=Mb(os_.loc[st]).astype(np.float32),
               donors=pos.reindex(dn.ravel()).to_numpy().reshape(dn.shape).astype(int))
    log(f'{modset}: {len(st):,} stays ({out["y"].mean():.1%} deaths), {first} state {out["Xa"].shape[1]} dims, '
        f'{second} state {out["Xb"].shape[1]} dims, {dn.shape[1]} donors per stay')
    return out


def project(X, fit, d=D) -> np.ndarray:
    """Standardise, keep the first d principal components (fitted on the rows `fit`), standardise the components."""
    sc = StandardScaler().fit(X[fit])
    Z = sc.transform(X)
    Z = np.nan_to_num(Z, nan=0., posinf=0., neginf=0.)
    p = PCA(n_components=min(d, fit.sum() - 1, X.shape[1]), random_state=0).fit(Z[fit])
    C = p.transform(Z)
    return StandardScaler().fit(C[fit]).transform(C).astype(np.float64)


def prepare(data: dict, pre_folds: int) -> dict:
    """Split the folds into the pretraining folds (the first `pre_folds`) and the study folds; project both states."""
    folds = np.sort(np.unique(data['fold']))
    pre = np.isin(data['fold'], folds[:pre_folds])
    Za, Zb = project(data['Xa'], pre), project(data['Xb'], pre)
    study = ~pre
    pos = np.full(len(pre), -1)
    pos[study] = np.arange(study.sum())
    dn = pos[data['donors'][study]]
    if (dn < 0).any():                                   # a donor shares its recipient's fold, so this cannot happen
        raise ValueError('a study stay has a donor in the pretraining folds')
    return dict(modset=data['modset'], note_model=data['note_model'], signal_model=data['signal_model'],
                Zat=Za[pre], Zbt=Zb[pre], yt=data['y'][pre],
                Za=Za[study], Zb=Zb[study], y=data['y'][study], folds=data['fold'][study], donors=dn,
                n_pre=int(pre.sum()), n_study=int(study.sum()))


# ── the black box and M-BLEND on it (trained_fusion.py, with real states) ────────────────────────────────────────
def hidden(net, Z):
    A = Z
    for W, b in zip(net.coefs_[:-1], net.intercepts_[:-1]):
        A = np.maximum(A @ W + b, 0)
    return A


def logit_out(net, Z):
    return (hidden(net, Z) @ net.coefs_[-1] + net.intercepts_[-1]).ravel()


def probe_scores(y, folds, X, X_cf=None):
    """Cross-fitted log-odds from the study's probe over the study folds; X_cf (n x J x D), when given, is scored by
    the frozen probe of each stay's fold."""
    make = probe_estimator('Logistic regression', LogisticRegression(C=0.1, max_iter=2000), 0)
    out = np.full(len(y), np.nan)
    out_cf = None if X_cf is None else np.full(X_cf.shape[:2], np.nan)
    logit = lambda p: np.log(np.clip(p, 1e-9, 1 - 1e-9)) - np.log1p(-np.clip(p, 1e-9, 1 - 1e-9))
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        est = make(int(tr.sum()), X.shape[1]).fit(X[tr], y[tr])
        out[te] = logit(est.predict_proba(X[te])[:, 1])
        if X_cf is not None:
            Z = X_cf[te].reshape(-1, X.shape[1])
            out_cf[te] = logit(est.predict_proba(Z)[:, 1]).reshape(-1, X_cf.shape[1])
    return out, out_cf


def evidence_direction(Z, y) -> tuple:
    """A logistic regression of the outcome on a state: its log-odds and the step of DELTA log-odds along its
    coefficient (the stand-in for the simulated evidence direction of trained_fusion.py)."""
    lr = LogisticRegression(C=0.1, max_iter=2000).fit(Z, y)
    beta = lr.coef_[0]
    return lr.decision_function(Z), DELTA * beta / max(float(beta @ beta), 1e-12)


def one(mode: str, dose: float, rep: int, P: dict) -> dict:
    warnings.filterwarnings('ignore')
    name = f'{P["modset"]}:{P["note_model"]}+{P["signal_model"]}'
    rng = np.random.default_rng(zlib.crc32(repr(('mixed', name, mode, dose, rep)).encode()))
    w = dose
    noise = lambda shape: rng.normal(0, MIX_NOISE, shape)
    if mode.startswith('corrupt'):
        joint = lambda Ha, Hb: np.concatenate(np.broadcast_arrays(Ha, Hb), axis=-1)
    else:
        joint = lambda Ha, Hb: w * Ha + (1 - w) * Hb + noise(np.broadcast(Ha, Hb).shape)

    # pretraining folds: the black box is fitted here and then frozen
    Hat, Hbt, yt = P['Zat'], P['Zbt'], P['yt']
    mean_a, mean_b = Hat.mean(0), Hbt.mean(0)
    net = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, learning_rate_init=1e-3, random_state=rep)
    nt = len(yt)
    for _ in range(EPOCHS):                                      # every mode: the same fixed number of epochs
        Ha_c, Hb_c = Hat.copy(), Hbt.copy()
        if mode.startswith('corrupt'):
            bad = rng.random(nt) < dose                          # fresh corruption every epoch
            if mode == 'corrupt':                                # the signal: another random stay's, undetectable
                Hb_c[bad] = Hbt[rng.integers(0, nt, bad.sum())]
            else:                                                # corrupt_note: the note, likewise
                Ha_c[bad] = Hat[rng.integers(0, nt, bad.sum())]
        net.partial_fit(joint(Ha_c, Hb_c), yt, classes=[0, 1])

    # study folds (clean inputs), read through the frozen network
    Ha, Hb, y, folds, donors = P['Za'], P['Zb'], P['y'], P['folds'], P['donors']
    n, J = donors.shape
    Z = joint(Ha, Hb)
    he = hidden(net, Z)                                          # early fusion: both modalities
    if mode == 'attention':                                      # renormalised: alone, a modality has weight 1
        ha, hb = hidden(net, Ha + noise(Ha.shape)), hidden(net, Hb + noise(Hb.shape))
    else:                                                        # the other modality at its pretraining mean
        ha, hb = hidden(net, joint(Ha, mean_b[None, :])), hidden(net, joint(mean_a[None, :], Hb))
    Zcf = joint(Ha[donors], Hb[:, None, :])
    he_cf = hidden(net, Zcf.reshape(n * J, -1)).reshape(n, J, -1)
    pa, pa_d = probe_scores(y, folds, ha, ha[donors])
    pb, pb_d = probe_scores(y, folds, hb, hb[donors])
    pe, pe_cf = probe_scores(y, folds, he, he_cf)
    c = fusion_curve(y, pa, pb, WS, a_cf=pa_d)
    d = ds(y, pe, pe_cf)

    # white box: the network's own sensitivity to each modality, per unit of that modality's calibrated log-odds
    la, step_a = evidence_direction(Ha, y)
    lb, step_b = evidence_direction(Hb, y)
    if mode.startswith('corrupt'):
        da, db = np.r_[step_a, np.zeros(Ha.shape[1])], np.r_[np.zeros(Hb.shape[1]), step_b]
    else:
        da, db = w * step_a, (1 - w) * step_b
    s0 = logit_out(net, Z)
    ga, gb = (logit_out(net, Z + da) - s0) / DELTA, (logit_out(net, Z + db) - s0) / DELTA
    w_grad_raw = float(np.mean(np.abs(ga)) / (np.mean(np.abs(ga)) + np.mean(np.abs(gb))))
    ka, kb = np.polyfit(la, pa, 1)[0], np.polyfit(lb, pb, 1)[0]
    sa, sb = np.mean(np.abs(ga)) / ka, np.mean(np.abs(gb)) / kb
    head = lambda H: (H @ net.coefs_[-1] + net.intercepts_[-1])[..., 0]
    move_a = np.mean(np.abs(head(he_cf) - s0[:, None])) / np.mean(np.abs(pa_d - pa[:, None]))
    Zcf_b = joint(Ha[:, None, :], Hb[donors])
    move_b = (np.mean(np.abs(logit_out(net, Zcf_b.reshape(n * J, -1)).reshape(n, J) - s0[:, None]))
              / np.mean(np.abs(pb_d - pb[:, None])))
    st = LogisticRegression(C=1e6, max_iter=2000).fit(np.c_[pa, pb], y).coef_[0]
    return dict(pair=name, modset=P['modset'], note_model=P['note_model'], signal_model=P['signal_model'],
                mode=mode, dose=dose, rep=rep, n_pre=P['n_pre'], n_study=P['n_study'],
                w_hat=read_w(WS, c, d), w_grad=float(sa / (sa + sb)), w_grad_raw=w_grad_raw,
                w_swap=float(move_a / (move_a + move_b)),
                w_mle=float(st[0] / st.sum()) if (st > 0).all() else np.nan,
                identifiable=identifiable(WS, c), ds_model=d,
                auroc_model=roc_auc_score(y, pe), auroc_a=roc_auc_score(y, pa), auroc_b=roc_auc_score(y, pb),
                auroc_net=roc_auc_score(y, s0), **{f'c_{v:.2f}': float(x) for v, x in zip(WS, c)})


# ── summary and figure ───────────────────────────────────────────────────────────────────────────────────────────
def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Per pair and mode: Spearman of w-hat with the dose, the mean gap to each white-box truth, the share of
    identifiable black boxes and the mean AUROCs."""
    rows = []
    for (p, m), g in df.groupby(['pair', 'mode'], sort=False):
        ok = g[g.identifiable.astype(bool)]
        r = dict(pair=p, modset=g.modset.iloc[0], mode=m, runs=len(g), identifiable=float(g.identifiable.mean()),
                 rho_dose=spearmanr(ok.dose, ok.w_hat).statistic if len(ok) > 2 else np.nan,
                 mae_w_set=float(np.mean(np.abs(ok.w_hat - ok.dose))) if m == 'attention' else np.nan,
                 r_w_set=np.corrcoef(ok.dose, ok.w_hat)[0, 1] if m == 'attention' and len(ok) > 2 else np.nan,
                 mae_w_grad=float(np.mean(np.abs(ok.w_hat - ok.w_grad))),
                 mae_w_swap=float(np.mean(np.abs(ok.w_hat - ok.w_swap))),
                 rho_w_grad=spearmanr(ok.w_hat, ok.w_grad).statistic if len(ok) > 2 else np.nan,
                 rho_w_swap=spearmanr(ok.w_hat, ok.w_swap).statistic if len(ok) > 2 else np.nan,
                 auroc_model=g.auroc_model.mean(), auroc_a=g.auroc_a.mean(), auroc_b=g.auroc_b.mean(),
                 auroc_net=g.auroc_net.mean(), n_pre=int(g.n_pre.iloc[0]), n_study=int(g.n_study.iloc[0]))
        rows.append(r)
    return pd.DataFrame(rows)


def chart(df: pd.DataFrame):
    """One row per pair: (a) attention, w-hat against the set weight; (b) corrupt and (c) corrupt_note, w-hat against
    the dose with the swap share and the stacked weight (mean +- SD over the replicates)."""
    pairs = list(dict.fromkeys(df.pair))
    modes = [m for m in ('attention', 'corrupt', 'corrupt_note') if m in set(df['mode'])]
    fig, axes = plt.subplots(len(pairs), len(modes), figsize=(3.1 * len(modes), 2.6 * len(pairs)), squeeze=False)
    for i, p in enumerate(pairs):
        for j, m in enumerate(modes):
            ax = axes[i, j]
            g = df[(df.pair == p) & (df['mode'] == m) & df.identifiable.astype(bool)]
            s = g.groupby('dose')[['w_hat', 'w_swap', 'w_mle']].agg(['mean', 'std'])
            x = s.index.to_numpy()
            for col, colour, lab in (('w_hat', '#1f4e79', r'$\hat w$ (M-BLEND)'), ('w_swap', '#c0504d', 'swap share'),
                                     ('w_mle', '#7f7f7f', 'stacked weight')):
                ax.errorbar(x, s[(col, 'mean')], yerr=s[(col, 'std')], color=colour, marker='o', ms=3, lw=1,
                            capsize=2, label=lab)
            if m == 'attention':
                ax.plot([0, 1], [0, 1], ls=':', color='#999999', lw=.8)
                ax.set_xlabel('set weight w on the note')
            else:
                ax.axhline(.5, ls=':', color='#999999', lw=.8)
                ax.set_xlabel('share of stays with the ' + ('signal' if m == 'corrupt' else 'note') + ' corrupted')
            ax.set_ylim(-.02, 1.02)
            ax.set_ylabel('weight on the note')
            g0 = df[(df.pair == p) & (df['mode'] == m)]
            ax.set_title(f'{p.split(":")[0]}: note {label(g0.note_model.iloc[0])}, signal '
                         f'{label(g0.signal_model.iloc[0])}\n{m}; identifiable {g0.identifiable.mean():.0%}',
                         fontsize=7.5, loc='left')
            ax.tick_params(labelsize=7)
            ax.spines[['top', 'right']].set_visible(False)
            if i == 0 and j == 0:
                ax.legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    return fig


def record(cfg, out: str, a, pairs):
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    git = lambda *x: subprocess.run(['git', '-C', root, *x], capture_output=True, text=True).stdout.strip()
    libs = {}
    for lib in ('numpy', 'pandas', 'scipy', 'scikit-learn', 'joblib'):
        try:
            from importlib.metadata import version
            libs[lib] = version(lib)
        except Exception:
            libs[lib] = None
    rec = dict(settings=dataclasses.asdict(cfg), pairs=list(pairs), modes=a.modes.split(','), reps=a.reps,
               pre_folds=a.pre_folds, components=D, mix_noise=MIX_NOISE, epochs=EPOCHS, doses=DOSES,
               commit=git('rev-parse', 'HEAD') or None, uncommitted=bool(git('status', '--porcelain', 'mmd')),
               python=platform.python_version(), libraries=libs)
    fsio.write_json(rec, f'{out}/mixed_models_settings.json')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cohort', default=None, help='cohort version (default from mmd.toml)')
    p.add_argument('--pairs', default=','.join(PAIRS), help='modset:note_model+signal_model, comma list')
    p.add_argument('--modes', default='attention,corrupt,corrupt_note')
    p.add_argument('--reps', type=int, default=20)
    p.add_argument('--pre-folds', type=int, default=2, help='folds the black box is trained on; the rest is the study')
    p.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument('--out', default=RESULTS, help='a local folder or gs:// path; nothing else is written')
    p.add_argument('--smoke', action='store_true', help='the first pair, one run per mode at a middle dose')
    a = p.parse_args()
    cfg = load(cohort_version=a.cohort)
    pairs = [parse_pair(s) for s in a.pairs.split(',')]
    modes = a.modes.split(',')
    if a.smoke:
        pairs = pairs[:1]
    fsio.makedirs(a.out)
    record(cfg, a.out, a, [f'{m}:{x}+{y}' for m, x, y in pairs])
    t = time.time()
    loaded = Parallel(n_jobs=len(pairs), prefer='threads')(          # network-bound: the pairs load side by side
        delayed(load_pair)(cfg, modset, na, nb, cfg.analysis_level) for modset, na, nb in pairs)
    prepared = {f'{d["modset"]}:{d["note_model"]}+{d["signal_model"]}': prepare(d, a.pre_folds) for d in loaded}
    log(f'{len(pairs)} pairs loaded and projected in {(time.time() - t) / 60:.1f} min')
    if a.smoke:
        P = next(iter(prepared.values()))
        for m in modes:
            t = time.time()
            r = one(m, DOSES[m][len(DOSES[m]) // 2], 0, P)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if not k.startswith('c_')},
                  f'{time.time() - t:.0f}s', flush=True)
        return
    todo = [(m, dz, r, name) for name in prepared for m in modes for dz in DOSES[m] for r in range(a.reps)]
    t0 = time.time()
    log(f'{len(todo)} black boxes on {a.jobs} workers')
    df = pd.DataFrame(Parallel(n_jobs=a.jobs, verbose=2)(delayed(one)(m, dz, r, prepared[name])
                                                         for m, dz, r, name in todo))
    fsio.write_csv(df, f'{a.out}/mixed_models_runs.csv')
    s = summarise(df)
    fsio.write_csv(s.round(4), f'{a.out}/mixed_models_summary.csv')
    print('saved', fsio.savefig(chart(df), f'{a.out}/fig_mixed_models.png', dpi=200))
    log(f'{len(df)} black boxes in {(time.time() - t0) / 60:.1f} min; identifiable {df.identifiable.mean():.0%}')
    pd.set_option('display.width', 220)
    print(s.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
