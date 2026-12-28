"""Intervals of w-hat and of DS under a patient bootstrap that also resamples the swap donors.

A donor is a patient too, and is reused by several recipients, so a bootstrap over recipients alone can be too
narrow. Two outcome-stratified schemes, as case weights on the full-sample scores (no refitting):

    patient           recipients resampled; each swap pair moves with its recipient
    patient+donor     the pair weight is also multiplied by its donor's bootstrap weight

Reports, per model and scheme, the AUROC, the mean swapped AUROC, the numerator and denominator of DS, DS, w-hat and
the denominator of the excess-DS ratio, DS(note only) - DS(equal weights), each with a 95% interval; and the
resampling units (stays, patients, pairs, donor reuse).

    python modality_eda/measure/resampling.py --cohort v2 [--state answer] [--n-boot 1500] [--jobs 8] [--out DIR]
    -> resampling.csv, resampling_units.csv, resampling.png; cache/ (one table per model)
"""
import argparse
import sys
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # the repository root
from modality_eda.common import folder, label  # noqa: E402
from mmd import fsio  # noqa: E402
from mmd.analysis import common  # noqa: E402
from mmd.config import load  # noqa: E402

SCHEMES = (('patient', '#2E6FBA', .12), ('patient+donor', '#D9822B', -.12))


def wauc(y, s, w) -> float:
    """AUROC with case weights (ties count one half)."""
    pos = y == 1
    sp, wp, sn, wn = s[pos], w[pos], s[~pos], w[~pos]
    o = np.argsort(sn, kind='mergesort')
    sn, wn = sn[o], wn[o]
    cw = np.concatenate([[0.], np.cumsum(wn)])
    lo, hi = np.searchsorted(sn, sp, 'left'), np.searchsorted(sn, sp, 'right')
    return float(np.sum(wp * (cw[lo] + .5 * (cw[hi] - cw[lo]))) / (wp.sum() * wn.sum()))


def parts(y, ref, cf, w_rec, w_pair) -> tuple:
    """(AUROC, mean swapped AUROC, numerator, denominator, DS) with recipient and pair weights."""
    a = wauc(y, ref, w_rec)
    sw = np.mean([wauc(y, cf[:, j], w_pair[:, j]) for j in range(cf.shape[1])])
    return a, sw, a - sw, a - .5, (a - sw) / (a - .5)


def estimate(s, ws, w_rec, w_pair) -> dict:
    """Every reported quantity of one model under one set of weights."""
    y, first = s.y, s.first
    a, sw, num, den, d = parts(y, s.joint, s.joint_cf[first], w_rec, w_pair)
    N, S, Nd = s.first_only, s.second_only, s.donor[first]
    curve = np.array([parts(y, w * N + (1 - w) * S, w * Nd + (1 - w) * S[:, None], w_rec, w_pair)[4] for w in ws])
    ok = common.identifiable(ws, curve)
    c1, c5 = curve[-1], curve[np.isclose(ws, .5)][0]
    return dict(auroc=a, auroc_swapped=sw, numerator=num, denominator=den, ds=d, ds_note_only=c1, ds_balanced=c5,
                excess_ds_den=c1 - c5, excess_ds=(d - c5) / (c1 - c5),
                w_hat=common.read_w(ws, np.maximum.accumulate(curve), d) if ok else np.nan)


def one_model(cohort, modset, model, state, n_boot, path) -> tuple:
    """(per-scheme rows, resampling units) of one model; cached at `path`."""
    cfg = load(cohort_version=cohort)
    s = common.Saved(cfg, model, modset, state)
    d = cfg.cohort_of(modset).cohort_dir(modset)
    coh = fsio.read_parquet(f'{d}/cohort_L3.parquet').set_index('stay_id')
    plan = fsio.read_csv(f'{d}/donor_plan_{modset}_L3.csv')
    plan = plan[(plan.family == 'counterfactual') & (plan.draw < cfg.n_draws_model) & plan.recipient.isin(s.stays)]
    D = plan.pivot(index='recipient', columns='draw', values='donor').reindex(s.stays).to_numpy()
    at = pd.Series(np.arange(len(s.stays)), index=s.stays).reindex(D.ravel()).to_numpy().reshape(D.shape)
    uses = pd.Series(D.ravel()).value_counts()
    units = dict(modset=modset, model=model, stays=len(s.stays), patients=coh.subject_id.reindex(s.stays).nunique(),
                 pairs=int(np.isfinite(D).sum()), distinct_donors=len(uses), donor_uses_mean=uses.mean(),
                 donor_uses_max=int(uses.max()), donors_outside=int(np.isnan(at).sum()))
    if fsio.exists(path):
        return fsio.read_csv(path), units
    ws = common.w_grid(.05)
    point = estimate(s, ws, np.ones(len(s.y)), np.ones(D.shape))
    rng = np.random.default_rng(0)
    pos, neg = np.flatnonzero(s.y == 1), np.flatnonzero(s.y == 0)
    boots = {name: [] for name, _, _ in SCHEMES}
    for _ in range(n_boot):
        W = (np.bincount(rng.choice(pos, len(pos)), minlength=len(s.y)) +
             np.bincount(rng.choice(neg, len(neg)), minlength=len(s.y))).astype(float)
        rec = np.repeat(W[:, None], D.shape[1], 1)
        donor = np.where(np.isnan(at), 1., W[np.nan_to_num(at, nan=0).astype(int)])
        boots['patient'].append(estimate(s, ws, W, rec))
        boots['patient+donor'].append(estimate(s, ws, W, rec * donor))
    rows = []
    for name, b in boots.items():
        b = pd.DataFrame(b)
        r = dict(modset=modset, model=model, scheme=name, w_hat_unidentified=float(b.w_hat.isna().mean()))
        for k, v in point.items():
            lo, hi = np.nanpercentile(b[k], [2.5, 97.5])
            r.update({k: v, f'{k}_lo': lo, f'{k}_hi': hi})
        rows.append(r)
    t = pd.DataFrame(rows)
    fsio.write_csv(t, path)
    print(f'{model}: done', flush=True)
    return t, units


def chart(t: pd.DataFrame):
    """a: w-hat with its interval under each scheme; b: DS(note only) - DS(balanced late fusion), the denominator
    of the DS ratio that places the model against the balanced reference."""
    order = list(dict.fromkeys(t.model))
    ys = np.arange(len(order))[::-1]
    fig, ax = plt.subplots(1, 2, figsize=(9, .28 * len(order) + 1.6))
    for name, col, off in SCHEMES:
        d = t[t.scheme == name].set_index('model').reindex(order)
        for a_, k in ((ax[0], 'w_hat'), (ax[1], 'excess_ds_den')):
            err = np.clip([d[k] - d[f'{k}_lo'], d[f'{k}_hi'] - d[k]], 0, None)
            a_.errorbar(d[k], ys + off, xerr=err, fmt='o', ms=3, color=col, lw=1, label=f'{name} bootstrap')
    for a_ in ax:
        a_.set_yticks(ys, [label(m) for m in order])
    ax[0].axvline(.5, color='#bbbbbb', lw=.7, ls=':')
    ax[1].axvline(0, color='#bbbbbb', lw=.7, ls=':')
    ax[0].set_xlabel('effective note weight $\\hat w$')
    ax[0].set_title('a  $\\hat w$, recipients vs recipients + donors resampled', loc='left', fontsize=7.5)
    ax[1].set_xlabel('DS(note only) − DS(balanced late fusion)')
    ax[1].set_title('b  Note-only DS above the balanced reference', loc='left', fontsize=7.5)
    ax[0].legend(fontsize=6.5, loc='upper center', bbox_to_anchor=(.5, -.12), ncol=2)
    fig.tight_layout()
    return fig


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cohort', default=None, help='cohort version (default from mmd.toml)')
    p.add_argument('--state', default=None, help='default: analysis.state in mmd.toml')
    p.add_argument('--models', default='', help='comma list (default: each set\'s models with saved scores)')
    p.add_argument('--n-boot', type=int, default=1500)
    p.add_argument('--jobs', type=int, default=os.cpu_count() // 2)
    p.add_argument('--out', default=None, help='default: validation/ in the state\'s analysis folder')
    a = p.parse_args()
    cfg = load(cohort_version=a.cohort)
    state = a.state or cfg.analysis_state
    out = a.out or f'{folder(cfg, state)}/validation'
    given = [m for m in a.models.split(',') if m] or None
    work = [(ms, m) for ms in cfg.analysis_modsets for m in common.models(ms, given, cfg)]
    # spawn, not fork: the parent has already opened the gs:// file system, which a forked worker cannot reuse
    with ProcessPoolExecutor(min(a.jobs, len(work)), mp_context=multiprocessing.get_context('spawn')) as ex:
        res = list(ex.map(one_model, *zip(*[(a.cohort, ms, m, state, a.n_boot, f'{out}/cache/{ms}__{m}.csv')
                                            for ms, m in work])))
    t = pd.concat([r[0] for r in res], ignore_index=True)
    units = pd.DataFrame([r[1] for r in res])
    t['w_hat_width'] = t.w_hat_hi - t.w_hat_lo
    t['denominator_excludes_0'] = t.denominator_lo > 0
    t['excess_ds_den_excludes_0'] = t.excess_ds_den_lo > 0
    fsio.write_csv(t.round(4), f'{out}/resampling.csv')
    fsio.write_csv(units.round(2), f'{out}/resampling_units.csv')
    print('saved', fsio.savefig(chart(t), f'{out}/resampling.png', dpi=200))
    pd.set_option('display.width', 200)
    print(units.to_string(index=False))
    print(t[['model', 'scheme', 'w_hat', 'w_hat_lo', 'w_hat_hi', 'denominator', 'denominator_lo', 'excess_ds_den',
             'excess_ds_den_lo']].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
