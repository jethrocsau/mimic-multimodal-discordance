"""Audit vs held-out performance (Figure 3): does a model's weight on the first modality, measured on training folds
only, predict how it does on unseen patients whose real inputs conflict? For a two-modality set with modalities first
and second (common.pair: the note first when the set has one), each outer fold refits every probe inside the other
folds (nested cross-fitting). On those training folds the late fusions w * first-only + (1 - w) * second-only trace a
DS curve under a swap of the first modality; the curves and the model's DS are averaged over folds and read as the
model's effective weight w-hat (common.read_w), and its multimodal bias (the paper's term) Δw = w-hat - w_ref against
0.5 (balanced reference) or the stacked late fusion's weight on the same curve (MLE reference; columns excess_*). A
weight is read only when the curve's DS at w = 0, 0.5 and 1 rises in every fold. The held-out fold is split, using
first-only and second-only calls from the set's other models, into patients whose first modality is misleading, whose
second is, or whose calls agree (a negative control), and the model's held-out AUROC in each is compared with the
bias by Spearman correlation, overall, within each set, with each model left out and per fold. Two checks without
the groups' selection on the outcome (Figure S4): the model's AUROC minus that of its own late fusion in each group,
and the first modality's share of a least-squares fit of the model's held-out log-odds on its first-only and
second-only log-odds over all held-out patients with their real inputs.

    nested(cfg, zoo, model, modset, state, stays)   the nested scores (cached in <zoo>/audit_cache/...)
    evaluate(cfg, modset, state)                    per model and fold: weights, curves and held-out AUROCs
    stats(t, pf)                                    Spearman correlations of each bias with each held-out measure
    chart(t, st, baseline, bars)                    Figure 3: one panel per patient group (bars: supplement)
    figures(t, st, clf)                             Figure 3, its version with intervals, Figure S4
    chart_selection(t, st, baseline)                Figure S4: early minus late fusion per group; the real-input share
    report(cfg, modsets, out, state)                -> audit.csv, audit_folds.csv, audit_curves.csv, audit_stats.csv,
                                                       fig3a_balanced.png, fig3b_weighted.png (and *_bars.png),
                                                       figS4_selection.png
                                                       (`mmd audit`)
"""
import time
from typing import Iterable, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, roc_curve

from .. import fsio
from . import discordance as DC
from .common import (LR, REF_FUSION, REF_NAME, STATES, Saved, bias_label, clf_of, auroc_ci, boot_index, ds,
                     fusion_curve, identifiable, label, mod_name, models as set_models, paired_ci, pair, place_labels,
                     free_corner, read_w, regression_share, set_colour, set_label, stacked, style, tier_folds, w_grid)
from .probe import default_classifiers

UNIMODAL = ['note', 'signal', 'note_donor']      # cache columns: first-only, second-only, the donor's first-only


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def probe_clf(cfg, state: str) -> str:
    """The classifier the nested probes are refitted with: cfg.probe_clf, or logistic regression for the 'output'
    state, whose answer log-odds are recalibrated rather than probed."""
    return LR if state == 'output' else clf_of(state, cfg)


def cache_dir(cfg, state: str) -> str:
    """<zoo>/audit_cache/[<late fusion>/]<state>[_pca<width>][_<classifier>]: the late fusion when it is not
    prefusion, the probes' PCA width when they use one and the classifier when it is not logistic regression, so
    caches of other settings are never read."""
    late = getattr(cfg, 'late_fusion', 'prefusion')
    pca = f'_pca{cfg.pca_dim}' if getattr(cfg, 'pca_dim', 0) else ''
    clf = probe_clf(cfg, state)
    tag = '' if clf == LR else '_' + clf.lower().replace(' ', '-')
    return f'{cfg.zoo_dir()}/audit_cache/{"" if late == "prefusion" else late + "/"}{state}{pca}{tag}'


def cache_path(cfg, model: str, modset: str, state: str) -> str:
    return f'{cache_dir(cfg, state)}/{modset}__{model}.parquet'


def cohort_stays(cfg, modset: str, level: str = 'L3') -> set:
    c = fsio.read_parquet(f'{cfg.zoo_dir()}/discordance_cohort_{modset}.parquet')
    return set(c[c.level_id == level].stay_id)


def nested(cfg, zoo, model: str, modset: str, state: str, stays: set, level: str = 'L3') -> pd.DataFrame:
    """Per outer fold, the inner-cross-fitted log-odds on the training folds: one row per (outer, stay, draw of the
    first modality's swap) with y, joint, joint_cf and UNIMODAL. Cached under `cfg`'s results; computed from `zoo`'s
    stored runs when missing (the unimodal columns are taken from another state's cache when it has this model)."""
    path = cache_path(cfg, model, modset, state)
    if not fsio.exists(path):
        other = ([cache_path(cfg, model, modset, s) for s in STATES if s != state]   # prefusion: state-free probes
                 if getattr(cfg, 'late_fusion', 'prefusion') == 'prefusion' else [])
        _compute(zoo, model, modset, state, stays, level, next((p for p in other if fsio.exists(p)), None), path,
                 probe_clf(cfg, state))
    return fsio.read_parquet(path)


def _compute(zoo, model, modset, state, stays, level, reuse, path, clf=LR):
    t0 = time.time()
    d = zoo.discordance_data(model, modset, [level])
    tier = d.tiers[level]
    arms = d.arms[d.arms.stay_id.isin(stays)]
    first, second = pair(d.modset.mods)
    ref = arms[arms.arm == 'reference'].set_index('stay_id').record
    on = arms[(arms.arm == 'only') & (arms['mod'] == first)].set_index('stay_id').record
    os_ = arms[(arms.arm == 'only') & (arms['mod'] == second)].set_index('stay_id').record
    cf = arms[(arms.arm == 'counterfactual') & (arms['mod'] == first)][['stay_id', 'draw', 'record', 'donor_only']]
    spec = None if state == 'output' else next(s for s in d.adapter.readouts if s.name in STATES[state])
    own = getattr(zoo.cfg, 'late_fusion', 'prefusion') == 'own'    # the single-modality probes read the same state
    jrec = sorted(set(ref) | set(cf.record) | ((set(on) | set(cf.donor_only.dropna()) | set(os_)) if own else set()))
    log(f'{model}: loading the {state} state for {len(jrec):,} records'
        + ('' if reuse or own else ' + note-only states + encoder'))
    Xj = d.answer if state == 'output' else d.readout(spec, jrec)
    if own:
        Xn = Xs = Xj
    elif not reuse:
        Xn = d.readout(d.prompt_spec, sorted(set(on) | set(cf.donor_only.dropna())))
        Xs = d.encoder(sorted(set(os_)))
    log(f'{model}: loaded in {(time.time() - t0) / 60:.1f} min')
    clfs = default_classifiers()
    if clf not in clfs:
        raise ValueError(f'probe classifier {clf!r} is not available: {sorted(clfs)}')
    log(f'{model}: nested probes with {clf}')
    make = DC.probe_estimator(clf, clfs[clf], zoo.cfg.pca_dim)
    st = np.array(sorted(set(ref.index) & set(on.index) & set(os_.index)))
    f_all = tier.folds.loc[st].to_numpy()
    out = []
    for k in sorted(set(f_all)):
        A = st[f_all != k]
        yA, fA = tier.labels.loc[A].to_numpy(), tier.folds.loc[A].to_numpy()
        fit = lambda X, rec_fit, rec_pred, fold_pred: DC.crossfit(rec_fit, yA, fA, rec_pred, fold_pred, X, make)
        refA = ref.loc[A].to_numpy()
        c = cf[cf.stay_id.isin(set(A))]
        cf_fold = tier.folds.loc[c.stay_id].to_numpy()
        # the model track: a probe fitted on the audit folds' reference inputs, or (output) the model's own answer as is
        joint = (lambda rec, _f: Xj(rec)[:, 0].astype(float)) if state == 'output' else (lambda rec, f: fit(Xj, refA, rec, f))
        base = pd.DataFrame(dict(outer=k, stay_id=A, y=yA, joint=joint(refA, fA)))
        cfd = pd.DataFrame(dict(outer=k, stay_id=c.stay_id.to_numpy(), draw=c.draw.to_numpy(),
                                joint_cf=joint(c.record.to_numpy(), cf_fold)))
        if not reuse:
            base['note'] = fit(Xn, on.loc[A].to_numpy(), on.loc[A].to_numpy(), fA)
            base['signal'] = fit(Xs, os_.loc[A].to_numpy(), os_.loc[A].to_numpy(), fA)
            cfd['note_donor'] = fit(Xn, on.loc[A].to_numpy(), c.donor_only.to_numpy(), cf_fold)
        out.append(cfd.merge(base, on=['outer', 'stay_id'], how='left'))
        log(f'{model}: outer fold {k} done')
    res = pd.concat(out, ignore_index=True)
    if reuse:
        p = fsio.read_parquet(reuse)
        res = res.merge(p[['outer', 'stay_id', 'draw'] + UNIMODAL], on=['outer', 'stay_id', 'draw'], how='left')
        if res[UNIMODAL].isna().any().any():
            raise ValueError(f'{model}: {reuse} does not cover every audit row')
    fsio.write_parquet(res, path)
    log(f'{model}: finished in {(time.time() - t0) / 60:.1f} min')


def youden(y, s) -> float:
    f, t, th = roc_curve(y, s)
    return th[np.argmax(t - f)]


GROUPS = ('all', 'misleading', 'sig_misleading', 'agree')     # held-out patient groups (audit.csv auroc_<group>):
                                                                # all; the first modality misleading; the second; agree
BASELINES = ('balanced', 'weighted')
LATE = {'balanced': 'bench', 'weighted': 'wbench'}             # the late fusion each baseline compares the model with


def evaluate(cfg, modset: str, state: str, models=None, n_boot: int = 1000, level: str = 'L3',
             w_step: float = .05) -> tuple:
    """(per model, per fold, curves) for one set whose models are all cached. Per outer fold: the late-fusion curve,
    the model's and the stacked late fusion's DS and the weights read from them on the training folds; the held-out
    AUROC in each patient group. Per model: the curves and DS averaged over folds and read once, the range of the
    per-fold w-hat, the held-out AUROCs pooled over folds with 95% bootstrap intervals, the model's AUROC minus that
    of each late fusion in each group (gap_<baseline>_<group>, paired bootstrap) and the first modality's
    regression share on the real held-out inputs (first_share_real)."""
    ws = w_grid(w_step)
    models = set_models(modset, models, cfg)
    nest = {m: fsio.read_parquet(cache_path(cfg, m, modset, state)) for m in models}
    saved = {m: Saved(cfg, m, modset, state, level) for m in models}
    common = sorted(set.intersection(*[set(s.stays) for s in saved.values()]))
    fold_of = tier_folds(cfg, modset, level)
    folds = fold_of.loc[common]
    labels = saved[models[0]].series('y')
    S = {m: {k: s.series(k) for k in ('joint', 'first_only', 'second_only', 'bench', 'wbench')}
         for m, s in saved.items()}
    keep = ('y', 's', 'bench', 'wbench', 'first_only', 'second_only', 'misleading', 'sig_misleading', 'agree')
    per_fold, curves, pooled = [], [], {m: {k: [] for k in keep} for m in models}
    for k in sorted(folds.unique()):
        aud = {m: nest[m][nest[m].outer == k] for m in models}
        A = sorted(set.intersection(*[set(a.stay_id) for a in aud.values()]))
        base = {m: a.drop_duplicates('stay_id').set_index('stay_id').loc[A] for m, a in aud.items()}
        yA = base[models[0]].y.to_numpy()
        T = folds.index[folds.to_numpy() == k]
        yT = labels.loc[T].to_numpy().astype(int)
        avg = lambda ms_, key, idx: np.mean([S[o][key].loc[idx].to_numpy() for o in ms_], axis=0)
        for m in models:
            others = [o for o in models if o != m]
            # the other models' first-only and second-only calls, at Youden cut-offs from the training folds
            pa = avg(others, 'first_only', T) > youden(yA, np.mean([base[o].note.to_numpy() for o in others], axis=0))
            pb = avg(others, 'second_only', T) > youden(yA, np.mean([base[o].signal.to_numpy() for o in others], axis=0))
            truth = yT.astype(bool)
            mask = dict(all=np.ones(len(yT), bool), misleading=(pa != pb) & (pa != truth),
                        sig_misleading=(pa != pb) & (pb != truth), agree=pa == pb)
            a, b = aud[m], base[m]
            piv = lambda col: a.pivot_table(index='stay_id', columns='draw', values=col).loc[A].to_numpy()
            fa, fb, da = b.note.to_numpy(), b.signal.to_numpy(), piv('note_donor')
            curve = fusion_curve(yA, fa, fb, ws, a_cf=da)
            d_m = ds(yA, b.joint.to_numpy(), piv('joint_cf'))
            wl, (wl_cf,), _ = stacked(yA, fold_of.loc[A].to_numpy(), np.column_stack([fa, fb]),
                                      np.stack([da, np.repeat(fb[:, None], da.shape[1], 1)], -1))
            d_st = ds(yA, wl, wl_cf)
            wh, wst = read_w(ws, curve, d_m), read_w(ws, curve, d_st)
            curves += [dict(modset=modset, model=m, fold=k, w=w, ds=d) for w, d in zip(ws, curve)]
            sc = S[m]['joint'].loc[T].to_numpy()
            sub = lambda g: roc_auc_score(yT[mask[g]], sc[mask[g]]) if len(set(yT[mask[g]])) == 2 else np.nan
            per_fold.append(dict(modset=modset, model=m, label=label(m), fold=k, ds=d_m, ds_stack=d_st,
                                 identifiable=identifiable(ws, curve), w_hat=wh, w_stack=wst,
                                 excess_balanced=wh - .5, excess_weighted=wh - wst, n_test=len(T),
                                 **{f'n_{g}': int(mask[g].sum()) for g in GROUPS if g != 'all'},
                                 **{f'auroc_{g}': sub(g) for g in GROUPS}))
            p = pooled[m]
            p['y'].append(yT)
            p['s'].append(sc)
            for key in ('bench', 'wbench', 'first_only', 'second_only'):
                p[key].append(S[m][key].loc[T].to_numpy())
            for g in GROUPS[1:]:
                p[g].append(mask[g])
    pf, cv = pd.DataFrame(per_fold), pd.DataFrame(curves)
    rows = []
    for m in models:
        f = pf[pf.model == m]
        c = cv[cv.model == m].groupby('w').ds.mean()
        ok = bool(f.identifiable.all())
        na = lambda v: float(v) if ok else np.nan
        wh, wst = read_w(c.index, c.to_numpy(), f.ds.mean()), read_w(c.index, c.to_numpy(), f.ds_stack.mean())
        r = dict(modset=modset, model=m, label=label(m), state=state, readout=saved[m].readout, level_id=level,
                 first=saved[m].first, second=saved[m].second, n_folds=len(f), identifiable=ok, ds=f.ds.mean(),
                 ds_stack=f.ds_stack.mean(), w_hat=na(wh), w_hat_min=na(f.w_hat.min()), w_hat_max=na(f.w_hat.max()),
                 w_stack=na(wst), excess_balanced=na(wh - .5), excess_weighted=na(wh - wst))
        p = {k: np.concatenate(v) for k, v in pooled[m].items()}
        y, s = p['y'], p['s']
        for g in GROUPS:
            msk = np.ones(len(y), bool) if g == 'all' else p[g]
            a_, lo, hi = auroc_ci(y[msk], s[msk], n_boot)
            r.update({f'auroc_{g}': a_, f'auroc_{g}_lo': lo, f'auroc_{g}_hi': hi, f'n_{g}': int(msk.sum()),
                      f'deaths_{g}': int(y[msk].sum())})
            idx = boot_index(y[msk], n_boot)
            for b in BASELINES:
                late = p[LATE[b]][msk]
                gap, glo, ghi = paired_ci(y[msk], s[msk], late, idx)
                r.update({f'auroc_late_{b}_{g}': roc_auc_score(y[msk], late), f'gap_{b}_{g}': gap,
                          f'gap_{b}_{g}_lo': glo, f'gap_{b}_{g}_hi': ghi})
        fa, fb = p['first_only'], p['second_only']
        sh = [regression_share(s[i], fa[i], fb[i]) for i in boot_index(y, n_boot)]
        r.update(first_share_real=regression_share(s, fa, fb), first_share_real_lo=np.percentile(sh, 2.5),
                 first_share_real_hi=np.percentile(sh, 97.5))
        rows.append(r)
    return pd.DataFrame(rows), pf, cv


def _spear(x, y) -> tuple:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return np.nan, np.nan
    r = spearmanr(x[ok], y[ok])
    return float(r.statistic), float(r.pvalue)


def held_out(baseline: str) -> list:
    """The held-out measures each bias Δw is correlated with: the AUROC in each patient group (Figure 3), the
    model's AUROC minus its late fusion's in each group and the real-input share (Figure S4)."""
    return ([f'auroc_{g}' for g in GROUPS[1:]] + [f'gap_{baseline}_{g}' for g in GROUPS[1:]]
            + ['first_share_real'])


def stats(t: pd.DataFrame, pf: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation of each bias Δw with each held-out measure, over the identifiable models: overall,
    within each set, with each model left out (range), and per fold (mean, and how many folds share its sign; for
    the group AUROCs, which are also computed per fold)."""
    k = t[t.identifiable.astype(bool)].reset_index(drop=True)
    f = pf[pf.model.isin(k.model)]
    out = []
    for b in BASELINES:
        x = f'excess_{b}'
        for y in held_out(b):
            rho, p = _spear(k[x], k[y])
            loo = [_spear(k[x].drop(i), k[y].drop(i))[0] for i in k.index]
            fr = np.array([_spear(ff[x], ff[y])[0] for _, ff in f.groupby('fold')]) if y in f else np.array([])
            fr = fr[np.isfinite(fr)]
            row = dict(baseline=b, x=x, y=y, rho=rho, p=p, n=len(k), rho_loo_min=np.nanmin(loo),
                       rho_loo_max=np.nanmax(loo), rho_fold_mean=fr.mean() if len(fr) else np.nan,
                       folds_same_sign=int(np.sum(np.sign(fr) == np.sign(fr.mean()))) if len(fr) else 0,
                       n_folds=len(fr))
            row.update({f'rho_{ms}': _spear(s[x], s[y])[0] for ms, s in k.groupby('modset', sort=False)})
            out.append(row)
    return pd.DataFrame(out)


def _stats_text(s) -> str:
    txt = (f'ρ = {s.rho:+.2f}  (p = {s.p:.3f}, {int(s.n)} models)\n'
           f'leave one model out: {s.rho_loo_min:+.2f} to {s.rho_loo_max:+.2f}')
    if int(s.n_folds):
        txt += f'\nper fold: {s.rho_fold_mean:+.2f}  ({int(s.folds_same_sign)}/{int(s.n_folds)} same sign)'
    return txt


def _stats_box(ax, s, at):
    ax.text(at[0], at[1], _stats_text(s), transform=ax.transAxes, ha='right', va=at[2], fontsize=7.5, color='#333333',
            bbox=dict(boxstyle='round,pad=.3', fc='white', ec='#dddddd'))


def _panel(ax, t, x, y, s, xlim, sets, place=None, at=(.98, .03, 'bottom'), bars=True):
    """One scatter of x (bars: range of w-hat over folds) against y (bars: its 95% interval) for the identifiable
    models, the others open at the right edge, a dashed least-squares line (illustration; the test is Spearman) and
    the statistics row s at `at`. place: label offsets per model (default offset for the others); None leaves the
    labels and the statistics to the caller (_finish). bars=False: the points only (the main-text Figure 3; the test
    uses the points only). -> the identifiable models."""
    k, u = t[t.identifiable.astype(bool)], t[~t.identifiable.astype(bool)]
    for _, r in k.iterrows():
        if bars:
            ax.errorbar(r[x], r[y], xerr=[[r.w_hat - r.w_hat_min], [r.w_hat_max - r.w_hat]],
                        yerr=[[r[y] - r[f'{y}_lo']], [r[f'{y}_hi'] - r[y]]], fmt='o', ms=9,
                        color=set_colour(r.modset, sets), mec='k', mew=.9, capsize=2, elinewidth=1, zorder=3)
        else:
            ax.plot(r[x], r[y], 'o', ms=9, color=set_colour(r.modset, sets), mec='k', mew=.9, zorder=3)
        if place is not None:
            dx, dy, ha = place.get(r.model, (6, 5, 'left'))
            ax.annotate(r.label, (r[x], r[y]), xytext=(dx, dy), textcoords='offset points', fontsize=7, ha=ha)
    for _, r in u.iterrows():
        ax.plot(xlim[1] - .17, r[y], 'o', ms=9, mfc='white', mec=set_colour(r.modset, sets), mew=1.6, zorder=3)
        ax.annotate(f'{r.label}\n(not identifiable)', (xlim[1] - .17, r[y]), xytext=(9, 0), textcoords='offset points',
                    fontsize=6.5, ha='left', va='center', color='#6b6b6b')
    if len(k) > 1:
        c = np.polyfit(k[x], k[y], 1)
        xs = np.linspace(k[x].min(), k[x].max(), 2)
        ax.plot(xs, np.polyval(c, xs), '--', color='grey', lw=1.1, zorder=1)
    if place is not None:
        _stats_box(ax, s, at)
    ax.axvline(0, color='#bbbbbb', lw=.8, ls=':')
    ax.set_xlim(*xlim)
    ax.tick_params(labelsize=8)
    return k


def _finish(panels, x):
    """For each (axes, identifiable models, y, statistics row) after the layout: the statistics in the emptier
    right-hand corner, then the model labels clear of the points and of each other."""
    for ax, k, y, s in panels:
        _stats_box(ax, s, free_corner(ax, k[x], k[y]))
        place_labels(ax, k[x].to_numpy(), k[y].to_numpy(), k.label)


def _xlim(t, x, bars: bool = True) -> tuple:
    k = t[t.identifiable.astype(bool)]
    lo = (k[x] - (k.w_hat - k.w_hat_min if bars else 0)).min() - .04
    hi = (k[x] + (k.w_hat_max - k.w_hat if bars else 0)).max() + .04
    if (~t.identifiable.astype(bool)).any():         # room for the open circles at the right edge
        hi += .3
    return min(-.04, lo), max(.04, hi)


def _ylim(t, y, ref: float, bars: bool = True) -> tuple:
    """The panel's own range: its points (and bars), and the reference line `ref`."""
    lo, hi = (t[f'{y}_lo'].min(), t[f'{y}_hi'].max()) if bars else (t[y].min(), t[y].max())
    pad = .05 * (hi - lo)
    return min(lo, ref) - pad, max(hi, ref) + pad


def _names(t) -> tuple:
    return mod_name(t['first'].iloc[0]), ' / '.join(dict.fromkeys(mod_name(m) for m in t['second']))


def _xlabel(t, baseline: str) -> str:
    n = _names(t)[0]
    return f'{bias_label(n, baseline)}, from training folds\n({REF_NAME[baseline]}; 0 = {REF_FUSION[baseline]})'


def _groups(t) -> tuple:
    n, signals = _names(t)
    return (('misleading', f'the {n} is wrong, the {signals} right'),
            ('sig_misleading', f'the {signals} is wrong, the {n} right'),
            ('agree', 'both point the same way (control)'))


def _caption(t, clf: str, extra: str = '', bars: bool = True) -> str:
    k = t[t.identifiable.astype(bool)]
    stays = ' and '.join(f'{int(g.n_all.iloc[0]):,} {set_label(ms)}' for ms, g in t.groupby('modset', sort=False))
    probe = ("the model's own yes / no log-odds" if t.state.iloc[0] == 'output'
             else f"{clf.lower()} on the model's {t.readout.iloc[0]}")
    return (f'Tier {t.level_id.iloc[0]} cohort (MIMIC-IV cardiac ICU stays), 1-year mortality; {stays} stays. Probe: '
            f'{probe}, {int(t.n_folds.iloc[0])}-fold cross-validation. x: from training folds only'
            + (' (bars: range over folds). y: held-out fold (bars: 95% bootstrap). ' if bars else
               '. y: held-out fold. ρ uses these points; intervals in the supplementary version. ')
            + f'{extra}ρ: Spearman, {len(k)} models. Open circle: not identifiable.')


def _legend(fig, sets):
    hs = [plt.Line2D([], [], marker='o', ls='', ms=9, color=set_colour(ms, sets), mec='k', label=set_label(ms))
          for ms in sets]
    fig.legend(handles=hs, loc='upper center', ncol=len(hs), frameon=False, fontsize=10)


def chart(t: pd.DataFrame, st: pd.DataFrame, baseline: str = 'balanced', clf: str = LR, bars: bool = False):
    """Figure 3 for one baseline: x = the bias Δw from training folds, y = the model's held-out AUROC in patients
    whose first modality is misleading, whose second is, and whose calls agree; a dashed least-squares line
    (illustration; the test is Spearman). Models whose weight is not identifiable are drawn open at the right edge.
    bars=False (main text): the points only; bars=True (supplement): x bars = range over folds, y bars = 95%
    bootstrap."""
    sets = list(dict.fromkeys(t.modset))
    x, xlim, groups = f'excess_{baseline}', _xlim(t, f'excess_{baseline}', bars), _groups(t)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6))
    panels = []
    for j, (g, sub) in enumerate(groups):
        ax, y = axes[j], f'auroc_{g}'
        s = st[(st.baseline == baseline) & (st.y == y)].iloc[0]
        panels.append((ax, _panel(ax, t, x, y, s, xlim, sets, place=None, bars=bars), y, s))
        ax.axhline(.5, color='#bbbbbb', lw=.8, ls=':')
        ax.set_ylim(*_ylim(t, y, .5, bars))            # each panel on its own scale
        ax.set_xlabel(_xlabel(t, baseline), fontsize=8.5)
        ax.set_ylabel(f'AUROC on unseen patients where\n{sub}', fontsize=8.5)
        style(ax, 'abc'[j], fontweight='bold', fontsize=11)
    _legend(fig, sets)
    fig.text(.01, .004, _caption(t, clf, bars=bars), fontsize=7.5, color='grey', wrap=True)
    fig.tight_layout(rect=(0, .06, 1, .94), w_pad=2)
    _finish(panels, x)
    return fig


def chart_selection(t: pd.DataFrame, st: pd.DataFrame, baseline: str = 'balanced', clf: str = LR):
    """Figure S4 for one baseline. a-c: the early - late fusion gap (model AUROC minus its own late fusion's) in each
    patient group; the outcome selection affects both and cancels. d: the note weight without swaps, on all held-out
    patients."""
    sets = list(dict.fromkeys(t.modset))
    x, xlim, groups = f'excess_{baseline}', _xlim(t, f'excess_{baseline}'), _groups(t)
    n, signals = _names(t)
    late = 'its balanced late fusion' if baseline == 'balanced' else 'its MLE (stacked) late fusion'
    ys = [f'gap_{baseline}_{g}' for g, _ in groups]
    ylo = min(t[f'{y}_lo'].min() for y in ys) - .01
    yhi = max(t[f'{y}_hi'].max() for y in ys) + .01
    fig, axes = plt.subplots(1, 4, figsize=(22, 5.6))
    panels = []
    row = lambda y: st[(st.baseline == baseline) & (st.y == y)].iloc[0]
    for j, (g, sub) in enumerate(groups):
        ax, y = axes[j], ys[j]
        panels.append((ax, _panel(ax, t, x, y, row(y), xlim, sets, place=None), y, row(y)))
        ax.axhline(0, color='#bbbbbb', lw=.8, ls=':')
        ax.set_ylim(ylo, yhi)
        ax.set_xlabel(_xlabel(t, baseline), fontsize=8.5)
        ax.set_ylabel(f'early − late fusion gap (AUROC)\nwhere {sub}', fontsize=8.5)
        style(ax, 'abc'[j], fontweight='bold', fontsize=11)
    ax, y = axes[3], 'first_share_real'
    panels.append((ax, _panel(ax, t, x, y, row(y), xlim, sets, place=None), y, row(y)))
    ax.axhline(.5, color='#bbbbbb', lw=.8, ls=':')
    ax.set_xlabel(_xlabel(t, baseline), fontsize=8.5)
    ax.set_ylabel(f'{n} weight without swaps, all unseen patients\n(0.5 = equal weights)', fontsize=8.5)
    style(ax, 'd', fontweight='bold', fontsize=11)
    _legend(fig, sets)
    fig.text(.01, .004, _caption(t, clf, f'a-c: model AUROC minus that of {late}, same patients (bars: paired 95% '
                                         f'bootstrap). d: b_{n} / (b_{n} + b_{signals}), a least-squares fit of the '
                                         f'model\'s log-odds on its {n}-only and {signals}-only log-odds. '),
             fontsize=7.5, color='grey', wrap=True)
    fig.tight_layout(rect=(0, .07, 1, .94), w_pad=2)
    _finish(panels, x)
    return fig


def figures(t: pd.DataFrame, st: pd.DataFrame, clf: str = LR):
    """(figure, file name) for Figure 3 (points only), its supplementary version with intervals (*_bars) and Figure
    S4; also used to draw them again from a saved audit.csv and audit_stats.csv."""
    for b, name in (('balanced', 'fig3a_balanced'), ('weighted', 'fig3b_weighted')):
        yield chart(t, st, b, clf, bars=False), name
        yield chart(t, st, b, clf, bars=True), f'{name}_bars'
    yield chart_selection(t, st, 'balanced', clf), 'figS4_selection'


def report(cfg, modsets: Iterable[str], out: str, state: str, compute: bool = True, models=None, n_boot: int = 1000,
           level: str = 'L3', w_step: float = .05) -> Optional[pd.DataFrame]:
    """Compute the nested scores not yet cached (unless not `compute`; from each set's own cohort version,
    cfg.cohort_of), then evaluate every set whose models are all cached -> <out>/audit.csv, audit_folds.csv,
    audit_curves.csv, audit_stats.csv, fig3a_balanced.png, fig3b_weighted.png, figS4_selection.png."""
    tabs = []
    for ms in modsets:
        ms_models = set_models(ms, models, cfg)
        if not ms_models:
            log(f'{ms}: no saved scores, skipped')
            continue
        missing = [m for m in ms_models if not fsio.exists(cache_path(cfg, m, ms, state))]
        if compute and missing:
            from ..zoo import Zoo
            zoo, stays = Zoo(cfg.cohort_of(ms)), cohort_stays(cfg, ms, level)
            for m in missing:
                log(f'── {ms} · {m}')
                nested(cfg, zoo, m, ms, state, stays, level)
            missing = []
        if missing:
            log(f'{ms}: not cached yet for {missing}, skipped')
            continue
        tabs.append(evaluate(cfg, ms, state, ms_models, n_boot, level, w_step))
    if not tabs:
        return None
    t, pf, cv = (pd.concat([x[i] for x in tabs], ignore_index=True) for i in range(3))
    st = stats(t, pf)
    for d, name in ((t, 'audit'), (pf, 'audit_folds'), (cv, 'audit_curves'), (st, 'audit_stats')):
        fsio.write_csv(d, f'{out}/{name}.csv')
    clf = probe_clf(cfg, state)
    for fig, name in figures(t, st, clf):
        print('saved', fsio.savefig(fig, f'{out}/{name}.png', dpi=160))
        plt.close(fig)
    print(f'\nbias Δw from training folds (balanced = Δw_1/2, weighted = Δw_MLE) vs held-out AUROC, Spearman over '
          f'{int(st.n.iloc[0])} models:')
    print(st[['baseline', 'y', 'rho', 'p', 'rho_loo_min', 'rho_loo_max', 'rho_fold_mean', 'folds_same_sign']]
          .round(3).to_string(index=False))
    return t
