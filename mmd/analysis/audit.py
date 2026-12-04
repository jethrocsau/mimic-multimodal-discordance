"""Audit -> held-out (Figure 3): does a model's discordance sensitivity (DS) to a misleading note, measured on training
data only, predict its AUROC on unseen patients whose note (or signal) is misleading?

DS = (AUROC with the patients' own notes - mean AUROC with an opposite-outcome donor's note swapped in)
     / (AUROC with their own notes - 0.5): the share of the model's above-chance AUROC that a wrong note destroys
     (> 1: the wrong note flips the model below chance).

For each outer fold k of the tier's 5 folds (L3):
  audit (folds != k)  every probe is refitted by cross-fitting INSIDE the audit folds only (fit on 3, score the 4th):
      joint probe   on the model's hidden state for `state`, fitted on the reference inputs; scores them and the
                    swapped-note inputs -> the audit DS
      note probe    on the prompt state of the note-only input (the stay's own and its donors')
      signal probe  on the model's pre-fusion encoder vector of the signal-only input
    The unimodal probes define the held-out subgroups (below) and the references of the excess DS (the equal-weight
    late fusion and the note-only probe, common.position); they do not depend on the state and are reused across
    states.
  test (fold k, the patients' own inputs, no swaps): the saved cross-fitted scores of the discordance analysis,
      whose probes were fitted on exactly the audit folds. Yardstick, leave-one-model-out: the note-only and
      signal-only log-odds averaged over the set's OTHER models, each turned into a yes/no call at its Youden cut-off
      (from the same consensus of those models' nested audit scores). Note misleading = the two calls disagree and
      the note's is wrong; signal misleading = they disagree and the signal's is wrong.
  y: AUROC of the model's early fusion on all fold-k patients, on the note-misleading ones, on the signal-misleading
     ones. Predictions are pooled over the 5 folds (each patient tested once); 95% intervals by outcome-stratified
     stay bootstrap; x intervals are the range over folds.

    nested(zoo, model, modset, state, stays)   the nested audit scores (cached: <zoo>/audit_cache/<state>/)
    evaluate(cfg, zoo, modset, state)          per model and per fold: audit DS and held-out AUROCs
    chart(t, cons, state)                      the figure (a all, b note misleading, c signal misleading)
    report(cfg, zoo, modsets, out, state)      -> <out>/audit.csv, audit_folds.csv, fig3_audit.png (`mmd audit`)
"""
import time
from typing import Iterable, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, roc_curve

from .. import fsio
from ..modsets import NOTE
from . import discordance as DC
from .common import LR, ORDER, SET_COLOUR, SET_LABEL, STATES, Saved, auroc_ci, ds, label, models as set_models, position, style
from .probe import default_classifiers

LEVEL = 'L3'
N_BOOT = 1000
UNIMODAL = ['note', 'signal', 'note_donor']


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def cache_dir(cfg, state: str) -> str:
    return f'{cfg.zoo_dir()}/audit_cache/{state}'


def cache_path(cfg, model: str, modset: str, state: str) -> str:
    return f'{cache_dir(cfg, state)}/{modset}__{model}.parquet'


def cohort_stays(cfg, modset: str, level: str = LEVEL) -> set:
    c = fsio.read_parquet(f'{cfg.zoo_dir()}/discordance_cohort_{modset}.parquet')
    return set(c[c.level_id == level].stay_id)


def nested(zoo, model: str, modset: str, state: str, stays: set, level: str = LEVEL) -> pd.DataFrame:
    """Per outer fold, the inner-cross-fitted log-odds on the audit folds: one row per (outer, stay, draw of the note
    swap) with y, joint, joint_cf, note, signal, note_donor. Cached; computed when missing (the unimodal columns are
    taken from the other state's cache when it has this model)."""
    cfg = zoo.cfg
    path = cache_path(cfg, model, modset, state)
    if not fsio.exists(path):
        other = [cache_path(cfg, model, modset, s) for s in STATES if s != state]
        _compute(zoo, model, modset, state, stays, level, next((p for p in other if fsio.exists(p)), None), path)
    return fsio.read_parquet(path)


def _compute(zoo, model, modset, state, stays, level, reuse, path):
    t0 = time.time()
    d = zoo.discordance_data(model, modset, [level])
    tier = d.tiers[level]
    arms = d.arms[d.arms.stay_id.isin(stays)]
    sig = d.signals[0]
    ref = arms[arms.arm == 'reference'].set_index('stay_id').record
    on = arms[(arms.arm == 'only') & (arms['mod'] == NOTE)].set_index('stay_id').record
    os_ = arms[(arms.arm == 'only') & (arms['mod'] == sig)].set_index('stay_id').record
    cf = arms[(arms.arm == 'counterfactual') & (arms['mod'] == NOTE)][['stay_id', 'draw', 'record', 'donor_only']]
    spec = None if state == 'output' else next(s for s in d.adapter.readouts if s.name in STATES[state])
    jrec = sorted(set(ref) | set(cf.record))
    log(f'{model}: loading the {state} state for {len(jrec):,} records' + ('' if reuse else ' + note-only states + encoder'))
    Xj = d.answer if state == 'output' else d.readout(spec, jrec)
    if not reuse:
        Xn = d.readout(d.prompt_spec, sorted(set(on) | set(cf.donor_only.dropna())))
        Xs = d.encoder(sorted(set(os_)))
    log(f'{model}: loaded in {(time.time() - t0) / 60:.1f} min')
    make = DC.probe_estimator(LR, default_classifiers()[LR], zoo.cfg.pca_dim)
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


def evaluate(cfg, zoo, modset: str, state: str, models=None, n_boot: int = N_BOOT, level: str = LEVEL) -> tuple:
    """(per model, per fold, consensus) for one set whose models are all cached."""
    models = set_models(modset, models, cfg)
    nest = {m: fsio.read_parquet(cache_path(cfg, m, modset, state)) for m in models}
    tier = DC.Tier.of(zoo.manifest(modset).cohorts[level])
    saved = {m: Saved(cfg, m, modset, state, level) for m in models}
    common = sorted(set.intersection(*[set(s.stays) for s in saved.values()]))
    folds = tier.folds.loc[common]
    S = {m: {k: s.series(k) for k in ('joint', 'note', 'signal')} for m, s in saved.items()}
    per_fold, pooled = [], {m: {k: [] for k in ('y', 's', 'mn', 'ms')} for m in models}
    cons_y, cons_s = [], []
    for k in sorted(folds.unique()):
        aud = {m: nest[m][nest[m].outer == k] for m in models}
        A = sorted(set.intersection(*[set(a.stay_id) for a in aud.values()]))
        base = {m: a.drop_duplicates('stay_id').set_index('stay_id').loc[A] for m, a in aud.items()}
        yA = base[models[0]].y.to_numpy()
        T = folds.index[folds.to_numpy() == k]
        yT = tier.labels.loc[T].to_numpy().astype(int)
        avg = lambda ms_, key, idx: np.mean([S[o][key].loc[idx].to_numpy() for o in ms_], axis=0)
        cons_y.append(yT)
        cons_s.append((avg(models, 'note', T) + avg(models, 'signal', T)) / 2)
        for m in models:
            others = [o for o in models if o != m]
            pn = avg(others, 'note', T) > youden(yA, np.mean([base[o].note.to_numpy() for o in others], axis=0))
            ps = avg(others, 'signal', T) > youden(yA, np.mean([base[o].signal.to_numpy() for o in others], axis=0))
            truth = yT.astype(bool)
            mis_note, mis_sig = (pn != ps) & (pn != truth), (pn != ps) & (ps != truth)
            a, b = aud[m], base[m]
            piv = lambda col: a.pivot_table(index='stay_id', columns='draw', values=col).loc[A].to_numpy()
            j_cf = piv('joint_cf')
            sgn, nte, nd = b.signal.to_numpy(), b.note.to_numpy(), piv('note_donor')
            d_m = ds(yA, b.joint.to_numpy(), j_cf)                       # the model
            d_lf = ds(yA, (sgn + nte) / 2, (sgn[:, None] + nd) / 2)      # equal-weight late fusion
            d_only = ds(yA, nte, nd)                                     # the note-only probe
            sc = S[m]['joint'].loc[T].to_numpy()
            sub = lambda mask: roc_auc_score(yT[mask], sc[mask]) if len(set(yT[mask])) == 2 else np.nan
            per_fold.append(dict(modset=modset, model=m, label=label(m), fold=k,
                                 ds=d_m, ds_lf=d_lf, ds_only=d_only, excess=position(d_m, d_lf, d_only),
                                 n_test=len(T), n_misleading=int(mis_note.sum()), n_sig_misleading=int(mis_sig.sum()),
                                 auroc_all=roc_auc_score(yT, sc), auroc_misleading=sub(mis_note),
                                 auroc_sig_misleading=sub(mis_sig)))
            p = pooled[m]
            p['y'].append(yT); p['s'].append(sc); p['mn'].append(mis_note); p['ms'].append(mis_sig)
    pf = pd.DataFrame(per_fold)
    rows = []
    for m in models:
        p = {k: np.concatenate(v) for k, v in pooled[m].items()}
        f = pf[pf.model == m]
        y, s = p['y'], p['s']
        r = dict(modset=modset, model=m, label=label(m), state=state, level_id=level,
                 ds=f.ds.mean(), ds_min=f.ds.min(), ds_max=f.ds.max(),
                 excess=f.excess.mean(), excess_min=f.excess.min(), excess_max=f.excess.max())
        for name, mask in (('all', np.ones(len(y), bool)), ('misleading', p['mn']), ('sig_misleading', p['ms'])):
            a_, lo, hi = auroc_ci(y[mask], s[mask], n_boot)
            r.update({f'auroc_{name}': a_, f'auroc_{name}_lo': lo, f'auroc_{name}_hi': hi,
                      f'n_{name}': int(mask.sum()), f'deaths_{name}': int(y[mask].sum())})
        rows.append(r)
    cy, cs = np.concatenate(cons_y), np.concatenate(cons_s)
    cons = dict(modset=modset, consensus_late_fusion_auroc=roc_auc_score(cy, cs), n=len(cy))
    return pd.DataFrame(rows), pf, cons


def _rho(x, y) -> str:
    return f'{spearmanr(x, y).statistic:+.2f}' if len(x) > 2 else 'n/a'


XS = {'ds': dict(ref=1, label='audit: discordance sensitivity to a misleading note\n(swapped notes, training folds only; '
                                '> 1: flipped below chance)',
                  note='DS = (AUROC with own notes − AUROC with an opposite-outcome patient\'s note) / (AUROC with own '
                       'notes − 0.5).'),
      'excess': dict(ref=0, label='audit: excess discordance sensitivity to a misleading note\n(training folds only; 0 balanced '
                                  'late fusion, +1 as note-led as the note alone)',
                     note='Excess DS: the model\'s DS placed between a model that ignores the note (−1), the equal-weight late '
                          'fusion of its own note-only and signal-only probes (0) and the note-only probe (+1).')}


PANELS = 'abc'


def chart(t: pd.DataFrame, cons: list, state: str = '', level: str = LEVEL, x: str = 'ds', only: Optional[str] = None):
    """x: the training-fold DS (x='ds') or excess DS (x='excess') in every panel; y: held-out AUROC on all patients (a),
    note-misleading (b) and signal-misleading (c) patients; `only` ('a', 'b' or 'c'): that panel alone. A dashed
    least-squares line in b and c (illustration only; the test is Spearman)."""
    panels = [('auroc_all', 'AUROC, all held-out patients', 'a  All unseen patients'),
              ('auroc_misleading', 'AUROC, held-out patients whose note is misleading',
               'b  Note misleading (note wrong, signal right)'),
              ('auroc_sig_misleading', 'AUROC, held-out patients whose signal is misleading',
               'c  Signal misleading (signal wrong, note right)')]
    sets = [ms for ms in ORDER if ms in set(t.modset)] + sorted(set(t.modset) - set(ORDER))   # ECG first, as Figures 1, 2
    t = t.assign(_o=t.modset.map(sets.index)).sort_values('_o', kind='stable').drop(columns='_o')
    t = t.assign(xv=t[x], xlo=t[f'{x}_min'], xhi=t[f'{x}_max'])
    xspan = t.xhi.max() - t.xlo.min()
    if only:
        panels = [panels[PANELS.index(only)]]
    fig, axes = plt.subplots(1, len(panels), figsize=(6.6 * len(panels) - .8 * (len(panels) > 1), 6.2 if only else 5.8),
                             squeeze=False)
    for ax, (col, ylab, title) in zip(axes[0], panels):
        span = t[col + '_hi'].max() - min(t[col + '_lo'].min(), .5)
        placed = []                                      # greedy label placement: nudge a label down until it clears
        for r in t.sort_values(col, ascending=False).itertuples():
            yv = getattr(r, col)
            ax.errorbar(r.xv, yv, xerr=[[r.xv - r.xlo], [r.xhi - r.xv]],
                        yerr=[[yv - getattr(r, col + '_lo')], [getattr(r, col + '_hi') - yv]], fmt='o',
                        color=SET_COLOUR.get(r.modset, 'grey'), mec='k', ms=9, capsize=2, lw=1)
            ly = yv + .02 * span
            while any(abs(r.xv - px) < .3 * xspan and abs(ly - py) < .06 * span for px, py in placed):
                ly -= .03 * span
            placed.append((r.xv, ly))
            moved = abs(ly - yv - .02 * span) > 1e-9
            ax.annotate(r.label, (r.xv, yv), xytext=(r.xv + .025 * xspan, ly),
                        textcoords='data', fontsize=7, va='bottom',
                        arrowprops=dict(arrowstyle='-', color='#bbbbbb', lw=.6) if moved else None)
        if col != 'auroc_all':
            b1, b0 = np.polyfit(t.xv, t[col], 1)
            xs = np.linspace(t.xv.min() - .05, t.xv.max() + .05, 2)
            ax.plot(xs, b0 + b1 * xs, color='#888888', ls='--', lw=1.2, zorder=0)
            ax.text(.98, .9, 'dashed: least-squares line (illustration only)', transform=ax.transAxes, fontsize=7.5,
                    color='#888888', ha='right', va='top')
        if len(t) > 2:
            rr = spearmanr(t.xv, t[col])
            ax.text(.98, .98, f'Spearman ρ = {rr.statistic:+.2f} (p = {rr.pvalue:.3f}, {len(t)} models)',
                    transform=ax.transAxes, ha='right', va='top', fontsize=8.5)
        ax.set_ylim(min(t[col + '_lo'].min(), .5) - .03 * span, t[col + '_hi'].max() + .2 * span)   # room for the text
        ax.axhline(.5, color='grey', ls=':', lw=.8)
        ax.axvline(XS[x]['ref'], color='grey', ls=':', lw=.8)
        ax.set_xlabel(XS[x]['label'])
        ax.set_ylabel(ylab)
        style(ax, title, fontsize=10.5)
    h = [plt.Line2D([], [], marker='o', ls='', color=SET_COLOUR[ms], mec='k', ms=8) for ms in sets if ms in SET_COLOUR]
    fig.legend(h, [SET_LABEL[ms] for ms in sets if ms in SET_COLOUR], loc='upper center', ncol=len(h), frameon=False,
               fontsize=9 if only else 10)
    ctxt = '; '.join(f"{SET_LABEL.get(c['modset'], c['modset'])} consensus late fusion AUROC "
                     f"{c['consensus_late_fusion_auroc']:.3f}" for c in cons)
    fig.text(.5, .005, f'{level}{", " + state + " state" if state else ""}, 1-year mortality. {XS[x]["note"]} 5 folds: audit (x) on the other 4 folds '
                       'with probes refitted there only; test (y) on the held-out fold, no swaps; predictions pooled over folds. '
                       'Misleading: leave-one-model-out consensus note-only and signal-only yes/no calls (Youden cut-offs from the '
                       "audit folds) disagree and the note's (b) or the signal's (c) is wrong. 95% intervals: stay bootstrap (y), "
                       f'range over folds (x). Patients per model and subgroup: audit.csv. {ctxt}.', ha='center', fontsize=6 if only else 6.6, color='grey', wrap=True)
    fig.tight_layout(rect=(0, .17 if only else .08, 1, .93))
    return fig


def report(cfg, zoo, modsets: Iterable[str], out: str, state: str, compute: bool = True, models=None,
           n_boot: int = N_BOOT) -> Optional[pd.DataFrame]:
    """Compute what is not cached (unless not `compute`), then evaluate every set whose models are all cached
    -> <out>/audit.csv, audit_folds.csv, and per x-axis (DS: fig3_audit, excess DS: fig3_audit_excess) the three
    panels together (<name>.png) and one by one (<name>_a.png, _b, _c)."""
    tabs, pfs, cons = [], [], []
    for ms in modsets:
        ms_models = set_models(ms, models, cfg)
        if compute:
            stays = cohort_stays(cfg, ms)
            for m in ms_models:
                log(f'── {ms} · {m}')
                nested(zoo, m, ms, state, stays)
        missing = [m for m in ms_models if not fsio.exists(cache_path(cfg, m, ms, state))]
        if missing:
            log(f'{ms}: not cached yet for {missing}, skipped')
            continue
        t, pf, c = evaluate(cfg, zoo, ms, state, ms_models, n_boot)
        tabs.append(t); pfs.append(pf); cons.append(c)
    if not tabs:
        return None
    t, pf = pd.concat(tabs, ignore_index=True), pd.concat(pfs, ignore_index=True)
    fsio.write_csv(t, f'{out}/audit.csv')
    fsio.write_csv(pf, f'{out}/audit_folds.csv')
    for x, name in (('ds', 'fig3_audit'), ('excess', 'fig3_audit_excess')):
        for only in (None, *PANELS):
            fig = chart(t, cons, state, x=x, only=only)
            print('saved', fsio.savefig(fig, f'{out}/{name}{"_" + only if only else ""}.png', dpi=170))
            plt.close(fig)
    for c in cons:
        print(f"{c['modset']}: consensus late fusion AUROC on held-out patients {c['consensus_late_fusion_auroc']:.3f} (n = {c['n']:,})")
    for x in ('ds', 'excess'):
        for y in ('auroc_all', 'auroc_misleading', 'auroc_sig_misleading'):
            r = spearmanr(t[x], t[y])
            within = ', '.join(f'{ms} {_rho(g[x], g[y])}' for ms, g in t.groupby('modset'))
            print(f'{x} vs {y}: rho {r.statistic:+.2f} p {r.pvalue:.3f} (n = {len(t)}); within set: {within}')
    return t
