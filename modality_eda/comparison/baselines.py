"""Compare w-hat with standard measures of modality reliance (Figure S6).

Every measure uses the same model probe as w-hat and only the training folds of the nested audit, so none sees a
held-out patient. Each is named by its method, not by a paper.

a = the note, b = the signal, V(x) = probe AUROC on input x. A removed modality is left out of the prompt.
Calls use the Youden cut-off of the training folds. Each measure grows with reliance on a.

    w_hat             effective weight on a (from audit.csv)
    ds                DS for the swap of a, not inverted
    swap_drop         V(a, b) - mean V(a', b), with a' from a stay of the opposite outcome
    swap_acc_drop     the same, in accuracy
    swap_nfr          share of stays called right before the swap and wrong after
    swap_nfr_correct  the same, among the stays called right
    ablation_drop     V(a, b) - V(b)
    ablation_rel      ablation_drop / (V(a, b) - 0.5)
    shape             phi_a / V(a, b), with phi_a = (V(a, b) - V(b) + V(a) - 0.5) / 2 (Shapley, V(none) = 0.5)
    shapley_share     phi_a / (phi_a + phi_b)

Each measure is tested by its Spearman rho over the models with four targets:

    predicts harm (more negative = better)
        contrast                  model AUROC where the note misleads minus where the calls agree
        gap_balanced_misleading   model AUROC minus its own late fusion's, where the note misleads
    specific to reliance (rho closer to 0 = better)
        auroc_agree               model AUROC where the calls agree
        first_auroc               note-only AUROC (note quality, not reliance)

Usage (on the VM, with MMD_RESULTS_RUN set):
    python modality_eda/comparison/baselines.py --cohort v2 [--state answer|prompt|output] [--out DIR]
Writes baselines.csv, baselines_stats.csv, figS6_summary.png (every measure, both panels), figS6_baselines.png
(one measure per family against each target) and cache/ (per-stay scores).
"""
import argparse
import os
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from mmd import fsio  # noqa: E402
from mmd.analysis import audit as AU  # noqa: E402
from mmd.analysis import discordance as DC  # noqa: E402
from mmd.analysis.common import (STATES, free_corner, label, models as set_models, pair, set_colour,  # noqa: E402
                                 set_label, style)
from mmd.analysis.probe import default_classifiers  # noqa: E402
from mmd.config import load  # noqa: E402

MEASURES = {'w_hat': 'effective weight $\\hat w$ (M-BLEND)', 'ds': 'DS, not inverted',
            'swap_drop': 'swap: AUROC drop', 'swap_acc_drop': 'swap: accuracy drop', 'swap_nfr': 'swap: flip rate',
            'swap_nfr_correct': 'swap: flip rate, of correct', 'ablation_drop': 'ablation: AUROC drop',
            'ablation_rel': 'ablation: relative drop', 'shape': 'Shapley: score', 'shapley_share': 'Shapley: share'}
FAMILIES = [['w_hat', 'ds'], ['swap_drop', 'swap_acc_drop', 'swap_nfr', 'swap_nfr_correct'],
            ['ablation_drop', 'ablation_rel'], ['shape', 'shapley_share']]
MAIN = ['w_hat', 'ds', 'swap_drop', 'ablation_drop', 'shape']     # one per family, in figS6_baselines
HARM = {'contrast': 'note misleads − calls agree\n(model AUROC)',
        'gap_balanced_misleading': 'early − late fusion gap,\nnote misleads'}
CONTROL = {'auroc_agree': 'model AUROC,\ncalls agree', 'first_auroc': 'note-only AUROC'}
TARGETS = {**HARM, **CONTROL}
N_BOOT = 2000


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def single_scores(cfg, zoo, model, modset, state, stays, level, path) -> pd.DataFrame:
    """Probe scores for the note-only and signal-only inputs, per outer fold.

    The probe is fit on the joint inputs, as in audit; each stay is scored by the inner fit without its fold.
    Columns: outer, stay_id, y, joint_a, joint_b.
    """
    if fsio.exists(path):
        return fsio.read_parquet(path)
    t0 = time.time()
    d = zoo.discordance_data(model, modset, [level])
    tier = d.tiers[level]
    arms = d.arms[d.arms.stay_id.isin(stays)]
    a, b = pair(d.modset.mods)
    rec = lambda arm, mod=None: arms[(arms.arm == arm) & ((arms['mod'] == mod) if mod else True)] \
        .set_index('stay_id').record
    ref, only_a, only_b = rec('reference'), rec('only', a), rec('only', b)
    st = np.array(sorted(set(ref.index) & set(only_a.index) & set(only_b.index)))
    if state == 'output':
        X = d.answer
    else:
        spec = next(s for s in d.adapter.readouts if s.name in STATES[state])
        X = d.readout(spec, sorted(set(ref.loc[st]) | set(only_a.loc[st]) | set(only_b.loc[st])))
    clf = AU.probe_clf(cfg, state)
    make = DC.probe_estimator(clf, default_classifiers()[clf], zoo.cfg.pca_dim)
    folds = tier.folds.loc[st].to_numpy()
    out = []
    for k in sorted(set(folds)):
        A = st[folds != k]
        yA, fA = tier.labels.loc[A].to_numpy(), tier.folds.loc[A].to_numpy()
        r = np.concatenate([only_a.loc[A].to_numpy(), only_b.loc[A].to_numpy()])
        s = X(r)[:, 0].astype(float) if state == 'output' else \
            DC.crossfit(ref.loc[A].to_numpy(), yA, fA, r, np.concatenate([fA, fA]), X, make)
        out.append(pd.DataFrame(dict(outer=k, stay_id=A, y=yA, joint_a=s[:len(A)], joint_b=s[len(A):])))
    res = pd.concat(out, ignore_index=True)
    fsio.write_parquet(res, path)
    log(f'{model}: single-modality scores in {(time.time() - t0) / 60:.1f} min')
    return res


def _auc(y, s) -> float:
    ok = np.isfinite(s)
    return roc_auc_score(y[ok], s[ok]) if len(set(y[ok])) == 2 else np.nan


def measures(cfg, modset, state, models, single) -> pd.DataFrame:
    """All measures, one row per model, averaged over the outer folds. Each fold uses the stays all models share."""
    nest = {m: fsio.read_parquet(AU.cache_path(cfg, m, modset, state)) for m in models}
    rows = []
    for k in sorted(nest[models[0]].outer.unique()):
        aud = {m: nest[m][nest[m].outer == k] for m in models}
        A = sorted(set.intersection(*[set(x.stay_id) for x in aud.values()],
                                    *[set(single[m][single[m].outer == k].stay_id) for m in models]))
        for m in models:
            base = aud[m].drop_duplicates('stay_id').set_index('stay_id').loc[A]
            one = single[m][single[m].outer == k].set_index('stay_id').loc[A]
            cf = aud[m].pivot_table(index='stay_id', columns='draw', values='joint_cf').loc[A].to_numpy()
            y, joint = base.y.to_numpy().astype(int), base.joint.to_numpy()
            ab, a, b = _auc(y, joint), _auc(y, one.joint_a.to_numpy()), _auc(y, one.joint_b.to_numpy())
            swapped = np.mean([_auc(y, cf[:, j]) for j in range(cf.shape[1])])
            cut = AU.youden(y, joint)
            right = (joint > cut) == y
            wrong = [(cf[:, j] > cut) != y for j in range(cf.shape[1])]
            phi_a, phi_b = (ab - b + a - .5) / 2, (ab - a + b - .5) / 2
            rows.append(dict(modset=modset, model=m, ds=(ab - swapped) / (ab - .5), swap_drop=ab - swapped,
                             swap_acc_drop=right.mean() - np.mean([1 - w.mean() for w in wrong]),
                             swap_nfr=np.mean([np.mean(right & w) for w in wrong]),
                             swap_nfr_correct=np.mean([w[right].mean() for w in wrong]),
                             ablation_drop=ab - b, ablation_rel=(ab - b) / (ab - .5), shape=phi_a / ab,
                             shapley_share=phi_a / (phi_a + phi_b), first_auroc=_auc(y, base.note.to_numpy())))
    t = pd.DataFrame(rows).groupby(['modset', 'model'], sort=False).mean().reset_index()
    t.insert(2, 'label', t.model.map(label))
    return t


def _spear(x, y) -> tuple:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 4 or len(set(x[ok])) < 2 or len(set(y[ok])) < 2:
        return np.nan, np.nan
    r = spearmanr(x[ok], y[ok])
    return float(r.statistic), float(r.pvalue)


def stats(t: pd.DataFrame, n_boot: int = N_BOOT, seed: int = 0) -> pd.DataFrame:
    """Spearman rho of each measure with each target, over the identifiable models.

    score is rho for a harm target and |rho| for a control; lower is better for both. Adds paired model-bootstrap
    intervals for rho, for score and for score minus w-hat's, and the leave-one-out range of rho.
    """
    k = t[t.identifiable.astype(bool)].reset_index(drop=True)
    rng = np.random.default_rng(seed)
    idx = [rng.integers(0, len(k), len(k)) for _ in range(n_boot)]
    boot = lambda x, y: np.array([_spear(k[x].to_numpy()[i], k[y].to_numpy()[i])[0] for i in idx])
    pct = lambda v, q: np.nanpercentile(v, q)
    out = []
    for y in TARGETS:
        f = np.abs if y in CONTROL else (lambda v: v)
        ref, ref_bs = f(_spear(k.w_hat, k[y])[0]), f(boot('w_hat', y))
        for x in MEASURES:
            rho, p = _spear(k[x], k[y])
            bs = boot(x, y)
            loo = [_spear(k[x].drop(i), k[y].drop(i))[0] for i in k.index]
            row = dict(measure=x, target=y, kind='control' if y in CONTROL else 'harm', rho=rho, p=p, n=len(k),
                       rho_lo=pct(bs, 2.5), rho_hi=pct(bs, 97.5), rho_loo_min=np.nanmin(loo),
                       rho_loo_max=np.nanmax(loo), score=f(rho), score_lo=pct(f(bs), 2.5), score_hi=pct(f(bs), 97.5),
                       diff_vs_w_hat=f(rho) - ref, diff_lo=pct(f(bs) - ref_bs, 2.5),
                       diff_hi=pct(f(bs) - ref_bs, 97.5))
            row.update({f'rho_{ms}': _spear(g[x], g[y])[0] for ms, g in k.groupby('modset', sort=False)})
            out.append(row)
    return pd.DataFrame(out)


def chart(t: pd.DataFrame, st: pd.DataFrame):
    """Figure S6: one row per measure family, one column per target, one point per model."""
    k = t[t.identifiable.astype(bool)]
    sets = list(dict.fromkeys(k.modset))
    fig, axes = plt.subplots(len(MAIN), len(TARGETS), figsize=(2.9 * len(TARGETS), 2.4 * len(MAIN)), squeeze=False)
    for i, x in enumerate(MAIN):
        for j, y in enumerate(TARGETS):
            ax = axes[i, j]
            for ms in sets:
                g = k[k.modset == ms]
                ax.scatter(g[x], g[y], s=26, color=set_colour(ms, sets), edgecolor='k', linewidth=.6, zorder=3,
                           label=set_label(ms))
            style(ax)
            ax.margins(y=.35)
            r = st[(st.measure == x) & (st.target == y)].iloc[0]
            cx, cy, va = free_corner(ax, k[x], k[y])
            ax.text(cx, cy, f'ρ = {r.rho:+.2f} [{r.rho_lo:+.2f}, {r.rho_hi:+.2f}]\np = {r.p:.3f}',
                    transform=ax.transAxes, ha='right', va=va, fontsize=6.5,
                    bbox=dict(boxstyle='round,pad=.25', fc='white', ec='#dddddd', alpha=.85))
            ax.set_xlabel(MEASURES[x], fontsize=7.5)
            ax.tick_params(labelsize=6.5)
            if i == 0:
                ax.set_title(TARGETS[y], fontsize=8)
    axes[0, 0].legend(fontsize=6.5, loc='upper left')
    fig.suptitle('Each measure from the training folds (rows) against each target (columns); one point per model',
                 fontsize=9)
    fig.tight_layout()
    return fig


def chart_summary(st: pd.DataFrame):
    """Every measure (rows) in two panels of Spearman rho: A, the harm targets (more negative = better); B, the
    controls (closer to 0 = better). Bars: 95% model bootstrap."""
    gap = .7                                                        # space between families
    y, ys = 0., {}
    for fam in FAMILIES:
        for m in fam:
            ys[m] = y
            y += 1
        y += gap
    fig, axes = plt.subplots(1, 2, figsize=(12, .48 * len(MEASURES) + 2.4), sharey=True)
    panels = [(axes[0], HARM, (-1, 1), 'A. Loss where the note misleads', 'Spearman ρ  (more negative = better)'),
              (axes[1], CONTROL, (-1, 1), 'B. Model and note quality', 'Spearman ρ  (closer to 0 = better)')]
    for ax, targets, xlim, title, xlabel in panels:
        ax.axhspan(ys['w_hat'] - .45, ys['w_hat'] + .45, color='#fff3c4', zorder=0)
        for j, (y_, lab) in enumerate(targets.items()):
            r = st[st.target == y_].set_index('measure').reindex(list(MEASURES))
            pos = np.array([ys[m] for m in r.index]) + (j - .5) * .34
            ax.errorbar(r.rho, pos, xerr=[r.rho - r.rho_lo, r.rho_hi - r.rho], fmt='os'[j], ms=6,
                        color=['#2f5d9e', '#c2571a'][j], mec='k', mew=.6, elinewidth=1, capsize=2,
                        label=lab.replace('\n', ' '), zorder=3)
        for fam in FAMILIES[1:]:
            ax.axhline(ys[fam[0]] - (1 + gap) / 2, color='#cccccc', lw=.8, ls='--')
        ax.axvline(0, color='#888888', lw=.8)
        ax.set_xlim(*xlim)
        ax.set_title(title, fontsize=10, loc='left', fontweight='bold')
        ax.set_xlabel(xlabel, fontsize=8.5)
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=7.5, loc='upper center', bbox_to_anchor=(.5, -.1), ncol=1, frameon=False)
        style(ax)
    axes[0].set_yticks(list(ys.values()), [MEASURES[m] for m in ys], fontsize=8.5)
    axes[0].invert_yaxis()
    fig.text(.01, .005, f'Spearman ρ over {int(st.n.iloc[0])} models between each measure (training folds) and each '
                        'target. Bars: 95% model bootstrap. Shaded: the proposed measure.',
             fontsize=7.5, color='grey')
    fig.tight_layout(rect=(0, .03, 1, 1))
    return fig


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cohort', default=None, help='cohort version (default from mmd.toml)')
    p.add_argument('--state', default=None, help='default: analysis.state in mmd.toml')
    p.add_argument('--models', default='', help='comma list (default: each set\'s models with saved scores)')
    p.add_argument('--out', default=None, help='default: baselines/ in the state\'s audit folder')
    p.add_argument('--redraw', default=None, metavar='STATS_CSV',
                   help='only redraw the summary figure from a saved baselines_stats.csv into --out; no scoring')
    a = p.parse_args()
    if a.redraw:                                                # figure only, from the saved statistics
        st = fsio.read_csv(a.redraw)
        print('saved', fsio.savefig(chart_summary(st), f'{a.out}/figS6_summary.png', dpi=160))
        return
    cfg = load(cohort_version=a.cohort)
    state, level = a.state or cfg.analysis_state, cfg.analysis_level
    folder = f'{cfg.zoo_dir()}/{cfg.analysis_state}'           # where `mmd analyze` wrote each state's audit
    folder = folder if state == cfg.analysis_state else f'{folder}/readout_{state}'
    out = a.out or f'{folder}/baselines'
    given = [m for m in a.models.split(',') if m] or None
    tabs = []
    for ms in cfg.analysis_modsets:
        models = set_models(ms, given, cfg)
        if not models:
            continue
        zoo, stays = None, None
        single = {}
        for m in models:
            path = f'{out}/cache/{ms}__{m}.parquet'
            if zoo is None and not fsio.exists(path):
                from mmd.zoo import Zoo
                zoo, stays = Zoo(cfg.cohort_of(ms)), AU.cohort_stays(cfg, ms, level)
            log(f'{ms} · {m}')
            single[m] = single_scores(cfg, zoo, m, ms, state, stays, level, path)
        tabs.append(measures(cfg, ms, state, models, single))
    audit = fsio.read_csv(f'{folder}/audit.csv')
    t = pd.concat(tabs, ignore_index=True).merge(
        audit[['model', 'identifiable', 'w_hat', 'excess_balanced', 'excess_weighted', 'auroc_misleading',
               'auroc_agree', 'gap_balanced_misleading']], on='model', how='left')
    t['contrast'] = t.auroc_misleading - t.auroc_agree
    st = stats(t)
    fsio.write_csv(t, f'{out}/baselines.csv')
    fsio.write_csv(st, f'{out}/baselines_stats.csv')
    print('saved', fsio.savefig(chart_summary(st), f'{out}/figS6_summary.png', dpi=160))
    print('saved', fsio.savefig(chart(t, st), f'{out}/figS6_baselines.png', dpi=160))
    pd.set_option('display.width', 220)
    cell = st.apply(lambda r: f'{r.rho:+.2f} [{r.rho_lo:+.2f}, {r.rho_hi:+.2f}]', axis=1)
    print(f'\nSpearman rho over {int(st.n.iloc[0])} models (95% model bootstrap); harm: more negative = better, '
          'controls: closer to 0 = better')
    print(st.assign(cell=cell).pivot(index='measure', columns='target', values='cell')
          .reindex(list(MEASURES))[list(TARGETS)].to_string())


if __name__ == '__main__':
    main()
