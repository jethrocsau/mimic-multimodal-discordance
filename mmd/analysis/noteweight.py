"""Note weight (Figure 2): each model's early fusion read on the late fusions of its own single-modality probes. For
a two-modality set with modalities first and second (common.pair: the note first when the set has one), every weight
w on a grid gives a late fusion w * first-only + (1 - w) * second-only with a discordance sensitivity (DS) when each
patient's first modality is swapped for that of a patient with the opposite outcome; the model's weight w-hat is the w
at which the late fusion's DS equals the model's (the paper's effective weight). Its multimodal bias (the paper's
term) is Δw_1/2 = w-hat - 0.5 (balanced reference) or Δw_MLE = w-hat minus the weight at which the stacked,
maximum-likelihood late fusion meets the same curve (MLE reference); the columns keep the names excess_balanced and
excess_weighted. Its excess DS is the model's DS minus the balanced late fusion's (the curve at 0.5) or minus the
stacked late fusion's. A weight is read
only when the curve's DS at w = 0, 0.5 and 1 rises from one to the next in the full sample and in at least 97.5% of
the bootstrap resamples. The weight read from a swap of the second modality instead is reported as a check. Reads the
saved per-stay scores; 95% intervals by outcome-stratified stay bootstrap, resampling the curve and the model together.

    one, table(cfg, modset, state)   one model's row and curves; every model of a set
    chart_curves(t, curves)          Figure 2a: each model on its own late-fusion curve
    chart_weights(t)                 Figure 2b: bias Δw_1/2 per model, the MLE reference as a tick
    chart_two_swaps(t, curves)       Figure S1: the curves of both swaps, each with the model's DS
    numbers(t)                       the numbers behind Figure 2b, one row per model
    report(cfg, modsets, out, state) -> note_weight.csv, note_weight_curves.csv, fig2b_table.{csv,md},
                                        fig2a_curves.png, fig2b_weights.png, figS1_two_swaps.png (`mmd note-weight`);
                                        redraw(out) draws them again from the CSVs
"""
import os
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .. import fsio
from .common import (Saved, bias_label, boot_index, ds, fusion_curve, identifiable, label, mod_name,
                     models as set_models, read_w, set_colour, set_label, style, w_grid, weight_share)

IN_ORDER = .975                      # share of bootstrap resamples whose curve must rise through w = 0, 0.5, 1
CSV, CURVES_CSV, TABLE = 'note_weight.csv', 'note_weight_curves.csv', 'fig2b_table'
PNG_CURVES, PNG_WEIGHTS, PNG_SWAPS = 'fig2a_curves.png', 'fig2b_weights.png', 'figS1_two_swaps.png'
CURVE, MODEL, BAL, WTD, SECOND = '#257de0', '#f47230', '#222222', '#8a8a8a', '#2a9d8f'


def one(cfg, model: str, modset: str, state: str, level: str, n_boot: int, ws: np.ndarray) -> tuple:
    """(row, curve rows) of one model: the full-sample curves of both swaps, w-hat with its bootstrap interval, the
    MLE reference's weight, the biases against both references, and the check from the second modality's swap."""
    s = Saved(cfg, model, modset, state, level)
    y, a, b = s.y, s.first_only, s.second_only
    swaps = {'first': (s.first, dict(a_cf=s.donor[s.first])), 'second': (s.second, dict(b_cf=s.donor[s.second]))}

    def measure(i, swap):
        mod, cf = swaps[swap]
        curve = fusion_curve(y[i], a[i], b[i], ws, **{k: v[i] for k, v in cf.items()})
        return curve, ds(y[i], s.joint[i], s.joint_cf[mod][i]), ds(y[i], s.wbench[i], s.wbench_cf[mod][i])

    half = int(np.flatnonzero(np.isclose(ws, .5))[0])
    full = {sw: measure(np.arange(len(y)), sw) for sw in swaps}
    curves = [dict(modset=modset, model=model, swap=sw, w=w, ds=d) for sw, (c, _, _) in full.items()
              for w, d in zip(ws, c)]
    boot = []
    for i in boot_index(y, n_boot):
        c, dm, dst = measure(i, 'first')
        boot.append((identifiable(ws, c), read_w(ws, c, dm), read_w(ws, c, dst), dm - c[half], dm - dst))
    ok_b, wh_b, wst_b, xb_b, xw_b = (np.array(v) for v in zip(*boot))
    c, dm, dst = full['first']
    ok = identifiable(ws, c) and ok_b.mean() >= IN_ORDER
    na = lambda v: float(v) if ok else np.nan
    ci = lambda v: tuple(na(q) for q in np.nanpercentile(v, [2.5, 97.5]))
    wh, wst = read_w(ws, c, dm), read_w(ws, c, dst)
    cs, dms, _ = full['second']
    wh_s = read_w(ws, cs, dms, rising=False) if identifiable(ws, cs, rising=False) else np.nan
    row = dict(modset=modset, model=model, label=label(model), readout=s.readout, level_id=level, n=len(y),
               first=s.first, second=s.second, ds=dm, ds_stack=dst, identifiable=ok, anchors_in_order_boot=ok_b.mean(),
               w_hat=na(wh), w_hat_lo=ci(wh_b)[0], w_hat_hi=ci(wh_b)[1], w_stack=na(wst),
               stacked_share=weight_share(s.weights),
               excess_balanced=na(wh - .5), excess_balanced_lo=ci(wh_b - .5)[0], excess_balanced_hi=ci(wh_b - .5)[1],
               excess_weighted=na(wh - wst), excess_weighted_lo=ci(wh_b - wst_b)[0],
               excess_weighted_hi=ci(wh_b - wst_b)[1],
               excess_ds_balanced=dm - c[half], excess_ds_balanced_lo=np.nanpercentile(xb_b, 2.5),
               excess_ds_balanced_hi=np.nanpercentile(xb_b, 97.5), excess_ds_weighted=dm - dst,
               excess_ds_weighted_lo=np.nanpercentile(xw_b, 2.5), excess_ds_weighted_hi=np.nanpercentile(xw_b, 97.5),
               ds_second_swap=dms, w_hat_second_swap=wh_s, w_hat_difference=wh_s - wh if ok else np.nan)
    return row, curves


def table(cfg, modset: str, state: str, models=None, level: str = 'L3', n_boot: int = 300,
          w_step: float = .05) -> tuple:
    """(one row per model, the curves) of a set; the models run in parallel."""
    ws, ms = w_grid(w_step), set_models(modset, models, cfg)
    res = Parallel(n_jobs=max(1, min(len(ms), os.cpu_count() or 1)))(
        delayed(one)(cfg, m, modset, state, level, n_boot, ws) for m in ms)
    return pd.DataFrame([r for r, _ in res]), pd.DataFrame([c for _, cs in res for c in cs])


def _sets(t: pd.DataFrame) -> list:
    return list(dict.fromkeys(t.modset))


def _arrow(ax, x0, x1, y, color, text):
    ax.annotate('', xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle='->', color=color, lw=1.4, shrinkA=0,
                                                                 shrinkB=0))
    box = dict(boxstyle='round,pad=.1', fc='white', ec='none', alpha=.9)
    if abs(x1 - x0) >= .15:                                     # long arrow: label above its middle
        ax.annotate(text, ((x0 + x1) / 2, y), xytext=(0, 3), textcoords='offset points', ha='center', va='bottom',
                    fontsize=7.5, color=color, bbox=box)
    else:                                                       # short arrow: label beside it
        ax.text(max(x0, x1) + .04, y, text, ha='left', va='center', fontsize=7.5, color=color, bbox=box)


def _curve_panel(ax, r, ws, d, ymax):
    ax.plot(ws, d, color=CURVE, lw=2, zorder=2)
    ax.axhline(r.ds, color=MODEL, lw=1.3, ls='--', zorder=2)
    ax.axvline(.5, color=BAL, lw=1, zorder=1)
    at = lambda w: float(np.interp(w, ws, d))
    ax.plot(.5, at(.5), 'o', ms=6, color=BAL, mec='white', zorder=4)
    if not r.identifiable:
        ax.text(.5, .4, 'not identifiable:\nthe late fusion\'s DS does not rise\nthrough w = 0, 0.5 and 1',
                transform=ax.transAxes,
                ha='center', va='center', fontsize=7.5, color='#444444', zorder=6,
                bbox=dict(boxstyle='round,pad=.25', fc='white', ec='none'))
        return
    ax.axvline(r.w_stack, color=WTD, lw=1, ls=(0, (4, 2)), zorder=1)
    ax.plot(r.w_stack, at(r.w_stack), 'D', ms=5, color=WTD, mec='white', zorder=4)
    ax.plot([r.w_hat, r.w_hat], [0, r.ds], color=MODEL, lw=1, zorder=2)
    ax.plot(r.w_hat, r.ds, 'o', ms=8, color=MODEL, mec='white', mew=1.3, zorder=5)
    _arrow(ax, .5, r.w_hat, .07 * ymax, BAL, f'{r.excess_balanced:+.2f}')
    _arrow(ax, r.w_stack, r.w_hat, .2 * ymax, WTD, f'{r.excess_weighted:+.2f}')
    ax.text(.03, .97, f'ŵ = {r.w_hat:.2f}', transform=ax.transAxes, ha='left', va='top', fontsize=8, color='#222222')


def _footnote(t: pd.DataFrame) -> str:
    level, n = t.level_id.iloc[0], mod_name(t['first'].iloc[0])
    second = ' / '.join(dict.fromkeys(mod_name(m) for m in t['second']))
    return (f'{level}, full sample (cross-fitted). DS (discordance sensitivity): the share of AUROC above chance lost '
            f'when each patient\'s {n} is replaced by that of a patient with the opposite outcome. Curve: the DS of the '
            f'late fusions w * {n}-only + (1 - w) * {second}-only of the model\'s own probes. ŵ: where the model\'s DS '
            'meets the curve. Balanced reference: w = 1/2. MLE reference: the stacked, maximum-likelihood late fusion '
            '(logistic regression on the two log-odds, cross-fitted), placed on the curve by its DS. '
            'Interval: stay bootstrap, curve and model resampled together.')


def chart_curves(t: pd.DataFrame, curves: pd.DataFrame):
    """Figure 2a: one panel per model (rows: sets), the late fusion's DS against w with the model's DS, w-hat, the
    two references and the bias against each."""
    sets = _sets(t)
    ncol = max(int((t.modset == ms).sum()) for ms in sets)
    fig, axes = plt.subplots(len(sets), ncol, figsize=(3.25 * ncol, 3.3 * len(sets) + .8), squeeze=False)
    c = curves[curves.swap == 'first']
    ymax = c.ds[np.isfinite(c.ds)].max() * 1.08
    for i, ms in enumerate(sets):
        g = t[t.modset == ms]
        for j in range(ncol):
            ax = axes[i, j]
            if j >= len(g):
                ax.axis('off')
                continue
            r = g.iloc[j]
            cv = c[c.model == r.model].sort_values('w')
            _curve_panel(ax, r, cv.w.to_numpy(), cv.ds.to_numpy(), ymax)
            ax.set_ylim(0, ymax)
            ax.set_xlim(0, 1)
            ax.set_xticks([0, .5, 1], [f'0\n{mod_name(r["second"])} only', '.5', f'1\n{mod_name(r["first"])} only'],
                          fontsize=7.5)
            ax.tick_params(labelsize=7.5)
            style(ax, r.label, fontsize=9.5)
            if i == len(sets) - 1 or j >= int((t.modset == sets[-1]).sum()):
                ax.set_xlabel(f'{mod_name(r["first"])} weight of the late fusion, w', fontsize=8)
            if j == 0:
                ax.set_ylabel(f'{set_label(ms)}\nDS, {mod_name(r["first"])} swapped', fontsize=8)
    n = mod_name(t['first'].iloc[0])
    hs = [plt.Line2D([], [], color=CURVE, lw=2, label='DS of the late fusion'),
          plt.Line2D([], [], color=MODEL, lw=1.3, ls='--', label='DS of the model (early fusion)'),
          plt.Line2D([], [], color=MODEL, marker='o', ls='', ms=7, mec='white', label='ŵ: where the two DS are equal'),
          plt.Line2D([], [], color=BAL, lw=1, marker='o', ms=5, label='balanced reference (w = 1/2)'),
          plt.Line2D([], [], color=WTD, lw=1, ls=(0, (4, 2)), marker='D', ms=4,
                     label='MLE reference ($w_{\\mathrm{MLE}}$)'),
          plt.Line2D([], [], color='#555555', lw=1.4, marker='>', ms=5,
                     label=f'{n} bias $\\Delta w$\n= ŵ − reference')]
    fig.legend(handles=hs, loc='upper center', ncol=6, fontsize=8.5, frameon=False, bbox_to_anchor=(.5, .995))
    fig.text(.01, .002, _footnote(t), fontsize=7, color='grey', wrap=True)
    fig.tight_layout(rect=(0, .05, 1, .93), h_pad=1.6)
    return fig


def chart_weights(t: pd.DataFrame):
    """Figure 2b: the bias Δw_1/2 = w-hat - 0.5 per model with its 95% interval; the MLE reference as a grey tick
    at w_MLE - 0.5, so Δw_MLE is the distance from the tick to the marker."""
    sets, rows, heads, y = _sets(t), [], [], 0
    for ms in sets:
        heads.append((ms, y))
        y += 1
        for r in t[t.modset == ms].itertuples():
            rows.append((r, y))
            y += 1
        y += .4
    fig, ax = plt.subplots(figsize=(8.5, .4 * y + 1.9))
    ax.axvline(0, color=BAL, lw=1.1, zorder=1)
    ax.axvspan(-1, 0, color='#f6f6f6', zorder=0)
    for r, yy in rows:
        if not r.identifiable:
            ax.text(.02, yy, 'not identifiable', va='center', fontsize=8, color='#6b6b6b')
            continue
        c = set_colour(r.modset, sets)
        ax.plot([r.w_stack - .5] * 2, [yy - .25, yy + .25], color=WTD, lw=2.2, zorder=2)
        ax.plot([r.excess_balanced_lo, r.excess_balanced_hi], [yy, yy], color=c, lw=2.2, solid_capstyle='round',
                zorder=3)
        ax.plot(r.excess_balanced, yy, 'o', ms=9, color=c, mec='k', mew=.9, zorder=4)
    ax.set_xlim(-.4, .6)
    n = mod_name(t['first'].iloc[0])
    ax.set_xlabel(f'{bias_label(n)} (balanced reference)', fontsize=9)
    signals = ' / '.join(dict.fromkeys(mod_name(m) for m in t['second']))
    ax.text(.01, 1.0, f'← trusts the {signals} more', transform=ax.transAxes, fontsize=7.5, color='#6b6b6b',
            va='bottom')
    ax.text(.99, 1.0, f'trusts the {n} more →', transform=ax.transAxes, fontsize=7.5,
            color='#6b6b6b', va='bottom', ha='right')
    ax.tick_params(axis='y', length=0)
    for s_ in ('top', 'right', 'left'):
        ax.spines[s_].set_visible(False)
    ax.set_yticks([yy for _, yy in rows] + [yy for _, yy in heads],
                  [r.label for r, _ in rows] + [set_label(ms) for ms, _ in heads], fontsize=9)
    for lab in ax.get_yticklabels()[len(rows):]:
        lab.set_fontweight('bold')
    ax.set_ylim(y - .3, -.7)
    hs = [plt.Line2D([], [], marker='o', ls='-', ms=8, color=set_colour(ms, sets), mec='k',
                     label=f'{set_label(ms)} (95% interval)') for ms in sets]
    hs.append(plt.Line2D([], [], marker='|', ls='', ms=11, mew=2.2, color=WTD,
                         label='MLE reference, $w_{\\mathrm{MLE}} - 1/2$'))
    fig.legend(handles=hs, loc='lower center', ncol=len(hs), fontsize=8.5, frameon=False, bbox_to_anchor=(.5, .07))
    fig.text(.01, .002, _footnote(t), fontsize=7, color='grey', wrap=True)
    fig.tight_layout(rect=(0, .14, 1, 1))
    return fig


def chart_two_swaps(t: pd.DataFrame, curves: pd.DataFrame):
    """Figure S1: per model, the late fusion's DS against w when the first modality is swapped (rises with w) and
    when the second is (falls with w), each with the model's DS under the same swap; the two crossings are the two
    w-hats."""
    sets = _sets(t)
    ncol = max(int((t.modset == ms).sum()) for ms in sets)
    fig, axes = plt.subplots(len(sets), ncol, figsize=(3.4 * ncol, 3.5 * len(sets) + .7), sharey=True, squeeze=False)
    for i, ms in enumerate(sets):
        g = t[t.modset == ms]
        for j in range(ncol):
            ax = axes[i, j]
            if j >= len(g):
                ax.axis('off')
                continue
            r = g.iloc[j]
            ax.axvline(.5, color=BAL, lw=1, zorder=1)
            both = r.identifiable and np.isfinite(r.w_hat_second_swap)
            for sw, c, d, wh in (('first', CURVE, r.ds, r.w_hat), ('second', SECOND, r.ds_second_swap,
                                                                     r.w_hat_second_swap)):
                cv = curves[(curves.model == r.model) & (curves.swap == sw)].sort_values('w')
                ax.plot(cv.w, cv.ds.clip(upper=2.3), color=c, lw=2, zorder=2)
                ax.axhline(d, color=c, lw=1.1, ls='--', zorder=2)
                if both:
                    ax.plot([wh] * 2, [0, d], color=MODEL, lw=.9, zorder=2)
                    ax.plot(wh, d, 'o', ms=8, color=MODEL, mec=c, mew=2, zorder=5)
            if both:
                ax.text(.5, .97, f'ŵ {mod_name(r["first"])} swap {r.w_hat:.2f}   ŵ {mod_name(r["second"])} swap '
                                 f'{r.w_hat_second_swap:.2f}', transform=ax.transAxes, ha='center', va='top',
                        fontsize=7.5, bbox=dict(fc='white', ec='none', alpha=.85))
            else:
                ax.text(.5, .55, 'not identifiable', transform=ax.transAxes, ha='center', fontsize=8, color='#444',
                        bbox=dict(fc='white', ec='none', alpha=.9))
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 2.35)
            ax.set_xticks([0, .5, 1], [f'0\n{mod_name(r["second"])} only', '.5', f'1\n{mod_name(r["first"])} only'],
                          fontsize=7.5)
            ax.tick_params(labelsize=7.5)
            style(ax, r.label, fontsize=9.5)
            if j == 0:
                ax.set_ylabel(f'{set_label(ms)}\nDS', fontsize=8.5)
    n, second = mod_name(t['first'].iloc[0]), ' / '.join(dict.fromkeys(mod_name(m) for m in t['second']))
    hs = [plt.Line2D([], [], color=CURVE, lw=2, label=f'late fusion, {n} swapped'),
          plt.Line2D([], [], color=CURVE, lw=1.1, ls='--', label=f'the model, {n} swapped'),
          plt.Line2D([], [], color=SECOND, lw=2, label=f'late fusion, {second} swapped'),
          plt.Line2D([], [], color=SECOND, lw=1.1, ls='--', label=f'the model, {second} swapped'),
          plt.Line2D([], [], color=MODEL, marker='o', ls='', ms=7, mec='#555', mew=1.5, label='ŵ: crossing'),
          plt.Line2D([], [], color=BAL, lw=1, label='balanced (w = 0.5)')]
    fig.legend(handles=hs, loc='upper center', ncol=3, fontsize=8.5, frameon=False)
    fig.text(.01, .003, f'{t.level_id.iloc[0]}, full sample. Curves: DS of the late fusions w * {n}-only + (1 - w) * '
                        f'{second}-only of the model\'s own probes under each swap (DS capped at 2.3 for display). Dashed: '
                        'the model\'s DS under the same swap. A model that behaves like one late fusion crosses both '
                        'curves at the same w.', fontsize=7, color='grey', wrap=True)
    fig.tight_layout(rect=(0, .03, 1, .93))
    return fig


def numbers(t: pd.DataFrame) -> pd.DataFrame:
    """The numbers behind Figure 2b, one formatted row per model: w-hat and both biases with their 95%
    intervals, the MLE reference's weight on the curve and the stacked fit's own first-modality share, and the
    w-hat read from the second modality's swap with its difference."""
    ci = lambda r, c: '' if not r.identifiable else f'{r[c]:+.2f} [{r[c + "_lo"]:+.2f}, {r[c + "_hi"]:+.2f}]'
    out = []
    for _, r in t.iterrows():
        out.append({'set': set_label(r.modset), 'model': r.label,
                    'w_hat': f'{r.w_hat:.2f} [{r.w_hat_lo:.2f}, {r.w_hat_hi:.2f}]' if r.identifiable
                    else 'not identifiable',
                    'w_MLE': f'{r.w_stack:.2f}' if r.identifiable else '',
                    'stacked_share': f'{r.stacked_share:.2f}',
                    'bias_dw_half': ci(r, 'excess_balanced'), 'bias_dw_MLE': ci(r, 'excess_weighted'),
                    'w_hat_second_swap': '' if np.isnan(r.w_hat_second_swap) else f'{r.w_hat_second_swap:.2f}',
                    'difference': '' if np.isnan(r.w_hat_difference) else f'{r.w_hat_difference:+.2f}'})
    return pd.DataFrame(out)


def _markdown(d: pd.DataFrame) -> str:
    lines = ['| ' + ' | '.join(d.columns) + ' |', '|' + '---|' * len(d.columns)]
    return '\n'.join(lines + ['| ' + ' | '.join(map(str, r)) + ' |' for r in d.itertuples(index=False)]) + '\n'


def _draw(t: pd.DataFrame, curves: pd.DataFrame, out: str):
    for png, fig in ((PNG_CURVES, chart_curves(t, curves)), (PNG_WEIGHTS, chart_weights(t)),
                     (PNG_SWAPS, chart_two_swaps(t, curves))):
        print('saved', fsio.savefig(fig, f'{out}/{png}', dpi=170))
        plt.close(fig)


def report(cfg, modsets: Iterable[str], out: str, state: str, models=None, level: str = 'L3', n_boot: int = 300,
           w_step: float = .05) -> pd.DataFrame:
    tabs = [table(cfg, ms, state, models, level, n_boot, w_step) for ms in modsets]
    tabs = [x for x in tabs if len(x[0])]
    t = pd.concat([x[0] for x in tabs], ignore_index=True)
    curves = pd.concat([x[1] for x in tabs], ignore_index=True)
    fsio.write_csv(t, f'{out}/{CSV}')
    fsio.write_csv(curves, f'{out}/{CURVES_CSV}')
    n = numbers(t)
    fsio.write_csv(n, f'{out}/{TABLE}.csv')
    fsio.write_text(_markdown(n), f'{out}/{TABLE}.md')
    _draw(t, curves, out)
    return t


def redraw(out: str) -> str:
    """The figures again from <out>/note_weight.csv and note_weight_curves.csv (no recomputation)."""
    _draw(fsio.read_csv(f'{out}/{CSV}'), fsio.read_csv(f'{out}/{CURVES_CSV}'), out)
    return f'{out}/{PNG_CURVES}'
