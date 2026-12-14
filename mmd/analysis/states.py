"""Where the early fusion is read (Figure S5, an extension of Figures 1-3): the same summaries for the early fusion read
at several states of the model, such as a probe on the answer state (the main analysis), a probe on the prompt state,
or the model's own yes / no log-odds without a probe. Each state's late fusion uses the same state on the
single-modality inputs. The figure shows late minus early fusion AUROC (Figure 1), the bias Δw_1/2 towards the first
modality (Figure 2) and the Spearman correlation of the training-fold bias with held-out AUROC in each patient group
(Figure 3), one marker per state. DS divides by (AUROC - 0.5), so a weight is not read for an early fusion whose
AUROC is below CHANCE.

    compare(folders, sets, level)          one row per model and state; one row per state and patient group
    chart(t, rs)                           Figure S5
    report(folders, out, sets, level)      -> readout_compare.csv, readout_stats.csv, figS5_readout.png
                                              (`mmd compare-states`)
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .. import fsio
from .common import ORDER, bias_label, label, mod_name, set_colour, set_label, style

NAME = {'answer': 'probe on the answer state', 'prompt': 'probe on the prompt state',
        'output': "the model's own yes / no answer"}
MARK = {'answer': dict(marker='o', filled=True), 'prompt': dict(marker='s', filled=True),
        'output': dict(marker='D', filled=False)}
CHANCE = .55        # DS = (AUROC - swapped) / (AUROC - 0.5): below this early fusion AUROC no weight is read
GROUPS = ('auroc_misleading', 'auroc_sig_misleading', 'auroc_agree')     # Figure 3's patient groups


def _one(d: str, state: str, sets, level: str) -> tuple:
    sw = pd.concat([fsio.read_csv(f'{d}/swap_{ms}.csv') for ms in sets if fsio.exists(f'{d}/swap_{ms}.csv')])
    sw = sw[(sw.level_id == level) & sw.native.astype(str).eq('True')].drop_duplicates('model')
    nw = fsio.read_csv(f'{d}/note_weight.csv').drop_duplicates('model')
    t = sw[['modset', 'model', 'auroc_early', 'auroc_late', 'diff', 'diff_lo', 'diff_hi']] \
        .merge(nw[['model', 'first', 'second', 'identifiable', 'excess_balanced', 'excess_balanced_lo', 'excess_balanced_hi']],
               on='model', how='left').assign(state=state)
    rs = pd.DataFrame()
    if fsio.exists(f'{d}/audit_stats.csv'):
        st = fsio.read_csv(f'{d}/audit_stats.csv')
        rs = st[(st.baseline == 'balanced') & st.y.isin(GROUPS)].assign(state=state)
    return t, rs


def compare(folders: dict, sets=('ecg_notes', 'cxr_notes'), level: str = 'L3') -> tuple:
    """folders: state -> the folder of that state's `swap`, `note-weight` and (optional) `audit` outputs.
    -> (one row per model and state, one row per state and patient group of Figure 3's statistics)."""
    got = [_one(d, s, sets, level) for s, d in folders.items()]
    t = pd.concat([a for a, _ in got], ignore_index=True)
    rs = pd.concat([b for _, b in got if len(b)], ignore_index=True) if any(len(b) for _, b in got) else pd.DataFrame()
    order = [m for ms in sets for m in ORDER.get(ms, [])]
    t['_o'] = t.model.map(lambda m: order.index(m) if m in order else len(order))
    t['_s'] = t.state.map(list(folders).index)
    t = t.sort_values(['_o', '_s']).drop(columns=['_o', '_s']).reset_index(drop=True)
    t['label'] = t.model.map(label)
    t['defined'] = (t.auroc_early >= CHANCE) & t.identifiable.astype(bool)
    return t, rs


def _rows(t) -> dict:
    """y position per model: models top to bottom in figure order, a gap between the sets."""
    ms = t.drop_duplicates('model')[['model', 'modset']].reset_index(drop=True)
    y, pos = 0., {}
    for i, r in ms.iterrows():
        if i and r.modset != ms.modset[i - 1]:
            y += .6
        pos[r.model] = -y
        y += 1
    return pos


def _point(ax, x, y, state, colour, xerr=None):
    m = MARK.get(state, dict(marker='^', filled=True))
    ax.errorbar(x, y, xerr=xerr, ls='', marker=m['marker'], ms=7, color=colour, mfc=colour if m['filled'] else 'white',
                mec='k' if m['filled'] else colour, mew=1.2, capsize=2, elinewidth=1)


def chart(t: pd.DataFrame, rs: pd.DataFrame):
    states = list(dict.fromkeys(t.state))
    sets = list(dict.fromkeys(t.modset))
    pos = _rows(t)
    off = dict(zip(states, np.linspace(.22, -.22, len(states))))
    fn = mod_name(t['first'].dropna().iloc[0])
    sn = ' / '.join(dict.fromkeys(mod_name(m) for m in t['second'].dropna()))
    fig, axes = plt.subplots(1, 3, figsize=(19, .42 * len(pos) + 3.2), gridspec_kw=dict(width_ratios=(1, 1, 1.05)))
    ax = axes[0]                                         # a: Figure 1, late minus early fusion
    for r in t.itertuples():
        _point(ax, r.diff, pos[r.model] + off[r.state], r.state, set_colour(r.modset, sets),
               [[r.diff - r.diff_lo], [r.diff_hi - r.diff]])
    ax.axvline(0, color='k', ls='--', lw=.8)
    ax.set_xlabel('late − early fusion AUROC (Figure 1)\n(> 0: the late fusion does better)')
    style(ax, 'a', fontweight='bold', fontsize=11)
    ax = axes[1]                                         # b: Figure 2, bias Δw_1/2
    lo = np.nanmin(t[t.defined].excess_balanced_lo) if t.defined.any() else -.4
    xmin = min(-.4, lo - .05)
    for r in t.itertuples():
        y = pos[r.model] + off[r.state]
        if not r.defined:
            why = f'early fusion at chance (AUROC {r.auroc_early:.2f})' if r.auroc_early < CHANCE else 'not identifiable'
            ax.text(xmin + .02, y, f'{NAME.get(r.state, r.state)}: {why}', va='center', fontsize=6.5, color='grey',
                    style='italic')
            continue
        _point(ax, r.excess_balanced, y, r.state, set_colour(r.modset, sets),
               [[r.excess_balanced - r.excess_balanced_lo], [r.excess_balanced_hi - r.excess_balanced]])
    ax.axvline(0, color='k', ls='--', lw=.8)
    ax.set_xlim(left=xmin)
    ax.set_xlabel(f'{bias_label(fn)} (Figure 2)\n(balanced reference; 0 = the balanced late fusion)')
    style(ax, 'b', fontweight='bold', fontsize=11)
    for ax in axes[:2]:
        ax.set_yticks(list(pos.values()), [label(m) for m in pos], fontsize=8.5)
    axes[1].set_yticklabels([])
    ax = axes[2]                                         # c: Figure 3, Spearman per group and state
    if len(rs):
        names = list(GROUPS)
        so = dict(zip(states, np.linspace(-.2, .2, len(states))))
        for r in rs.itertuples():
            x = names.index(r.y) + so[r.state]
            m = MARK.get(r.state, dict(marker='^', filled=True))
            ax.errorbar(x, r.rho, yerr=[[r.rho - r.rho_loo_min], [r.rho_loo_max - r.rho]], ls='', marker=m['marker'],
                        ms=8, color='#444444', mfc='#444444' if m['filled'] else 'white', mec='#444444', capsize=3)
            ax.annotate(f'{int(r.n)}', (x, r.rho_loo_min), xytext=(0, -10), textcoords='offset points', fontsize=6.5,
                        ha='center', color='grey')
        ax.set_xticks(range(len(GROUPS)), [f'{fn} wrong,\n{sn} right', f'{sn} wrong,\n{fn} right',
                                           'calls agree\n(control)'])
        ax.axhline(0, color='k', ls='--', lw=.8)
        ax.set_ylim(-1.05, 1.05)
    ax.set_ylabel('Spearman ρ, bias $\\Delta w_{1/2}$ from training folds\nvs held-out AUROC (Figure 3)')
    style(ax, 'c', fontweight='bold', fontsize=11)
    h = [plt.Line2D([], [], ls='', marker=MARK.get(s, {'marker': '^'})['marker'], ms=8, color='#666666',
                    mfc='#666666' if MARK.get(s, {'filled': True})['filled'] else 'white', mec='k', label=NAME.get(s, s))
         for s in states] + \
        [plt.Line2D([], [], ls='', marker='s', ms=8, color=set_colour(ms, sets), label=set_label(ms)) for ms in sets]
    fig.legend(handles=h, loc='upper center', ncol=len(h), frameon=False, fontsize=9.5)
    fig.text(.01, .005, 'Each state\'s late fusion reads the same state on the single-modality inputs. a, b: bars 95% '
                        'bootstrap. b: no weight is read when the early fusion AUROC is below '
                        f'{CHANCE} (DS divides by AUROC − 0.5) or the late-fusion curve is flat. c: bars: range with '
                        'each model left out; number: models with a weight.', fontsize=7.5, color='grey', wrap=True)
    fig.tight_layout(rect=(0, .04, 1, .94))
    return fig


def report(folders: dict, out: str, sets=('ecg_notes', 'cxr_notes'), level: str = 'L3') -> tuple:
    t, rs = compare(folders, sets, level)
    fsio.write_csv(t, f'{out}/readout_compare.csv')
    if len(rs):
        fsio.write_csv(rs, f'{out}/readout_stats.csv')
    fig = chart(t, rs)
    print('saved', fsio.savefig(fig, f'{out}/figS5_readout.png', dpi=170))
    plt.close(fig)
    return t, rs
