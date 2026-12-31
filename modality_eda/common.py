"""Helpers shared by the EDA modules (measure/, prediction/, comparison/, report/): the results folder of a state,
rank statistics over models and the scatter plot.

A script in a purpose folder imports this module after it puts the repository root on the path:

    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
    from modality_eda.common import folder, rho_stats, scatter
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
from mmd.analysis.common import label, place_labels, set_colour, set_label, style  # noqa: E402

plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False})


def folder(cfg, state: str = None) -> str:
    """The folder where `mmd analyze` wrote a state's results."""
    base = f'{cfg.zoo_dir()}/{cfg.analysis_state}'
    return base if (state or cfg.analysis_state) == cfg.analysis_state else f'{base}/readout_{state}'


def rho_stats(x, y, sets) -> dict:
    """Spearman rho and p over models, its range with one model left out, and rho within each set."""
    x, y, sets = np.asarray(x, float), np.asarray(y, float), np.asarray(sets)
    rho, p = spearmanr(x, y)
    loo = [spearmanr(np.delete(x, i), np.delete(y, i))[0] for i in range(len(x))]
    out = dict(rho=rho, p=p, n=len(x), loo_min=min(loo), loo_max=max(loo))
    out.update({f'rho_{s}': spearmanr(x[sets == s], y[sets == s])[0] for s in dict.fromkeys(sets)})
    return out


def scatter(ax, d, x, y, title, xlabel, ylabel, ref=None, identity=False) -> dict:
    """One point per model, a least-squares line, and rho with its leave-one-out range in the title."""
    sets = list(dict.fromkeys(d.modset))
    for s in sets:
        g = d[d.modset == s]
        ax.scatter(g[x], g[y], color=set_colour(s, sets), s=32, edgecolor='k', linewidth=.5, zorder=3,
                   label=set_label(s))
    if ref is not None:
        ax.axhline(ref, color='#bbbbbb', lw=.7, ls=':')
    if identity:
        lo, hi = min(d[x].min(), d[y].min()) - .03, max(d[x].max(), d[y].max()) + .03
        ax.plot([lo, hi], [lo, hi], color='#bbbbbb', lw=.7, ls='--', zorder=1)
    st = rho_stats(d[x], d[y], d.modset)
    c = np.polyfit(d[x], d[y], 1)
    xs = np.array([d[x].min(), d[x].max()])
    ax.plot(xs, np.polyval(c, xs), color='#333333', lw=1, zorder=2)
    sig = 'significant' if st['p'] < .05 else 'not significant'
    style(ax, f'{title}\nρ = {st["rho"]:+.2f} (p = {st["p"]:.3f}, {sig}), leave one out [{st["loo_min"]:+.2f}, '
              f'{st["loo_max"]:+.2f}]', fontsize=7.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    place_labels(ax, d[x].to_numpy(), d[y].to_numpy(), [label(m) for m in d.model], fontsize=5.5)
    return st
