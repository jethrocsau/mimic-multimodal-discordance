"""Incremental variance on ranks: does w-hat explain the harm across models, and does another measure add to it?

For each harm target (comparison/baselines.py: HARM), over the identifiable models, the ranks of the target are
regressed by least squares on the ranks of w-hat, of one other measure, and of both. Reported per measure:

    r2_w_hat          R² of w-hat alone
    r2_measure        R² of the measure alone
    r2_both           R² of both
    w_hat_adds        r2_both - r2_measure, with the F-test p of adding w-hat
    measure_adds      r2_both - r2_w_hat, with the F-test p of adding the measure

Reads baselines.csv (written by comparison/baselines.py); no model is run. Deterministic.

    python modality_eda/comparison/incremental.py --cohort v2 [--state answer] [--src DIR] [--out DIR]
    -> incremental.csv next to baselines.csv (or in --out)
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import f as fdist, rankdata

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # the repository root
from modality_eda.common import folder  # noqa: E402
from modality_eda.comparison.baselines import HARM, MEASURES  # noqa: E402
from mmd import fsio  # noqa: E402
from mmd.config import load  # noqa: E402


def r2(y: np.ndarray, xs: list) -> float:
    """R² of a least-squares fit of y on the columns xs, with an intercept."""
    X = np.column_stack([np.ones(len(y))] + xs)
    e = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))


def p_added(dr2: float, full: float, n: int, k: int = 2) -> float:
    """F-test p for one predictor added to a fit with k predictors in all."""
    return float(1 - fdist.cdf(dr2 / ((1 - full) / (n - k - 1)), 1, n - k - 1))


def table(t: pd.DataFrame) -> pd.DataFrame:
    """One row per harm target and measure other than w-hat."""
    t = t[t.identifiable.astype(bool)]
    n, rows = len(t), []
    w = rankdata(t.w_hat)
    for target in HARM:
        y = rankdata(t[target])
        rw = r2(y, [w])
        for m in MEASURES:
            if m == 'w_hat':
                continue
            x = rankdata(t[m])
            rm, full = r2(y, [x]), r2(y, [w, x])
            rows.append(dict(target=target, measure=m, n=n, r2_w_hat=rw, r2_measure=rm, r2_both=full,
                             w_hat_adds=full - rm, w_hat_adds_p=p_added(full - rm, full, n),
                             measure_adds=full - rw, measure_adds_p=p_added(full - rw, full, n)))
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cohort', default=None, help='cohort version (default from mmd.toml)')
    p.add_argument('--state', default=None, help='default: analysis.state in mmd.toml')
    p.add_argument('--src', default=None, help="folder with baselines.csv (default: baselines/ in the state's folder)")
    p.add_argument('--out', default=None, help='default: the --src folder')
    a = p.parse_args()
    src = a.src or f'{folder(load(cohort_version=a.cohort), a.state)}/baselines'
    t = table(fsio.read_csv(f'{src}/baselines.csv'))
    out = f'{a.out or src}/incremental.csv'
    fsio.write_csv(t.round(4), out)
    print('saved', out)
    pd.set_option('display.width', 200)
    print(t.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
