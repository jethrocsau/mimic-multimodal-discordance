"""Cohort summary of the analysed stays of each modality set (the paper's appendix): characteristics by 1-year
outcome (Table 1), the outcome prevalence overall and per fold, and a figure of both. The stays are those the paper
analyses, complete for every model of the set (read from the saved per-model scores of the results run); their
characteristics come from phase0.analysis_dataset (tier L3). Reads mmd's saved outputs and changes nothing in mmd.
Writes summary rows only, no patient-level data.

    cd <repo> && python modality_eda/cohort/cohort_summary.py --out gs://<bucket>/.../cohort_summary
        (on the VM, with the paper run's settings: MMD_RESULTS_RUN, MMD_COHORT_VERSION, MMD_LATE_FUSION)
    -> cohort_table.csv, cohort_table.tex   characteristics by outcome, with standardised mean differences
       cohort_prevalence.csv                deaths and prevalence per set and fold
       fig_cohort_summary.png               prevalence per fold; age by outcome
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from google.cloud import bigquery  # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from mmd import fsio  # noqa: E402
from mmd.analysis.common import Saved  # noqa: E402
from mmd.config import load  # noqa: E402

SETS = {'ecg_notes': ('ECG + note', 'chatts-8b'), 'cxr_notes': ('CXR + note', 'llava-med')}   # set: (label, a model)
COLOUR = {'ECG + note': '#2a78d6', 'CXR + note': '#eb6834'}
QUERY = """SELECT stay_id, age, sex, first_careunit, flag_hf, died_1y, bmi,
                  TIMESTAMP_DIFF(outtime, intime, MINUTE) / 1440 AS los_days,
                  deathtime IS NOT NULL AS died_hospital
           FROM `{project}.{dataset}.analysis_dataset` WHERE level_id = 'L3'"""


def smd_binary(p1, p0):
    s = np.sqrt((p1 * (1 - p1) + p0 * (1 - p0)) / 2)
    return (p1 - p0) / s if s > 0 else np.nan


def smd_cont(x1, x0):
    s = np.sqrt((np.var(x1, ddof=1) + np.var(x0, ddof=1)) / 2)
    return (np.mean(x1) - np.mean(x0)) / s if s > 0 else np.nan


def stays(cfg, modset, model) -> pd.DataFrame:
    """The analysed stays of a set: stay_id, outcome y, fold."""
    s = Saved(cfg, model, modset, 'answer', 'L3')
    return pd.DataFrame(dict(stay_id=s.stays, y=s.y, fold=s.folds))


def describe(d: pd.DataFrame) -> list:
    """(variable, all, survived, died, SMD died vs survived) rows for one set."""
    died, alive = d[d.y == 1], d[d.y == 0]
    med = lambda x, k: f'{np.median(x):.{k}f} [{np.percentile(x, 25):.{k}f}, {np.percentile(x, 75):.{k}f}]'
    pct = lambda m: f'{int(m.sum()):,} ({100 * m.mean():.1f})'
    rows = [('Stays, n', f'{len(d):,}', f'{len(alive):,}', f'{len(died):,}', np.nan),
            ('Died within 1 year, % (prevalence)', f'{100 * d.y.mean():.1f}', '', '', np.nan),
            ('Survivors per death', f'{len(alive) / len(died):.1f}', '', '', np.nan)]

    def cont(name, col, k):
        x1, x0 = died[col].dropna(), alive[col].dropna()
        rows.append((name, med(d[col].dropna(), k), med(x0, k), med(x1, k), smd_cont(x1, x0)))

    def binary(name, m):
        m = m.fillna(False).astype(bool)
        m1, m0 = m[d.y == 1], m[d.y == 0]
        rows.append((name, pct(m), pct(m0), pct(m1), smd_binary(m1.mean(), m0.mean())))

    unit = d.first_careunit.fillna('')
    cont('Age, years, median [IQR]', 'age', 0)
    binary('Female, n (%)', d.sex == 'F')
    binary('Coronary care unit, n (%)', unit.str.contains('(CCU)', regex=False))
    binary('Cardiac vascular ICU, n (%)', unit.str.contains('(CVICU)', regex=False))
    binary('Heart failure code, n (%)', d.flag_hf)
    cont('ICU stay, days, median [IQR]', 'los_days', 1)
    binary('BMI recorded, n (%)', d.bmi.notna())
    binary('In-hospital death, n (%)', d.died_hospital)
    return rows


def table_tex(t: pd.DataFrame) -> str:
    lines = [r'\begin{tabular}{@{}lllll@{}}', r'\toprule',
             r'Characteristic & All & Survived 1 year & Died within 1 year & SMD \\', r'\midrule']
    for name, g in t.groupby('set', sort=False):
        lines.append(rf'\multicolumn{{5}}{{@{{}}l}}{{\textbf{{{name}}}}} \\')
        for r in g.itertuples():
            smd = '' if pd.isna(r.smd) else f'${r.smd:+.2f}$'
            row = f'\\quad {r.variable} & {r.all} & {r.survived} & {r.died} & {smd} \\\\'
            lines.append(row.replace('%', r'\%').replace('[', '{[}').replace(']', '{]}'))
        lines.append(r'\midrule')
    lines[-1] = r'\bottomrule'
    return '\n'.join(lines + [r'\end{tabular}']) + '\n'


def chart(prev: pd.DataFrame, data: dict):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    a = ax[0]
    width = .38
    for i, (name, g) in enumerate(prev[prev.fold != 'all'].groupby('set', sort=False)):
        x = np.arange(len(g)) + (i - .5) * width
        a.bar(x, 100 * g.prevalence, width * .92, color=COLOUR[name], label=name)
        overall = prev[(prev.set == name) & (prev.fold == 'all')].prevalence.iloc[0]
        a.axhline(100 * overall, color=COLOUR[name], lw=1, ls='--')
    a.set_xticks(np.arange(5), [f'fold {k + 1}' for k in range(5)])
    a.set_ylabel('died within 1 year (%)')
    a.set_title('a  Outcome prevalence per fold (dashed: whole set)', loc='left', fontsize=10, fontweight='bold')
    a.legend(frameon=False, fontsize=8, loc='upper right')
    a = ax[1]
    bins = np.arange(18, 101, 4)
    for name, d in data.items():
        for y, ls in ((0, '-'), (1, '--')):
            a.hist(d.age[d.y == y].dropna(), bins=bins, density=True, histtype='step', lw=1.6, ls=ls,
                   color=COLOUR[name], label=f'{name}, {"died" if y else "survived"}')
    a.set_xlabel('age (years)')
    a.set_ylabel('density')
    a.set_title('b  Age by 1-year outcome', loc='left', fontsize=10, fontweight='bold')
    a.legend(frameon=False, fontsize=7.5, loc='upper left')
    for x in ax:
        x.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    return fig


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    a = p.parse_args()
    cfg = load()
    bq = bigquery.Client(project=cfg.project).query(QUERY.format(project=cfg.project, dataset=cfg.dataset)) \
        .to_dataframe().set_index('stay_id')
    rows, prev, data = [], [], {}
    for ms, (name, model) in SETS.items():
        st = stays(cfg, ms, model)
        d = bq.reindex(st.stay_id).reset_index().assign(y=st.y.to_numpy(), fold=st.fold.to_numpy())
        data[name] = d
        agree = bool((d.y == d.died_1y.fillna(-1).astype(int)).all())
        print(f'{name}: {len(d)} stays, {int(d.age.isna().sum())} without characteristics, {int(d.y.sum())} deaths; '
              f'outcome agrees with died_1y: {agree}')
        rows += [dict(set=name, variable=v, all=x, survived=s0, died=s1, smd=smd) for v, x, s0, s1, smd in describe(d)]
        for k, g in [('all', d)] + [(str(int(f) + 1), g) for f, g in d.groupby('fold')]:
            prev.append(dict(set=name, fold=k, stays=len(g), deaths=int(g.y.sum()), prevalence=g.y.mean()))
    t, prev = pd.DataFrame(rows), pd.DataFrame(prev)
    pd.set_option('display.width', 200)
    print(t.to_string(index=False))
    print(prev.round(4).to_string(index=False))
    fsio.write_csv(t, f'{a.out}/cohort_table.csv')
    fsio.write_csv(prev, f'{a.out}/cohort_prevalence.csv')
    fsio.write_text(table_tex(t), f'{a.out}/cohort_table.tex')
    print('saved', fsio.savefig(chart(prev, data), f'{a.out}/fig_cohort_summary.png', dpi=170))


if __name__ == '__main__':
    main()
