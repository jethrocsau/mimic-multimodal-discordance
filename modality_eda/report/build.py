"""Draw every figure of a study again from saved tables, grouped by the question each one answers.

No model, probe or bootstrap is run here: each figure is drawn by the chart function of the module that owns it
(mmd.analysis.* for the pipeline figures, modality_eda/* for the EDA figures), from the tables that `mmd analyze` and
the EDA scripts saved. Each figure is drawn in the plot style of the script that owns it, so the output matches the
figure that script writes.

Inputs: one analysis folder per probe (the folder with audit.csv, e.g. gs://<bucket>/v2/results/runs/<run>/zoo/answer),
and the folder of the synthetic runs (default data/synthetic). A figure whose tables are missing is skipped, with a note.

Output, one folder per question (the folders of modality_eda/ with the same names):

    recovery/      Test 1: is a known weight recovered?        synthetic_blackbox, synthetic_curves, synthetic_data
    measure/       Test 2: what is each model's bias, and is ŵ a sound measure?
                   fig1_early_vs_late, swap_levels, fig2a_curves, fig2b_weights, figS1_two_swaps, figS2_pair_weight,
                   figS3_same_outcome, figS5_readout, pair_weight_agreement, resampling
    prediction/    Test 3: does the bias predict failure on unseen patients?
                   fig3a_balanced, fig3b_weighted (and *_bars), figS4_selection, heldout, heldout_all_patients;
                   with two probes, the side-by-side figures of prediction/probes.py (probes_*)
    comparison/    Does ŵ beat other measures of modality reliance?   figS6_summary, figS6_baselines, incremental.csv
    prompt_state/  the measure/ and prediction/ figures with the probe on the prompt state (readout_prompt/)

Each file name ends in the probe name (_lr, _xgb) unless it shows all probes.

    python modality_eda/report/build.py --run lr=<LR answer folder> --run xgb=<XGBoost answer folder> --out DIR
        [--synthetic data/synthetic]
"""
import argparse
import os
import shutil
import sys
from contextlib import contextmanager

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # the repository root
from mmd import fsio  # noqa: E402
from mmd.analysis import audit as AU, control as CT, noteweight as NW, pairweight as PW, states as STT  # noqa: E402
from mmd.analysis import swap as SW  # noqa: E402
from modality_eda.comparison import baselines as BL, incremental as INC  # noqa: E402

RC = {'pipeline': plt.rcParams.copy()}                 # mmd.analysis and comparison/: matplotlib's defaults
from modality_eda.measure import pair_weight as PWA, resampling as RS  # noqa: E402
from modality_eda.prediction import heldout as HO, probes as PR  # noqa: E402

RC['eda'] = plt.rcParams.copy()                        # measure/ and prediction/: the style of modality_eda/common.py
plt.rcParams.update(RC['pipeline'])
from modality_eda.recovery import figures as SYN  # noqa: E402

RC['recovery'] = plt.rcParams.copy()                   # recovery/: the style of recovery/figures.py
plt.rcParams.update(RC['pipeline'])

CLF = {'lr': 'Logistic regression', 'xgb': 'XGBoost'}
LEVEL, MARGIN = 'L3', -0.01                            # the level and non-inferiority margin of Figure 1


@contextmanager
def style(kind: str):
    """Draw in the plot style of the script that owns the figure."""
    with plt.rc_context(RC[kind]):
        yield


class Report:
    def __init__(self, out: str):
        self.out, self.saved, self.skipped = out, [], []

    def save(self, fig, group: str, name: str, dpi: int = 160):
        path = f'{self.out}/{group}/{name}.png'
        fsio.savefig(fig, path, dpi=dpi)
        plt.close(fig)
        self.saved.append(f'{group}/{name}.png')

    def skip(self, group: str, name: str, why: str):
        self.skipped.append(f'{group}/{name}: {why}')


def have(src: str, *names: str) -> bool:
    return all(fsio.exists(f'{src}/{n}') for n in names)


def read(src: str, name: str) -> pd.DataFrame:
    return fsio.read_csv(f'{src}/{name}')


def recovery(r: Report, syn: str):
    """Test 1: the trained black boxes (recovery/trained_fusion.py, recovery/figures.py, recovery/illustrate.py)."""
    if not os.path.exists(f'{syn}/trained_fusion_runs.csv'):
        return r.skip('recovery', 'synthetic_*', f'no {syn}/trained_fusion_runs.csv (run recovery/trained_fusion.py)')
    df = pd.read_csv(f'{syn}/trained_fusion_runs.csv')
    with style('recovery'):
        r.save(SYN.blackbox(df), 'recovery', 'synthetic_blackbox', dpi=300)
        r.save(SYN.curves(df), 'recovery', 'synthetic_curves', dpi=300)
    if os.path.exists(f'{syn}/figS_synthetic_data.png'):      # one simulated cohort: illustrate.py simulates it
        os.makedirs(f'{r.out}/recovery', exist_ok=True)
        shutil.copy(f'{syn}/figS_synthetic_data.png', f'{r.out}/recovery/synthetic_data.png')
        r.saved.append('recovery/synthetic_data.png')
    else:
        r.skip('recovery', 'synthetic_data', 'run recovery/illustrate.py')


def measure(r: Report, src: str, k: str, group: str = 'measure', state: str = ''):
    """Test 2: each model's bias (Figures 1, 2, S1-S3, S5) and the checks of the measure (measure/)."""
    sets = [n for n in ('swap_ecg_notes', 'swap_cxr_notes') if have(src, f'{n}.parquet') or have(src, f'{n}.csv')]
    with style('pipeline'):
        if sets:
            t = pd.concat([fsio.read_parquet(f'{src}/{n}.parquet') if have(src, f'{n}.parquet') else read(src, f'{n}.csv')
                           for n in sets], ignore_index=True)
            suffix = f', {state} state' if state else ''
            r.save(SW.fig1(t, LEVEL, suffix, MARGIN), group, f'fig1_early_vs_late_{k}', dpi=170)  # as mmd/analysis/swap.py
            r.save(SW.levels_chart(t), group, f'swap_levels_{k}')
        else:
            r.skip(group, f'fig1_early_vs_late_{k}', 'no swap_<set> tables')
        if have(src, 'note_weight.csv', 'note_weight_curves.csv'):
            nw, cv = read(src, 'note_weight.csv'), read(src, 'note_weight_curves.csv')
            r.save(NW.chart_curves(nw, cv), group, f'fig2a_curves_{k}')
            r.save(NW.chart_weights(nw), group, f'fig2b_weights_{k}')
            r.save(NW.chart_two_swaps(nw, cv), group, f'figS1_two_swaps_{k}')
        else:
            r.skip(group, f'fig2*_{k}', 'no note_weight tables')
        if state:
            return                                      # the checks below exist for the main state only
        if have(src, 'pair_weight.csv', 'pair_weight_bins.csv'):
            r.save(PW.chart(read(src, 'pair_weight.csv'), read(src, 'pair_weight_bins.csv')), group,
                   f'figS2_pair_weight_{k}')
        if have(src, 'same_outcome.csv'):
            r.save(CT.chart(read(src, 'same_outcome.csv')), group, f'figS3_same_outcome_{k}')
        if have(src, 'readout_compare.csv', 'readout_stats.csv'):
            r.save(STT.chart(read(src, 'readout_compare.csv'), read(src, 'readout_stats.csv')), group,
                   f'figS5_readout_{k}', dpi=170)  # as mmd/analysis/states.py
    with style('eda'):
        if have(src, 'pair_weight.csv', 'pair_weight_bins.csv'):
            pw, bins = read(src, 'pair_weight.csv'), read(src, 'pair_weight_bins.csv')
            bins = bins[bins.model.isin(pw.model) & (bins.swap == 'first')]
            r.save(PWA.chart(PWA.agreement(pw, bins)[0], bins), group, f'pair_weight_agreement_{k}', dpi=200)
        if have(src, 'validation/resampling.csv'):
            r.save(RS.chart(read(src, 'validation/resampling.csv')), group, f'resampling_{k}', dpi=200)
        else:
            r.skip(group, f'resampling_{k}', 'no validation/resampling.csv (run measure/resampling.py on the VM)')


def prediction(r: Report, src: str, k: str, group: str = 'prediction'):
    """Test 3: the bias from the training folds against held-out AUROC (Figure 3, S4, prediction/heldout.py)."""
    if not have(src, 'audit.csv', 'audit_stats.csv'):
        return r.skip(group, f'fig3*_{k}', 'no audit tables')
    t, st = read(src, 'audit.csv'), read(src, 'audit_stats.csv')
    with style('pipeline'):
        for fig, name in AU.figures(t, st, CLF.get(k, k)):
            r.save(fig, group, f'{name}_{k}')
    if group == 'prediction':
        a = t[t.identifiable.astype(bool)]
        with style('eda'):
            r.save(HO.chart(a), group, f'heldout_{k}', dpi=200)
            r.save(HO.chart_all_patients(a), group, f'heldout_all_patients_{k}', dpi=200)


def probes(r: Report, runs: dict):
    """Test 3 with the two probes side by side (prediction/probes.py)."""
    if not {'lr', 'xgb'} <= set(runs):
        return r.skip('prediction', 'probes_*', 'needs --run lr=... and --run xgb=...')
    audits = {}
    for k in ('lr', 'xgb'):
        t = read(runs[k], 'audit.csv')
        audits[k] = t[t.identifiable.astype(bool)].reset_index(drop=True)
    with style('eda'):
        for name, fig in PR.figures(audits).items():
            r.save(fig, 'prediction', f'probes_{name}', dpi=200)


def comparison(r: Report, src: str, k: str):
    """Is ŵ better than other measures of modality reliance (comparison/baselines.py, comparison/incremental.py)."""
    b = f'{src}/baselines'
    if not have(b, 'baselines.csv', 'baselines_stats.csv'):
        return r.skip('comparison', f'figS6_*_{k}', 'no baselines/ tables (run comparison/baselines.py on the VM)')
    t, st = read(b, 'baselines.csv'), read(b, 'baselines_stats.csv')
    with style('pipeline'):
        r.save(BL.chart_summary(st), 'comparison', f'figS6_summary_{k}')
        r.save(BL.chart(t, st), 'comparison', f'figS6_baselines_{k}')
    fsio.write_csv(INC.table(t).round(4), f'{r.out}/comparison/incremental_{k}.csv')
    r.saved.append(f'comparison/incremental_{k}.csv')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', action='append', required=True, metavar='PROBE=DIR',
                   help='a probe name and its analysis folder (with audit.csv); repeat for each probe')
    p.add_argument('--synthetic', default=SYN.R.RESULTS, help='folder of the synthetic runs (default data/synthetic)')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    runs = dict(x.split('=', 1) for x in a.run)
    r = Report(a.out)
    recovery(r, a.synthetic)
    for k, src in runs.items():
        measure(r, src, k)
        prediction(r, src, k)
        comparison(r, src, k)
        prompt = f'{src}/readout_prompt'
        if have(prompt, 'audit.csv'):
            measure(r, prompt, k, 'prompt_state', 'prompt')
            prediction(r, prompt, k, 'prompt_state')
    probes(r, runs)
    print(f'{len(r.saved)} files in {a.out}:')
    print('\n'.join(f'  {s}' for s in r.saved))
    if r.skipped:
        print('skipped:')
        print('\n'.join(f'  {s}' for s in r.skipped))


if __name__ == '__main__':
    main()
