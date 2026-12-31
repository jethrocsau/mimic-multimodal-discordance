"""Cached media off against on: the three TSLM-Flamingo ECG models as stored (the language model's generate() called
without open_flamingo's cached-media flag, so from the second answer token on the gated cross-attention to the ECG
added nothing) next to their -xattn reruns (the flag set as Flamingo.generate() does). No model is scored here: the
script reads two finished results runs and lays the same quantities side by side, one row per model and version.

    weights (zoo/<state>/note_weight.csv):  n, the early fusion's DS, w-hat [95% CI], w_MLE, note bias against 1/2
                                            and against w_MLE, and w-hat from the signal swap
    AUROCs (zoo/discordance.csv):           the early fusion and each modality alone, on the same readout and probe
    held-out (zoo/<state>/audit.csv):       training-fold w-hat, AUROC where the note misleads and where the calls
                                            agree, and the early - balanced late gap where the note misleads

Writes cached_media.csv and cached_media.md to --out (default: comparison/ in the new run's state folder).

    python modality_eda/comparison/cached_media.py --old-run gs://mimic-mmd/v2/results/runs/fusion_2026-12-11_14models \
        --new-run gs://mimic-mmd/v2/results/runs/<new run> [--state answer] [--clf XGBoost] [--out DIR]
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # the repository root
from mmd import fsio  # noqa: E402
from mmd.analysis.common import label  # noqa: E402

PAIRS = (('opentslm-flamingo', 'opentslm-flamingo-xattn'),
         ('opentslm-flamingo-gemma', 'opentslm-flamingo-gemma-xattn'),
         ('opentslm-flamingo-gemma270m', 'opentslm-flamingo-gemma270m-xattn'))
LR = 'Logistic regression'


def rows(run: str, state: str, models: list, version: str, clf: str = LR) -> pd.DataFrame:
    nw = fsio.read_csv(f'{run}/zoo/{state}/note_weight.csv')
    au = fsio.read_csv(f'{run}/zoo/{state}/audit.csv')
    dc = fsio.read_csv(f'{run}/zoo/discordance.csv')
    out = []
    for m in models:
        w = nw[nw.model == m]
        if w.empty:
            print(f'   {m}: not in {run}')
            continue
        w = w.iloc[0]
        d = dc[(dc.model == m) & (dc.readout == w.readout) & (dc.benchmark == 'own') & (dc.clf == clf)
               & (dc.level_id == w.level_id)].set_index('mod')
        a = au[au.model == m].iloc[0]
        out.append(dict(model=label(m), version=version, name=m, readout=w.readout, n=int(w.n),
                        auroc_early=d.auroc_reference.iloc[0], auroc_note=d.expected_auroc_only.get(w['first']),
                        auroc_ecg=d.expected_auroc_only.get(w['second']), ds_early=w.ds, w_hat=w.w_hat,
                        w_hat_lo=w.w_hat_lo, w_hat_hi=w.w_hat_hi, w_mle=w.w_stack, bias_half=w.excess_balanced,
                        bias_mle=w.excess_weighted, w_hat_ecg_swap=w.w_hat_second_swap,
                        heldout_w_hat=a.w_hat, auroc_note_misleads=a.auroc_misleading, auroc_agree=a.auroc_agree,
                        gap_note_misleads=a.gap_balanced_misleading))
    return pd.DataFrame(out)


def markdown(t: pd.DataFrame) -> str:
    f = lambda v: f'{v:.2f}'
    s = lambda v: f'{v:+.2f}'
    head = ('| Model | Cached media | Early AUROC | Note-only | ECG-only | ŵ [95% CI] | w_MLE | Δw½ | Δw_MLE '
            '| ŵ, ECG swap | AUROC, note misleads | Gap, note misleads |')
    lines = [head, '|' + '---|' * 12]
    for _, r in t.iterrows():
        lines.append(f'| {r.model} | {r.version} | {f(r.auroc_early)} | {f(r.auroc_note)} | {f(r.auroc_ecg)} '
                     f'| {f(r.w_hat)} [{f(r.w_hat_lo)}, {f(r.w_hat_hi)}] | {f(r.w_mle)} | {s(r.bias_half)} '
                     f'| {s(r.bias_mle)} | {f(r.w_hat_ecg_swap)} | {f(r.auroc_note_misleads)} '
                     f'| {s(r.gap_note_misleads)} |')
    return '\n'.join(lines) + '\n'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--old-run', required=True, help='results run with the stored (cached media off) models')
    p.add_argument('--new-run', required=True, help='results run with the -xattn (cached media on) models')
    p.add_argument('--state', default='answer')
    p.add_argument('--clf', default=LR, help="the probe both runs were scored with (default: %(default)s)")
    p.add_argument('--out', default=None)
    a = p.parse_args()
    old = rows(a.old_run, a.state, [o for o, _ in PAIRS], 'off', a.clf)
    new = rows(a.new_run, a.state, [n for _, n in PAIRS], 'on', a.clf)
    t = pd.concat([old, new], ignore_index=True)
    if t.empty:
        sys.exit('no model of either version found')
    t['order'] = t.model.map({label(o): i for i, (o, _) in enumerate(PAIRS)})
    t = t.sort_values(['order', 'version'], ascending=[True, True]).drop(columns='order')
    out = a.out or f'{a.new_run}/zoo/{a.state}/comparison'
    fsio.write_csv(t, f'{out}/cached_media.csv')
    md = markdown(t)
    fsio.write_text(md, f'{out}/cached_media.md')
    print(md)
    print(f'-> {out}/cached_media.csv, cached_media.md')


if __name__ == '__main__':
    main()
