# modality_eda: the analyses around M-BLEND, grouped by the question each one answers

`mmd analyze` (the pipeline in `mmd/`) computes the measure and the main figures. The scripts here only read its saved
outputs, or simulate data. They change nothing in `mmd/`. Each folder answers one question of the paper, in the order
of the argument:

| Folder | Question | Scripts | Paper |
|---|---|---|---|
| [`cohort/`](cohort/) | What data do we study? | `cohort_summary.py`: Table 1 and the outcome prevalence per fold. The notebooks per modality ([`ecg/`](ecg/), [`cxr/`](cxr/), [`labs/`](labs/), `modality_coverage.ipynb`) explore the raw inputs. | Appendix |
| [`recovery/`](recovery/) | **Test 1.** When the true weight is known, does M-BLEND recover it? | `trained_fusion.py` (trained black boxes with a set or learned weight, simulated states), `mixed_models.py` (the same on real single-modality readouts of two different models), `figures.py`, `illustrate.py` (one simulated cohort), `recovery.py` and `summarise.py` (the recovery sweep) | 4.1, App. B |
| [`measure/`](measure/) | **Test 2.** Is ŵ a sound measure on the real models? (The bias per model itself is Figures 1–2 of `mmd analyze`.) | `pair_weight.py` (ŵ against the weight from single swap pairs), `resampling.py` (intervals that also resample the donors) | Fig. S2, App. |
| [`prediction/`](prediction/) | **Test 3.** Does the bias from the training folds predict failure on unseen patients? | `heldout.py` (every held-out test, one probe), `probes.py` (the same with the two probes side by side), `voters.py` (the tests again with one fixed partition of the held-out patients, every model voting) | Fig. 3, S4; Limitations |
| [`comparison/`](comparison/) | Does ŵ predict harm better than other measures of modality reliance? | `baselines.py` (nine other measures, Figure S6), `incremental.py` (rank variance that ŵ and each measure add) | Fig. S6 |
| [`report/`](report/) | Draw every figure again from the saved tables, in these groups | `build.py` | all |

`common.py` holds the helpers that `measure/`, `prediction/` and `report/` share: the results folder of a state,
rank statistics over models (ρ, leave-one-out range, ρ per set) and the scatter plot.

## Run order

```bash
# Test 1, on any machine (simulated data only; seeded, so a rerun gives the same rows)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run python modality_eda/recovery/trained_fusion.py --jobs 30     # -> data/synthetic/trained_fusion_runs.csv
uv run python modality_eda/recovery/figures.py                      # -> data/synthetic/fig_synthetic_blackbox, _curves
uv run python modality_eda/recovery/illustrate.py                   # -> data/synthetic/figS_synthetic_data
# Test 1b, on a VM in the bucket's region (reads the stored readouts; writes only to --out)
MMD_RESULTS_RUN=<run> uv run python modality_eda/recovery/mixed_models.py --cohort v2 --jobs 30 --out <folder>
# the recovery figure of the paper: real (Test 1b) and simulated (Test 1) black boxes side by side
uv run python modality_eda/recovery/real_and_simulated.py --mixed <folder>/mixed_models_runs.csv --out <dir>

# Tests 2-3 and the comparison, after `mmd analyze` (set MMD_RESULTS_RUN to the run's name; MMD_PROBE_CLF for XGBoost)
uv run python modality_eda/measure/pair_weight.py --cohort v2
uv run python modality_eda/measure/resampling.py --cohort v2 --n-boot 1500 --jobs 8     # many cores (VM)
uv run python modality_eda/prediction/heldout.py --cohort v2
uv run python modality_eda/prediction/voters.py --cohort v2                            # fixed partition check
uv run python modality_eda/comparison/baselines.py --cohort v2                         # VM: scores single inputs
uv run python modality_eda/comparison/incremental.py --cohort v2
uv run python modality_eda/comparison/cached_media.py --old-run <run, cached media off> --new-run <run, -xattn> [--clf ...]

# all figures, from the saved tables of one run per probe (local folders or gs:// paths)
uv run python modality_eda/report/build.py --run lr=<LR run>/zoo/answer --run xgb=<XGBoost run>/zoo/answer --out <dir>
```

The EDA scripts write into the analysis folder of the run: `validation/` (measure/, prediction/) and `baselines/`
(comparison/). `report/build.py` reads from there.

## What `report/build.py` writes

```
<out>/
├── recovery/      synthetic_blackbox, synthetic_curves, synthetic_data
├── measure/       fig1_early_vs_late, swap_levels, fig2a_curves, fig2b_weights, figS1_two_swaps, figS2_pair_weight,
│                  figS3_same_outcome, figS5_readout, pair_weight_agreement, resampling            (_lr, _xgb)
├── prediction/    fig3a_balanced, fig3b_weighted (+ _bars), figS4_selection, heldout, heldout_all_patients (_lr, _xgb);
│                  probes_fig3a_note_misleads, probes_fig3b_calls_agree, probes_fig3c_summary,
│                  probes_fig3d_all_patients, probes_figS_signal_misleads                          (both probes)
├── comparison/    figS6_summary, figS6_baselines, incremental.csv                                 (_lr, _xgb)
└── prompt_state/  the Figure 1-3 and S1, S4 figures with the probe on the prompt state            (_lr, _xgb)
```

It runs no model, probe or bootstrap: each figure comes from the chart function of the module that owns it, drawn
from the saved tables in that module's own plot style. A figure whose tables are missing is skipped with a note.
