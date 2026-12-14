# mimic-multimodal-discordance

When a multimodal model predicts 1-year mortality for a cardiac ICU patient, how much does its answer rely on each
kind of data (clinical note, ECG, chest X-ray, vitals, labs), compared with how much that data tells it on its own?

This repository builds a cardiac ICU cohort from MIMIC-IV, runs a zoo of multimodal language models on the same
systematically perturbed inputs, and compares every model with a **late fusion of its own single-modality evidence**.
The headline question is what a model does when its inputs **disagree**: if one modality is swapped for the record
of a patient with the opposite outcome, is the model misled more, or less, than its own evidence from that modality
justifies?

## Repository

| folder | what it does |
|---|---|
| [`sql/phase0_dataform/`](sql/phase0_dataform/) | BigQuery Dataform project: builds the cohort and extracts each patient's vitals, labs, ECGs, radiology notes and chest X-rays, plus a list of the image and waveform files to download |
| [`download/`](download/) | downloads the files on that list from PhysioNet and checks them against PhysioNet's checksums |
| [`mmd/`](mmd/) | the experiment, as a Python package and the `mmd` command line: perturbed inputs, model runs, analysis and figures |
| [`notebooks/`](notebooks/) | loads the result tables and draws the discordance charts |
| [`modality_eda/`](modality_eda/) | exploratory notebooks per modality and the cohort summary, plus three script folders: [`synthetic/`](modality_eda/synthetic/) (checks on simulated data), [`baselines/`](modality_eda/baselines/) (ŵ against other measures of modality reliance) and [`validation/`](modality_eda/validation/) (more tests of ŵ on the analysis outputs) |
| `data/` | local outputs, not tracked: the synthetic checks write their simulated runs and figures to `data/synthetic/` |
| `dev/` | local working notes, not tracked |

## How mmd works

```
 1. DEFINE (CPU)               2. RUN (GPU)                 3. ANALYSE (CPU)              4. COMPARE (CPU)
 cohort, folds, donors    ─►   every input through     ─►   per model: probes, the    ─►  across models:
 perturbed inputs              every model, once             model against its             early vs late fusion,
 (a frozen manifest)           (stored embeddings)           late-fusion benchmark         weight on each modality
```

1. **Define.** A *modality set* names the modalities a model is given, e.g. `ecg_notes` or `cxr_notes`. For each set,
   `mmd` picks the stays that have every modality, splits them into 5 fixed folds, draws donor patients from the
   same fold, age group and sex, and generates the perturbed inputs: a modality removed, replaced by the patient's
   own later record, by a same-outcome donor's, by an opposite-outcome donor's, or by a cohort average. All of it is
   frozen in one hashed manifest, so every model sees exactly the same inputs.
2. **Run.** Each model has one adapter that turns an input into readouts: the answer's log-odds of "Yes" and hidden
   states (e.g. the mean over the answer tokens). The run is resumable and stores only derived data.
3. **Analyse.** A probe (logistic regression, cross-fitted on the folds) predicts the outcome from a readout. The
   same probe design is fitted on each single-modality input, and a late fusion of those single-modality scores is
   the benchmark: what the model would do if it simply added up its own evidence from each modality.
4. **Compare.** Across the zoo, `mmd analyze` produces the paper's figures for any two-modality set:
   - **Figure 1:** early fusion (the model) against late fusion, with the model's own and with standalone encoders.
   - **Figure 2:** the **note weight ŵ**. Swapping in an opposite-outcome note costs the model a share of its
     discrimination (the discordance sensitivity, DS). ŵ is the weight w at which the late fusion
     w · note-only + (1 − w) · signal-only loses the same share. ŵ − 0.5 is the excess over a balanced late fusion;
     ŵ minus the weight a stacked late fusion learns is the excess over a weighted one.
   - **Figure 3:** whether that excess, estimated on training folds only, predicts held-out accuracy on patients whose
     note or signal is misleading.
   - **Supplementary figures** check the main ones: S1, ŵ from swapping the signal instead of the note; S2, the note's
     weight from individual swap pairs and its dose-response; S3, a same-outcome swap as a control; S4, Figure 3
     without selecting patients on the outcome; S5, Figures 1–3 with the model read at the prompt state or from its
     own yes/no answer.

Three things keep the steps consistent: the **record id** (one string naming one complete input, used as the
manifest row, the store key and the probe lookup), the **manifest hash** (checked when running and analysing), and
the **adapter contract** (analysis never sees a model, only named arrays, so a new model is one new file).

### The package

| module | role |
|---|---|
| `modsets`, `records`, `data`, `cohort`, `perturb` | modality sets, record ids, cohort tables, folds and donors, perturbation strategies and the manifest |
| `models/` | one adapter per model (contract in `models/base.py`) |
| `runner`, `store` | runs the missing records of the manifest through a model and stores the readouts |
| `analysis/probe`, `analysis/discordance`, `analysis/encoders` | probes, the model against its late-fusion benchmarks, standalone encoders |
| `analysis/common`, `swap`, `noteweight`, `audit` | the paper analysis: shared scores and the late-fusion curve; Figures 1, 2 and 3 |
| `analysis/pairweight`, `control`, `states` | supplementary Figures S2, S3 and S5 |
| `analysis/fusion`, `donors` | cross-model summary; donor matching |
| `zoo`, `cli` | runs each step across every model; the `mmd` commands |
| `config`, `fsio`, `prompts`, `series_prompts` | settings, local or `gs://` file access, the question wording (image-text models; series models) |

### Models

The analysis uses 14 models, 7 per set (`analysis/common.ORDER` gives the order of the figures):

| set | models |
|---|---|
| CXR + note | LLaVA-Med, HuatuoGPT-Vision 7B, BiMediX2 4B, Med-Flamingo 9B, Gemma 3 4B, Llama 3.2 Vision 11B, Qwen2.5-VL 7B |
| ECG + note | ChatTS-8B; OpenTSLM Flamingo (Llama 3.2 1B, Gemma 3 1B, Gemma 3 270M); OpenTSLM soft prompt (Llama 3.2 1B, Gemma 3 270M, LFM3 1.7B) |

None was trained on MIMIC, as far as their papers and model cards report. `mmd/models/` also has adapters that the
analysis does not use (Qwen3-VL 8B, InternVL3 8B, OpenTSLM 3B, and text baselines that read the ECG machine report).
`mmd modsets` lists which model runs which set. To add a model, write one adapter in `mmd/models/`
(`models/gemma.py` is a complete example) and add its module to `MODULES` in `models/base.py`.

## The cohort

Adults with an ICU stay of at least 24 hours who did not die in its first 24 hours, first eligible stay per patient,
in three nested tiers:

| tier | definition |
|---|---|
| L1 | coronary care unit (CCU) stay with a heart failure code (ICD-9 428.x, ICD-10 I50.x) |
| L2 | CCU stay, any diagnosis |
| L3 | CCU or cardiac vascular ICU stay, any diagnosis |

The outcome is death within one year of ICU admission. Each modality's baseline record comes from 72 hours before to
24 hours after ICU admission.

## Setup

### Requirements
- Credentialed PhysioNet access to MIMIC-IV, MIMIC-IV-Note, MIMIC-IV-ECG, MIMIC-CXR and MIMIC-CXR-JPG, with your
  Google account linked for BigQuery access to `physionet-data`.
- A Google Cloud project with BigQuery, a private Cloud Storage bucket and, for model runs, an L4 or A100 GPU.
- Python 3.12 and [uv](https://docs.astral.sh/uv/); a Hugging Face token for the gated models (Gemma, Llama).

### Google Cloud set-up

| item | what to set up |
|---|---|
| tools | the [gcloud CLI](https://cloud.google.com/sdk/docs/install); Node.js with npm, for the Dataform CLI |
| APIs | BigQuery, Cloud Storage and Compute Engine, enabled in your project |
| BigQuery | the `phase0` dataset goes in the `US` multi-region, the region of `physionet-data` |
| bucket | private, one region (this study: `us-central1`); `mmd.toml` `root` points to it |
| login | `gcloud auth login` and `gcloud auth application-default login`, with the Google account linked to PhysioNet |
| analysis VM | many CPU cores and memory, in the bucket's region (this study: `n2-highmem-32`); the nested audit reads every stored vector |
| GPU VM | an L4 (`g2-standard-8`) or an A100, with a Deep Learning VM image (NVIDIA driver and CUDA installed); ask for GPU quota first |

The account that runs `mmd` and the VMs' service accounts need read and write access to the bucket and permission
to run BigQuery jobs in your project. Keep the Hugging Face token in Secret Manager or an environment variable, never
in the repository.

### 1. Build the cohort
Set `defaultProject` in `sql/phase0_dataform/workflow_settings.yaml`, then (from the `dataform` branch, which holds
the project at the repository root):
```bash
npm i -g @dataform/cli && gcloud auth application-default login
dataform init-creds && dataform run          # or stage by stage: --tags cohort, extract, stay, memo, checks
```
This writes the `phase0` dataset. Failed checks go to `phase0_assertions`. The tables, tags and settings are
described in [`sql/phase0_dataform/README.md`](sql/phase0_dataform/README.md).

### 2. Get the files
```bash
LIMIT=50 bash download/download_all.sh lists download verify    # try a few files first
bash download/download_all.sh                                   # size, tables, lists, download, verify
```
It fetches the CXR images, reports and ECG waveforms on `phase0.x_file_manifest` and checks each against
PhysioNet's checksums; settings and the PhysioNet login come from a `.env` file (see the script's header). Put the
files in the bucket as `physionet/<project>/<version>/<relative path>`, the paths PhysioNet uses.

### 3. Install and configure
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone <repo-url> && cd mimic-multimodal-discordance
uv sync                                      # analysis only; model runs add a group, see below
uv run mmd setup check                       # settings, bucket and BigQuery access
```
Settings live in `mmd.toml` at the repository root, and any of them can be overridden with an `MMD_<KEY>`
environment variable:
```toml
[mmd]
root = "gs://<bucket>"                       # everything mmd reads and writes
project = "<gcp-project>"
cohort_version = "v1"                        # a new value starts a separate cohort

[mmd.analysis]                               # the paper analysis (mmd analyze)
modsets = ["ecg_notes", "cxr_notes"]         # two-modality sets
state = "answer"                             # the readout analysed
other_states = ["prompt", "output"]          # readouts compared with it (Figure S5)
level = "L3"                                 # the tier
n_boot = 300                                 # bootstrap resamples
```
On macOS, if `uv run` cannot find `mmd`, use `source .venv/bin/activate && export PYTHONPATH="$PWD"` and call `mmd`
directly; XGBoost also needs `brew install libomp`.

## Running

```bash
# 1. define
uv run mmd data stage                        # cohort tables from BigQuery
uv run mmd cohort build --modset ecg_notes   # recipients, folds, donors, the manifest

# 2. run a model (GPU; each model family has its own environment)
export UV_PROJECT_ENVIRONMENT=.venv-hf-modern HF_TOKEN=hf_...
uv sync --frozen --group hf-modern           # or: llava-med, opentslm, phi3v, med-flamingo, lfm3
uv run --no-sync mmd perturb --model gemma3-4b --smoke 3     # check a few inputs first
uv run --no-sync mmd perturb --model gemma3-4b               # the full run; rerun to resume

# 3-4. analyse and compare
uv run mmd discordance                       # each model against its late-fusion benchmarks
uv run mmd analyze                           # Figures 1-3, S1-S5, and the settings, commit and versions used
```
On the GPU machine always use `uv run --no-sync`, so the model packages are kept. `mmd --help` lists every command,
and `MMD_RESULTS_RUN=<name>` writes a re-analysis to its own results folder.

## Synthetic checks

The scripts in `modality_eda/synthetic/` test M-BLEND on simulated data, where the right answer is known, and write
their outputs to `data/synthetic/`. They use no MIMIC data, and they read ŵ with the study's own estimator
(`mmd.analysis.common`, and the study's probe). `data/` is not tracked, so the outputs stay local.

| script | what it does | where to run |
|---|---|---|
| `recovery.py` | simulated models with a set weight: is the weight recovered through the probes, and what happens when the model is not a late fusion or one modality is weak | many cores (VM) |
| `trained_fusion.py` | trained black boxes: a small early-fusion network, trained then frozen, with a modality bias set in its fusion layer (`attention`), learned by dropping the ECG (`corrupt`) or the note (`corrupt_note`) in a share of training stays, or put in the encoding as a control (`shared`); ŵ from its hidden states against the network's own white-box share | many cores (VM), about 2 minutes on 30 |
| `figures.py` | two figures from `trained_fusion_runs.csv`: `fig_synthetic_blackbox` (how each modality is generated, and the bias M-BLEND recovers against the bias set in the black box's fusion) and `fig_synthetic_curves` (each network's equivalence curve, the black box's own DS and the recovered ŵ, per cohort and weight) | laptop, seconds |
| `illustrate.py` | one simulated cohort, step by step: evidence by outcome, the weight, the note swap, the probes, the curve (`figS_synthetic_data`) | laptop, seconds |
| `summarise.py` | table and figure of the `recovery.py` sweep | laptop, seconds |

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run python modality_eda/synthetic/trained_fusion.py --jobs 30     # -> data/synthetic/trained_fusion_runs.csv
uv run python modality_eda/synthetic/figures.py                      # -> data/synthetic/fig_synthetic_blackbox, fig_synthetic_curves (.pdf / .png)
uv run python modality_eda/synthetic/illustrate.py                   # -> data/synthetic/figS_synthetic_data.pdf / .png
uv run python modality_eda/synthetic/recovery.py --jobs 30 && uv run python modality_eda/synthetic/summarise.py
```
Every run is seeded from its settings, so a rerun gives the same rows. Everything in `data/synthetic/` is simulated.

## Baselines and validation

These scripts read the outputs of `mmd analyze` (run it first) and write into the analysis folder of the state.
Set `MMD_RESULTS_RUN` to the same name that the analysis used.

| script | what it does | output |
|---|---|---|
| `baselines/baselines.py` | ŵ against other measures of modality reliance (swap drops, ablation drops, Shapley shares), all from the training folds: which one predicts harm on held-out patients, and which one stays unrelated to the controls (Figure S6) | `baselines/` in the audit folder |
| `validation/heldout.py` | held-out tests of ŵ: model AUROC and the early − late fusion gap when the note misleads, two controls where the calls agree, and the note weight without swaps | `validation/heldout.*` |
| `validation/pair_weight.py` | rank agreement of ŵ with the note weight from single swap pairs, and the dose-response | `validation/pair_weight_agreement.*` |
| `validation/resampling.py` | intervals of ŵ and DS under a bootstrap that also resamples the swap donors | `validation/resampling*` |

```bash
export MMD_RESULTS_RUN=<name>
uv run python modality_eda/baselines/baselines.py --cohort v2 [--state answer|prompt|output]
uv run python modality_eda/validation/heldout.py --cohort v2 [--state ...]
uv run python modality_eda/validation/pair_weight.py --cohort v2
uv run python modality_eda/validation/resampling.py --cohort v2 --n-boot 1500 --jobs 8     # many cores (VM)
```

## Data use

MIMIC data are covered by the PhysioNet credentialed data use agreement. Keep the bucket private and share it only
with credentialed collaborators. `mmd` stores only derived data (embeddings, scores, record ids, results) and reads
notes, images and signals at run time. Never put MIMIC data, or anything derived from individual records, in a public
repository or on a public model hub.
