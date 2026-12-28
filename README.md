# mimic-multimodal-discordance

Measures how much a multimodal clinical model relies on each input modality, relative to a late fusion of its own
single-modality evidence (M-BLEND). Built on a cardiac ICU cohort from MIMIC-IV; task: 1-year mortality.

The `mmd` package runs every model on one frozen set of perturbed inputs, probes the stored readouts, and compares
each model with its own late fusion. `modality_eda/` holds the validation analyses and the figure report.

## Contents

- [Repository layout](#repository-layout)
- [Pipeline](#pipeline)
- [Requirements](#requirements)
- [Setup](#setup)
- [Usage](#usage)
- [Models](#models)
- [Cohort](#cohort)
- [Reproducibility](#reproducibility)
- [Data use](#data-use)

## Repository layout

```
sql/phase0_dataform/   BigQuery Dataform project: cohort, modality extracts, file manifest
download/              PhysioNet download and checksum verification
mmd/                   Python package and `mmd` CLI: inputs, model runs, analysis, paper figures
modality_eda/          validation analyses grouped by question, and the figure report (see its README)
notebooks/             exploratory charts on the result tables
data/                  local outputs (not tracked); synthetic runs in data/synthetic/
dev/                   local working notes (not tracked)
```

## Pipeline

```
 1. DEFINE (CPU)            2. RUN (GPU)               3. ANALYSE (CPU)            4. COMPARE (CPU)
 cohort, folds, donors  ─►  each input through    ─►   probes per model;      ─►   across models:
 perturbed inputs           each model, once           model vs. its own           paper figures
 (hashed manifest)          (stored readouts)          late fusion
```

| Step | Command | Output |
|---|---|---|
| Define | `mmd data stage`, `mmd cohort build` | cohort tables, 5 fixed folds, matched donors, perturbation manifest |
| Run | `mmd perturb --model <name>` | readouts per record: answer log-odds and hidden states |
| Analyse | `mmd discordance` | cross-fitted probe scores per readout and per single-modality input |
| Compare | `mmd analyze` | Figures 1–3 and S1–S5, with the settings, commit and package versions used |

`mmd analyze` figures:

| Figure | Content |
|---|---|
| 1 | early fusion (the model) vs. late fusion of its single-modality probes |
| 2 | effective note weight ŵ and bias Δw = ŵ − w_ref, per model |
| 3 | training-fold Δw vs. held-out AUROC, per patient group |
| S1–S5 | signal swap, pair-level weight, same-outcome control, Figure 3 without outcome selection, readout states |

Perturbations: modality removed, or replaced by the patient's later record, a same-outcome donor, an opposite-outcome
donor, or a cohort average. Donors are matched on fold, age group and sex.

## Requirements

- Credentialed PhysioNet access to MIMIC-IV, MIMIC-IV-Note, MIMIC-IV-ECG, MIMIC-CXR and MIMIC-CXR-JPG, with a Google
  account linked for BigQuery access to `physionet-data`.
- Google Cloud project: BigQuery, a private Cloud Storage bucket, Compute Engine.
- Python 3.12, [uv](https://docs.astral.sh/uv/), the [gcloud CLI](https://cloud.google.com/sdk/docs/install),
  Node.js (Dataform CLI).
- Hugging Face token for gated models (Gemma, Llama). Store it in Secret Manager or an environment variable.

| Resource | Specification used |
|---|---|
| BigQuery dataset | `phase0`, `US` multi-region (same as `physionet-data`) |
| Bucket | private, single region (`us-central1`); set as `root` in `mmd.toml` |
| Analysis VM | `n2-highmem-32`, same region as the bucket |
| GPU VM | L4 (`g2-standard-8`) or A100, Deep Learning VM image |

The user and VM service accounts need read/write access to the bucket and permission to run BigQuery jobs.

## Setup

**1. Cohort.** Set `defaultProject` in `sql/phase0_dataform/workflow_settings.yaml`, then from the `dataform` branch:

```bash
npm i -g @dataform/cli && gcloud auth application-default login
dataform init-creds && dataform run          # stages: --tags cohort, extract, stay, memo, checks
```

Writes the `phase0` dataset; failed checks go to `phase0_assertions`. See
[`sql/phase0_dataform/README.md`](sql/phase0_dataform/README.md).

**2. Files.** Download and verify the CXR images, reports and ECG waveforms listed in `phase0.x_file_manifest`:

```bash
LIMIT=50 bash download/download_all.sh lists download verify    # trial run
bash download/download_all.sh
```

Credentials come from `.env` (see the script header). Upload to the bucket as
`physionet/<project>/<version>/<relative path>`.

**3. Package.**

```bash
uv sync                                      # analysis environment
uv run mmd setup check                       # settings, bucket and BigQuery access
```

Configuration is read from `mmd.toml`; any key can be overridden with `MMD_<KEY>`:

```toml
[mmd]
root = "gs://<bucket>"
project = "<gcp-project>"
cohort_version = "v2"

[mmd.analysis]
modsets = ["ecg_notes", "cxr_notes"]
state = "answer"                             # readout analysed
other_states = ["prompt", "output"]          # Figure S5
level = "L3"
n_boot = 300
```

macOS: if `uv run` cannot find `mmd`, run `source .venv/bin/activate && export PYTHONPATH="$PWD"`. XGBoost needs
`brew install libomp`.

## Usage

```bash
# define
uv run mmd data stage
uv run mmd cohort build --modset ecg_notes

# run one model (GPU; one environment per model family)
export UV_PROJECT_ENVIRONMENT=.venv-hf-modern HF_TOKEN=...
uv sync --frozen --group hf-modern           # or: llava-med, opentslm, phi3v, med-flamingo, lfm3
uv run --no-sync mmd perturb --model gemma3-4b --smoke 3
uv run --no-sync mmd perturb --model gemma3-4b           # resumable

# analyse and compare
uv run mmd discordance
uv run mmd analyze
```

On GPU machines use `uv run --no-sync` to keep the model packages. `mmd --help` lists all commands.

Validation analyses and the figure report run after `mmd analyze`; commands and outputs are in
[`modality_eda/README.md`](modality_eda/README.md):

```bash
export MMD_RESULTS_RUN=<name>
uv run python modality_eda/prediction/heldout.py --cohort v2
uv run python modality_eda/report/build.py --run lr=<analysis folder> --run xgb=<analysis folder> --out <dir>
```

### Package structure

| Module | Role |
|---|---|
| `modsets`, `records`, `data`, `cohort`, `perturb` | modality sets, record ids, cohort tables, folds, donors, manifest |
| `models/` | one adapter per model; contract in `models/base.py` |
| `runner`, `store` | run missing records, store readouts |
| `analysis/probe`, `discordance`, `encoders` | probes, late-fusion benchmarks, standalone encoders |
| `analysis/common`, `swap`, `noteweight`, `audit` | late-fusion curve; Figures 1, 2, 3 |
| `analysis/pairweight`, `control`, `states` | Figures S2, S3, S5 |
| `analysis/fusion`, `donors` | cross-model summary; donor matching |
| `zoo`, `cli` | per-model orchestration; CLI |
| `config`, `fsio`, `prompts`, `series_prompts` | settings, local/`gs://` I/O, prompt wording |

## Models

14 models, 7 per modality set. Figure order: `mmd/analysis/common.ORDER`.

| Set | Models |
|---|---|
| CXR + note | LLaVA-Med, HuatuoGPT-Vision 7B, BiMediX2 4B, Med-Flamingo 9B, Gemma 3 4B, Llama 3.2 Vision 11B, Qwen2.5-VL 7B |
| ECG + note | ChatTS-8B; OpenTSLM Flamingo (Llama 3.2 1B, Gemma 3 1B, Gemma 3 270M); OpenTSLM soft prompt (Llama 3.2 1B, Gemma 3 270M, LFM3 1.7B) |

Additional adapters in `mmd/models/` (not in the analysis): Qwen3-VL 8B, InternVL3 8B, OpenTSLM 3B, ECG-report text
baselines. `mmd modsets` lists which model runs which set.

Adding a model: write one adapter in `mmd/models/` (reference: `models/gemma.py`) and register it in `MODULES` in
`models/base.py`. Analysis code only sees named arrays, so no other change is needed.

## Cohort

Adults, ICU stay ≥ 24 h, alive at 24 h, first eligible stay per patient. Outcome: death within 1 year of ICU
admission. Baseline window per modality: 72 h before to 24 h after admission.

| Tier | Definition |
|---|---|
| L1 | CCU stay with heart failure (ICD-9 428.x, ICD-10 I50.x) |
| L2 | CCU stay, any diagnosis |
| L3 | CCU or cardiac vascular ICU stay, any diagnosis (analysis tier) |

## Reproducibility

- **Inputs:** one hashed manifest per modality set; the hash is checked at run and analysis time.
- **Keys:** one record id per complete input, used as manifest row, store key and probe lookup.
- **Seeds:** fold split, donor draws, probes and bootstraps use fixed seeds; synthetic runs are seeded per setting.
- **Runs:** `MMD_RESULTS_RUN=<name>` writes an analysis to its own folder; `analysis_settings.json` records the
  settings, commit and package versions. Run from a git checkout so the commit is recorded.
- **Figures:** `modality_eda/report/build.py` redraws every figure from the saved tables, without rerunning models.

## Data use

MIMIC data fall under the PhysioNet credentialed data use agreement. Keep the bucket private and share it only with
credentialed collaborators. `mmd` stores derived data only (embeddings, scores, record ids, results) and reads notes,
images and signals at run time. Do not publish MIMIC data or anything derived from individual records.
