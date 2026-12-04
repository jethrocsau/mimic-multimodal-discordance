# mmd: modality discordance across a model zoo

**The question:** when a multimodal model predicts 1-year mortality for a cardiac ICU stay, how much does its answer
rely on each modality (chest X-ray, ECG, radiology note, …), compared with how much that modality tells it on its own?

`mmd` gives every model exactly the same **perturbed inputs**: a modality removed, replaced by the patient's own later
record, by another patient's record, or by a cohort average. It measures how far each perturbation moves the model's
risk estimate, and puts every model in one comparable table.

The **discordance analysis** (`mmd discordance`) asks the sharper question: when one modality *conflicts* with the
rest (it comes from a patient with the opposite outcome), is the model misled by it more than the model's own evidence
from that modality justifies? It compares each model with a late-fusion benchmark built from the model's own
single-modality evidence, put through the same perturbations ([Discordance](#discordance-against-a-late-fusion-benchmark)).

Contents: [1 How it fits together](#1-how-it-fits-together) · [2 Concepts](#2-concepts) ·
[3 Setup](#3-setup) · [4 Running it](#4-running-it) · [5 Where everything goes](#5-where-everything-goes) ·
[6 Models](#6-models) · [7 Known gaps](#7-known-gaps)

---

## 1. How it fits together

### Four steps
```
 1. DEFINE                    2. RUN (GPU)                 3. ANALYSE (CPU)            4. COMPARE
 what is studied              each input through a model   per model, per set           across models

 modsets.py  modality set     runner.py                    analysis/discordance.py      analysis/fusion.py
 data.py     slot tables  ─►  models/  (adapters)      ─►  analysis/encoders.py     ─►  fusion level and
 cohort.py   recipients,      store.py (embeddings)        analysis/probe.py            excess discordance
             folds, donors                                 (model vs late-fusion        across models
 perturb.py  strategies ──► frozen manifest                benchmark, per modality)

 zoo.Zoo runs every step for every model ·  cli.py exposes each step as an `mmd` command
 shared: config.py (settings, paths) · fsio.py (local / gs:// IO) · records.py (record ids) · prompts.py
```
- **Steps 1 and 2 run once.** The manifest is frozen, and each input goes through each model once.
- **Steps 3 and 4 read only stored embeddings.** They need no GPU and can be rerun freely.
- **Step 2 is resumable.** Rerunning it only fills in missing inputs.

### The modules
| step | module | what it owns |
|---|---|---|
| define | `modsets.py` | modality keys (`e` ECG, `x` CXR, `v` vitals, `l` labs, `n` note), `ModalitySet`, the registry of named sets |
| define | `records.py` | the record id: one string naming one complete model input |
| define | `data.py` | the cohort tables; per modality, which record fills each stay's `first` (baseline) and `last` (follow-up) slot; image / ECG / note loaders |
| define | `cohort.py` | `TierCohort` (recipients and fixed folds per tier), `DonorPlan` (donors per recipient), `Manifest` (all of it frozen and hashed) |
| define | `perturb.py` | the perturbation strategies, the configurations they generate, `build_manifest` |
| run | `models/` | one `Adapter` per model (contract in `models/base.py`): a `Sample` in, readouts out |
| run | `runner.py` | the manifest's missing records → adapter → store; plan, smoke test, cohort-mean injection |
| run | `store.py` | `EmbeddingStore`: one folder per model of readouts keyed by record id, with its index and run log |
| analyse | `analysis/probe.py` | `Embeddings` (record ids → feature matrix) and `Probe` (scaler → PCA → classifier); the adapters' lookup readouts use it too |
| analyse | `analysis/discordance.py` | the discordance analysis: `ModelData` (one model's stored data, read only), the model track and the late-fusion benchmarks (`own`, `prefusion`), the metrics, `Result` |
| compare | `analysis/fusion.py` | fusion level and excess discordance across the zoo, from the discordance tables (`mmd fusion`) |
| compare | `analysis/common.py` | what the paper figures share: the state each reads (`answer` main, `prompt` sensitivity), the models in figure order, the saved per-stay scores, DS and excess |
| compare | `analysis/swap.py` | Figures 1 and 1b: late fusion with each model's own and every swapped signal encoder against its early fusion, from the saved per-stay scores (`mmd swap`) |
| compare | `analysis/noteweight.py` | Figure 2: modality bias, excess DS on one scale (−1 only the signal, 0 balanced late fusion, +1 only the note) from the note and the signal swap (`mmd note-weight`) |
| compare | `analysis/audit.py` | Figure 3: discordance sensitivity to a misleading note from training folds only (nested cross-fitting) against held-out AUROC on all patients and on those whose note / signal is misleading (`mmd audit`) |
| analyse | `analysis/encoders.py` | standalone single-modality encoders (`{emb}/encoders/`), staged per set, as `encoder:<name>` benchmarks |
| — | `zoo.py` | `Zoo`: the orchestration layer every model plugs into (cohort, perturb, discordance across models) |
| — | `cli.py` | the `mmd` commands, each a thin call into `Zoo` |
| — | `config.py`, `fsio.py`, `prompts.py` | settings and paths, local / `gs://` file access, the shared question wording |

### What ties the steps together
1. **The record id.** `12345|e:first|x:d9876:first|n:first` means stay 12345 with its own baseline ECG and note, but
   the CXR of donor stay 9876. That one string is the manifest row, the store key, the resume check and the probe's
   lookup.
2. **The manifest hash.** Each modality set has one frozen manifest. `perturb` records its hash and `discordance`
   checks it, so every model is run and analysed on exactly the same inputs.
3. **The adapter contract.** Analysis never sees a model, only named arrays (`yes_probability`,
   `answer_mean_state`, …). Adding a model means writing one adapter.

---

## 2. Concepts

### Stays, recipients and reference inputs
The unit is one ICU **stay**. A **recipient** is a stay with a baseline record of every modality in the set, so it
can be given perturbed inputs. Its **reference input** is its own baseline records, unchanged; every perturbation is
compared against it. The outcome is death within one year of the ICU admission.

### Tiers
The cohort has three nested tiers, `L1 ⊂ L2 ⊂ L3`, from the narrowest cardiac ICU definition to the broadest. Every
analysis runs separately per tier.

### Probes
A **probe** is a small classifier (logistic regression or XGBoost) trained to predict the outcome from one stored
readout of the model, such as the hidden state at the last prompt token. It asks what the model's internal
representation knows about mortality, separately from what the model answers. The probe is trained on reference
inputs only, then applied unchanged to the perturbed inputs: if a perturbation moves the probe's risk, the model's
representation changed in an outcome-relevant way.

### Folds
Probes are trained and tested by 5-fold cross-validation. Within each tier, the recipients are split once into
`n_splits` (5) groups, the **folds**, each with the same mix of age group × sex × outcome:
```
           fold 1  fold 2  fold 3  fold 4  fold 5
round 1    test    train   train   train   train
round 2    train   test    train   train   train
 ...
round 5    train   train   train   train   test
```
In each round the probe is fitted on the reference inputs of the four training folds and scores the test fold's
stays, on their reference input and on every perturbation of it. After five rounds every stay has been scored once,
by a probe that never saw it. Donors for swaps also come from the recipient's test fold, so the probe never trained
on the stay whose record is swapped in. The folds are saved in the manifest: every model is tested on the same split.

### Modality sets
A set is a name plus two or more modality keys. `cxr_notes = (x, n)` and `ecg_notes = (e, n)` are built in. Add your
own in `mmd.toml` (`[mmd.modsets] cxr_ecg_notes = ["e", "x", "n"]`), with `--define cxr_ecg_notes=e,x,n` on any
command, or with `MMD_MODSETS="cxr_ecg_notes=e,x,n"`.
- Each set gets its own manifest, run records and results.
- A recipient needs a baseline record of **every** modality in the set, so larger sets have fewer recipients.

### Slots
For each modality, every stay has a `first` record from its baseline window and, when one exists, a `last` record
(the latest one in its follow-up window):
- **x (CXR):** the latest frontal baseline film (a lateral one only when there is no frontal film);
- **e (ECG):** the earliest baseline ECG;
- **n (note):** the earliest baseline radiology report, cut to `note_chars` characters in the prompt.

### Perturbation strategies
Each strategy replaces a **subset** of the set's modalities and keeps the rest at the stay's own baseline record.

| strategy | family (in tables) | the perturbed modalities become |
|---|---|---|
| (always) | `reference` | nothing perturbed: the stay's own baseline records |
| `ablate` | `ablate` | removed from the input |
| `within_patient` | `temporal` | the stay's own latest follow-up record |
| `matched_patient` | `matched` | a same-outcome donor's baseline record |
| `matched_label_swap` | `counterfactual` | an opposite-outcome donor's baseline record |
| `cohort_mean` | `mean` | signals: the cohort-mean signal features (projector output); the note is removed |

- **`max_order` (default 2)** caps how many modalities are perturbed at once. Subsets are combinations: k modalities
  give Σ_{r ≤ max_order} C(k, r) subsets (k = 5: 5 + 10 = 15).
- **Donor, mean and ablate subsets stop at k − 1**, because replacing everything leaves nothing of the patient in the
  input. Within-patient may replace all k.
- **A joint donor swap takes every perturbed modality from the same donor.**
- **Donors** come from the recipient's own test fold and age group × sex cell, so a probe never trains on its donors.
  Each recipient has `n_draws` (20) donors; the first `n_draws_model` (5) get a model pass.
- **Core arms always run:** the reference and each "only modality m" input, because the information share needs them.
- **Inputs per recipient** (all strategies, max_order 2): 28 for two modalities, 79 for three, 201 for five.
  `mmd modsets` prints this per set.
- **Prompt factors:** tier L1's reference and single-modality label swaps are also run with the other slot order and
  two paraphrased questions, to check that results do not hinge on the wording. They are marked in a `factor` column
  and left out of the standard analysis; skip them with `perturb --no-factors`.

### Readouts (what a model pass stores)
All are final-layer hidden states unless noted:

| readout | meaning |
|---|---|
| `yes_probability` | P(Yes) / (P(Yes) + P(No)) for the first answer token after "Answer:" |
| `yes_log_odds` | log P(Yes) − log P(No), the same quantity unsquashed: it still ranks stays when `yes_probability` rounds to 1.0 (Gemma 3, Qwen2.5-VL) |
| `prompt_last_state` | state at the last prompt token |
| `prompt_mean_state` | mean over every prompt token |
| `signal_mean_state` | mean over the image or ECG tokens |
| `answer_mean_state` | mean over the generated answer tokens |
| `answer_text` | the decoded answer |
| `encoder_mean`, `projector_mean` | the signal's vector before fusion: the vision-encoder output, and the projector output fed to the language model |

### Discordance against a late-fusion benchmark
`mmd discordance` (`analysis/discordance.py`) scores four inputs per modality m, all on the same stays:

| arm | the input |
|---|---|
| reference | every modality the stay's own |
| without m | m removed |
| matched m | m from a same-outcome donor (5 draws) |
| counterfactual m | m from an opposite-outcome donor (5 draws): m now **conflicts** with the rest |

A donor arm's AUROC is the mean over the draws of one AUROC per draw (averaging scores over donors first would inflate
the matched AUROC and deflate the counterfactual one). With capture = AUROC(reference) − 0.5, what the model knows
above chance:

| measure | formula | reads as |
|---|---|---|
| necessity | (AUROC(reference) − AUROC(without m)) / capture | share of what the model knows lost when m is absent |
| discordance sensitivity | (AUROC(reference) − AUROC(counterfactual m)) / capture | share lost when m conflicts (above 1: below chance) |
| substitution effect | AUROC(reference) − AUROC(matched m) | negative control: another patient's record with the same outcome; ≈ 0 |
| expected … | the same, on the **late-fusion benchmark** | what the loss would be if the model just added up its own single-modality evidence |
| **excess discordance sensitivity** | discordance sensitivity − expected discordance sensitivity | **> 0: m misleads the model more than its own evidence from m justifies; < 0: the model discounts m** |
| modality bias score, total modality bias | conflict share − expected conflict share; ½ Σ \|score\| | where across modalities the excess sits; one number per model |

**The late-fusion benchmarks.** Even an unbiased model loses more when a modality conflicts than when it is absent,
so discordance sensitivity alone has no natural zero. For each modality, a probe fitted on that modality's
single-input evidence gives log-odds; the benchmark's score is their average. The same arms go through it (in a
donor arm the donor's single-modality log-odds replace the stay's), and the excess is the model's value minus the
benchmark's. Two benchmarks, both in every table (column `benchmark`):

| benchmark | the signal's evidence | the note's evidence |
|---|---|---|
| `own` (late fusion, LLM) | the readout itself on the signal-only input | the readout itself on the note-only input |
| `prefusion` (late fusion, encoder + note) | the signal encoder's output, before the LLM (`ENCODER_READOUT`) | the prompt state on the note-only input |

`prefusion` is the same for every readout of a model, so the answer, the answer state and the prompt state are all
measured against the evidence available before fusion.

**Standalone encoders** (`analysis/encoders.py`): `encoder:<name>` is `prefusion` with the signal read by an encoder
outside the zoo, from the embeddings in `{emb}/encoders/` (CXR: `medsiglip`, `chexfound`, `evax`, `xrv-resnet`,
`xrv-densenet`, `chexagent`, `elixir`; ECG: `hubert-ecg`). Same cohort, arms, donors, probe and note evidence; only
the signal's representation changes, so it asks whether a specialist encoder carries more than the model's own.
`mmd encoders stage` reads each (up to 96 GB) source once and keeps the signals of the set's manifest
(`{emb}/encoders/staged/<set>/<name>.npz`); then `mmd discordance --benchmarks own,prefusion,encoder:medsiglip,...`.
Several of the CXR encoders were trained on MIMIC-CXR images (not on outcomes): read their AUROC as an upper
reference. The per-modality table also gives `expected_auroc_only` (the
benchmark's single-modality AUROC), so the best single modality and both late fusions sit next to early fusion
(`auroc_reference`).

**One probe design.** Every probe, on the model track and in every benchmark, is the readout's pipeline
(StandardScaler → PCA-512 → classifier) Platt-calibrated by an inner 3-fold cross-validation (`Readout.estimator`),
so tracks differ only in their input.

**Readouts.** Every metric is computed for the model's own answer (`yes_log_odds`, else the logit of P(Yes)) and for
every hidden-state readout × classifier (logistic regression; XGBoost where installed). Probes are cross-fitted on
the manifest folds, and donors come from the recipient's own fold, so no probe scores a stay it was trained on.

**Alongside, per model and tier:** a demographic baseline (age + sex alone, same stays: what any model should beat);
`low_capture` (capture < 0.05, where every ratio is noise); `benchmark_valid` (the benchmark reaches the best single
modality's AUROC; read expected and excess values only where it does); `max_substitution_effect` (the negative
control). Every model of a modality set is analysed on the **same stays**: per tier, those with every arm, draw and
donor input stored for every model chosen that has that tier (a model run on L1 only constrains L1;
`results/zoo/discordance_cohort_<set>`).

**Fusion across the zoo** (`mmd fusion`, `analysis/fusion.py`), from the discordance tables only:
`fusion_levels` (AUROC per tier: best single modality, early fusion, every late fusion), `fusion_excess` (every
tier: the note's excess discordance sensitivity against late fusion (encoder + note), one box per stage — prompt state,
answer state, answer — per set; and the AUROC lost by fusing, early − late fusion (encoder + note), against it with
one least-squares line; unreliable readouts hollow and left out), and the tables `fusion_stats` (least-squares fits: early on late
fusion; ΔAUROC on each discordance measure) and `fusion_value`.

---

## 3. Setup

### Prerequisites
- The cohort tables in BigQuery (`phase0`, built by [sql/phase0_dataform](../sql/phase0_dataform/)).
- The CXR JPGs and ECG files in the bucket (see [Raw files](#raw-files)).
- Credentialed PhysioNet access to MIMIC-IV, MIMIC-CXR(-JPG) and MIMIC-IV-ECG.
- A Hugging Face token whose account has accepted the terms of every gated model you run (`google/gemma-3-4b-it`,
  `google/gemma-3-1b-pt` for `opentslm-sp-gemma`, `meta-llama/Llama-3.2-11B-Vision-Instruct` for
  `llama3.2-vision-11b`, `meta-llama/Llama-3.1-8B-Instruct` for `llama3.1-8b` and `llama3.1-8b-tsfeat`,
  `meta-llama/Llama-3.2-1B` / `-3B` for the OpenTSLM Llama checkpoints, `google/gemma-3-1b-pt` for the OpenTSLM
  Gemma ones). Qwen3-VL, Qwen3-8B, ChatTS-8B and InternVL3 are not gated.

### Google Cloud: project, bucket, machines
```bash
gcloud auth login
gcloud config set project <your-gcp-project>
gcloud services enable compute.googleapis.com storage.googleapis.com bigquery.googleapis.com

# a private bucket in the GPU region
gcloud storage buckets create gs://<bucket> --location us-central1 \
    --uniform-bucket-level-access --public-access-prevention
# access for collaborators (PhysioNet-credentialed only), ideally through a group
gcloud storage buckets add-iam-policy-binding gs://<bucket> \
    --member group:<group>@<domain> --role roles/storage.objectAdmin
```
Set a budget alert on the project (Billing → Budgets & alerts).

Two machines cover everything:

| machine | for | create |
|---|---|---|
| CPU VM | define, analyse, compare | `gcloud compute instances create mmd-cpu --zone us-central1-a --machine-type e2-highmem-8 --image-family debian-12 --image-project debian-cloud --boot-disk-size 50GB --scopes cloud-platform` |
| GPU VM (Spot, 1× L4) | step 2, `perturb` | `gcloud compute instances create mmd-gpu --zone us-central1-a --machine-type g2-standard-8 --accelerator type=nvidia-l4,count=1 --provisioning-model SPOT --instance-termination-action STOP --maintenance-policy TERMINATE --boot-disk-size 200GB --image-family pytorch-latest-gpu --image-project deeplearning-platform-release --metadata install-nvidia-driver=True --scopes cloud-platform` |

- **Connect** with `gcloud compute ssh <name> --zone us-central1-a`. Run long commands inside `tmux`
  (`sudo apt-get install -y tmux`, `tmux new -s mmd`; detach with Ctrl-b d, reattach with `tmux attach -t mmd`), so
  they survive a dropped connection.
- **Stop each VM when it is idle:** `gcloud compute instances stop <name> --zone us-central1-a`. A stopped VM bills
  only its disk.
- **GPU errors:** a quota error means requesting `GPUS_ALL_REGIONS` = 1 under IAM & Admin → Quotas; "resource not
  available" means the zone has no L4s left, so try `us-central1-b` or `-c`.
- **A laptop works as the CPU machine** too, after `gcloud auth application-default login` (on macOS also
  `brew install libomp` for XGBoost; without it the analysis uses logistic regression only and says so).

### Raw files
`mmd` reads each image or waveform from `{raw_root}/<physionet project>/<version>/<relative path>`, with the
project, version and relative path taken from `phase0.x_file_manifest`. For example:
```
gs://<bucket>/physionet/mimic-cxr-jpg/2.0.0/files/p10/p10000032/s50414267/<dicom_id>.jpg
gs://<bucket>/physionet/mimic-iv-ecg/1.0/files/p1000/p10000032/s40689238/40689238.hea  (+ .dat)
```
[download/download_all.sh](../download/download_all.sh) fetches exactly the files on that manifest. Upload them
under `gs://<bucket>/physionet/`, extracted and keeping their relative paths, **before** building a CXR cohort: only
films that exist are used.

### Install and configure (each machine)
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.local/bin/env
git clone <repo-url> && cd mimic-multimodal-discordance
uv sync                                  # core only: define, analyse, compare (no torch)
```
The defaults point at this project's bucket (`gs://mimic-mmd`) and GCP project, so with access to those no
configuration is needed. To use your own, create `mmd.toml` in the repository root (git-ignored; the `[mmd]` header
is required) or set the matching `MMD_*` environment variables:
```toml
[mmd]
root = "gs://<bucket>"                   # everything mmd reads and writes lives under here
project = "<your-gcp-project>"
cohort_version = "v1"                    # a new value starts a fresh, separate cohort
# dataset = "phase0"                     # the BigQuery dataset with the cohort tables
# raw_root = "gs://<bucket>/physionet"   # CXR / ECG files (default {root}/physionet)
# strategies = ["all"]                   # which strategies the manifests hold
# max_order = 2                          # at most this many modalities perturbed at once

[mmd.modsets]                            # optional: sets beyond cxr_notes / ecg_notes
# cxr_ecg_notes = ["e", "x", "n"]
```
Every key can also be set as an environment variable, `MMD_<KEY>` (e.g. `MMD_ROOT`). The remaining settings, with
their defaults:

| key | default | meaning |
|---|---|---|
| `levels` | L1, L2, L3 | the tiers analysed |
| `n_splits` | 5 | folds per tier |
| `n_draws` | 20 | donors drawn per recipient |
| `n_draws_model` | 5 | of those, how many get a model pass |
| `note_chars` | 1200 | the note is cut to this many characters in the prompt |
| `chunk` | 200 | records per stored chunk file |
| `pca_dim` | 512 | vector readouts are reduced to at most this many PCA components before probing |

Check the setup:
```bash
uv run mmd setup check                   # settings; bucket and BigQuery reachable; torch / CUDA if installed
uv run mmd modsets                       # sets, which models can run each, inputs per recipient
```

**macOS: `ModuleNotFoundError: No module named 'mmd'`.** macOS can flag files inside `.venv` as hidden, and Python
3.12 skips a hidden `.pth` file, so the editable install of `mmd` is not found (`uv run` re-applies the flag). Activate
the environment and point Python at the repository instead, once per terminal:
```bash
source .venv/bin/activate && export PYTHONPATH="$PWD"
mmd setup check                          # then run mmd directly, without `uv run`
```
XGBoost on macOS also needs `brew install libomp`; without it the analyses use logistic regression only.

---

## 4. Running it

### Step 1: define (CPU)
```bash
uv run mmd data stage                    # BigQuery cohort tables -> {root}/v1/data/*.parquet
uv run mmd cohort build --modset cxr_notes
uv run mmd cohort build --modset ecg_notes
uv run mmd cohort build --modset cxr_ecg_notes --define cxr_ecg_notes=e,x,n --strategies all --max-order 2
```
`cohort build` prints the recipients per tier, the donor balance (standardised mean differences of age and sex) and
the configurations per strategy and order, then saves the manifest and its hash. Options:
- `--donor-plans <folder>`: reuse saved `donor_plan_<set>_<L>.csv` files instead of drawing donors, so the records
  match embeddings computed against those donors;
- `--pins <csv>`: fix which film fills a stay's CXR slot (`stay_id`, `dicom_id`);
- `--note-chest-only`: use chest-radiograph reports only for the note slot;
- `--force`: rebuild a manifest that already exists.

### Step 2: run the models (GPU VM)
Each model family has its own environment, because their library versions conflict. **Always use
`uv run --no-sync`** on the GPU VM: a plain `uv run` re-syncs to the core install and removes the model packages.
```bash
# once per model family
export UV_PROJECT_ENVIRONMENT=.venv-hf-modern HF_TOKEN=hf_...     # every model of the hf-modern group (gemma3-4b, qwen*, llama*, internvl3-8b)
uv sync --frozen --group hf-modern
#   llava-med:            .venv-llava-med  --group llava-med, then: uv run --no-sync mmd setup llava-med
#   opentslm-*:           .venv-opentslm   --group opentslm, then: uv run --no-sync mmd setup open-flamingo
#                         (open-flamingo 2.x for the Flamingo checkpoints; rerun after every sync of that group)
#   chatts-8b, *-tsfeat:  .venv-hf-modern  (*-tsfeat read the staged x_ecg_machine table: `mmd data stage` first)
uv run --no-sync mmd setup check                                  # CUDA: True
uv run --no-sync mmd smoke-synthetic --model gemma3-4b --batch 4  # made-up inputs, every arm: no data needed

# per model
uv run --no-sync mmd weights stage --model gemma3-4b              # Hugging Face -> local + {root}/weights/
uv run --no-sync mmd perturb --model gemma3-4b --smoke 3          # one input per arm, nothing stored
uv run --no-sync mmd perturb --model gemma3-4b --plan --sec-per-record 0.6   # records to do, GPU-hours
uv run --no-sync mmd perturb --model gemma3-4b                    # the full run, on the model's default set
```
- **Read the smoke output first:** the answers should look like Yes / No, the signal span should be found (0 when the
  signal is removed), and `yes_log_odds` should differ between inputs. A `yes_probability` of 1.0 everywhere is
  saturation, not an error, as long as the log-odds still vary. It also reports seconds per record, for `--plan`.
- **Weights:** `weights stage` writes an `MMD_STAGED` marker once a copy is complete; `perturb` uses the local copy
  only when the marker is there, and otherwise loads from Hugging Face.
- **Narrow a run:** `--modset cxr_notes`, `--levels L1`, `--strategies within_patient,matched_label_swap`,
  `--max-order 1`, `--no-factors`. Widen it later by rerunning without them; stored records are skipped.
- **Batch:** `--batch 8` runs 8 records per forward pass (Gemma 3, Qwen2.5-VL, OpenTSLM; LLaVA-Med always runs
  one at a time, as its stored runs did). Check it first with `--smoke 3 --batch 8`, which compares batched and
  single-record readouts and prints `OK to batch`. Keep one batch setting for a model's whole run; the run log
  records it. If a batch fails (e.g. out of GPU memory) its records are retried one at a time.
- **Split across GPUs:** `--shard 0/2` on one VM and `--shard 1/2` on another.
- **Spot preemption:** start the VM again and rerun the same command; it resumes.
- **Generate locally, upload only the results:** mirror `v1/data`, `v1/cohort` and `physionet/` to a local folder,
  `export MMD_ROOT=<folder>`, build any new cohort and run `perturb` there, then
  `uv run mmd upload --model <model> --to gs://<bucket> [--dry-run]`. It copies the model's run folder and any cohort
  the bucket lacks, refuses a cohort with another hash or existing chunks (unless `--merge`), and rebuilds the index
  at the bucket. Data, raw files and weights are never uploaded.
- **Which torch:** the lock gives aarch64 (e.g. a GB10) PyPI's torch (CUDA 13, driver ≥ 580) and x86_64 Linux (e.g.
  a Brev or cloud GPU) the CUDA 12.8 build from the PyTorch index (driver ≥ 525), for the hf-modern and opentslm
  groups.

**On Colab instead of a VM** (L4 or A100 runtime). It writes to the same bucket, so a VM can resume where Colab
stopped; run the two on the same records at once only with `--shard`. `uv run` starts a separate process, which does
not see the notebook's own login, so credentials go in a file and environment variables:
```python
from google.colab import auth; auth.authenticate_user()
!gcloud auth login --no-launch-browser                      # for the gcloud command (weights stage)
!gcloud auth application-default login --no-launch-browser  # for Python libraries (bucket, BigQuery)
import os, glob
os.environ.update(
    GOOGLE_APPLICATION_CREDENTIALS=glob.glob('/content/.config/application_default_credentials.json')[0],
    GOOGLE_CLOUD_PROJECT='<your-gcp-project>', GOOGLE_CLOUD_QUOTA_PROJECT='<your-gcp-project>',
    UV_PROJECT_ENVIRONMENT='/content/.venv-hf-modern', HF_TOKEN='hf_...',
    PATH='/root/.local/bin:' + os.environ['PATH'])
!curl -LsSf https://astral.sh/uv/install.sh | sh
!git clone <repo-url> /content/mmd
%cd /content/mmd
!uv sync --frozen --group hf-modern && uv run --no-sync mmd setup check
```
Then the same `weights stage` / `perturb` commands as above, with `!`. A session ends after some hours: reconnect,
rerun this cell and the same `perturb` command, and it resumes.

**Embeddings computed elsewhere.** A run folder of `chunk_*.npz` files keyed by the same record ids can be
registered read-only with a model instead of being recomputed; its records then count as stored:
```bash
uv run mmd index import --model <model> --run-folder gs://<bucket>/<run folder> \
    [--mean-from <cohort-mean .npz>] [--lookup <name>=<folder>]
uv run mmd status --modset cxr_notes     # records needed vs stored, per model and strategy
```
`--mean-from` supplies the cohort-mean signal that run injected for the `mean` strategy. `--lookup` registers
single-modality runs a model reads pre-fusion vectors from (OpenTSLM: `sp-prefix`, `flamingo`). Nothing is written
into the imported folders.

### Steps 3 and 4: analyse and compare (CPU)
```bash
uv run mmd encoders stage --modsets cxr_notes,ecg_notes    # once: standalone encoders for encoder:<name>
uv run mmd discordance [--models llava-med,gemma3-4b,opentslm-sp] [--modsets ...] [--levels L3] \
                       [--readouts answer,answer_mean_state] [--benchmarks own,prefusion] \
                       [--classifiers 'Logistic regression'] [--workers 8] [--no-save]
uv run mmd fusion                        # fusion level and excess discordance, across the zoo
uv run mmd swap [--state answer|prompt] [--note-from <model>] [--standalone]
                                         # Figures 1, 1b: late fusion with every encoder swapped in vs early fusion
uv run mmd note-weight [--state answer|prompt] [--redraw]
                                         # Figure 2: modality bias (excess DS, -1..+1) per model
uv run mmd audit [--state answer|prompt] [--no-compute]
                                         # Figure 3: train-only DS vs held-out AUROC when a modality misleads;
                                         # computing the nested scores reads the vectors: run it on a VM
uv run mmd bq link --modset cxr_notes    # optional: BigQuery external tables over the discordance tables
```

`mmd discordance` ([Discordance](#discordance-against-a-late-fusion-benchmark)) runs every modality set the chosen
models take and prints a per-model and a per-modality table.
- **`--no-save`** computes and prints only: nothing is written. Start with it.
- **`--models`** also decides the shared cohort: a model whose run is incomplete shrinks it for every model of its
  set, so leave such a model out until its `perturb` run is done.
- **`--readouts answer`** gives the model's own answer alone (minutes). Each hidden-state readout is read from the
  bucket (minutes per readout and model from a laptop, much faster on a VM in the bucket's region); readouts with no
  value once the signal is removed (`signal mean state`, the projector output) are skipped.
- It only **reads** the stored runs (`emb/`, `cohort/`, `data/`); records it does not need (other strategies, prompt
  variants) are ignored, and no model needs rerunning when the analysis changes.
- **`--workers 8`** analyses 8 models at once, one process each; cap each one's BLAS threads (`OMP_NUM_THREADS=4
  OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4`) or they oversubscribe the cores.
- **`MMD_RESULTS_RUN=<name>`** writes every result under `results/runs/<name>/` instead of the results folders, so a
  re-analysis never overwrites them (e.g. `fusion_2026-11-23`, the standardized rescore).

### From Python (e.g. a notebook)
```python
from mmd import config
from mmd.zoo import Zoo
zoo = Zoo(config.load(), specs=['cxr_ecg_notes=e,x,n'])
zoo.compatibility()                               # model × set

res = zoo.discordance_table(models=['llava-med', 'gemma3-4b'], readouts=['answer'], save=False)   # a dry run
res.per_mod                                       # per modality: necessity, discordance sensitivity, expected, excess
res.per_model                                     # per model x tier x readout: capture, demographic AUROC, validity
zoo.discordance_table(compute=False, save=False)  # the saved tables, nothing computed
```
[notebooks/explore_results.ipynb](../notebooks/explore_results.ipynb) loads the result tables; its last cells draw
the discordance charts (necessity vs discordance sensitivity with the expected value, and the excess matrix) for a
chosen tier, readout and classifier.

---

## 5. Where everything goes
Everything lives under `root`, so every machine with access to the bucket sees the same state, and VMs can be deleted
without losing anything. Raw files and weights are shared; everything derived sits under one folder per cohort
version (`cohort_version`, default `v1`), so a new version never mixes with an old one.
```
physionet/<project>/<version>/...        raw CXR JPG / ECG files (you upload; raw_root)
weights/<model>@<revision>/              pinned weights                                   ← weights stage
v1/
  data/*.parquet                         cohort tables snapshot                           ← data stage
  cohort/<set>/                          slots, tiers + folds, donor plans,               ← cohort build
                                         configs.parquet, manifest.json (hash)
  emb/<model>/                           chunk_*.npz (+ .records.txt), index.parquet,     ← perturb
                                         runs.parquet, manifest.json (hash per set),
                                         cohort_mean_<mod>_<set>.npz, sources.json
  emb/<model>/imported/<run>/            runs made outside mmd, read only                 ← index import
  emb/<model>/lookups/<name>/            single-signal runs read for pre-fusion vectors   ← index import --lookup
  emb/encoders/<encoder>/                single-modality encoder embeddings (not read by mmd yet)
  results/<model>/<set>/                 discordance{,_model,_aurocs,_scores}             ← discordance
  results/zoo/discordance{,_model}       every model x set's discordance tables           ← discordance
  results/zoo/discordance_cohort_<set>   the stays every model of the set is analysed on  ← discordance
  results/zoo/fusion_*.{csv,png}         fusion level and excess discordance figures      ← fusion
  results/zoo/<state>/                   swap_*.{csv,parquet}, swap_levels.png,           ← swap
                                         fig1_early_vs_late.png, fig1b_encoder_swap.png
                                         modality_bias.csv, fig2_modality_bias.png        ← note-weight
                                         audit{,_folds}.csv, fig3_audit.png               ← audit
  results/zoo/audit_cache/<state>/       nested audit scores per model                    ← audit
```
`emb/<model>/index.parquet` and `sources.json` hold full paths. After copying or moving a version folder, run
`mmd index rebuild --model <model>` for each model (and re-run `index import` for imported runs at their new
paths) before analysing.

The store holds derived data only (embeddings, scores, record ids, results). Note text, images and signals are read
at run time and never written there, as the MIMIC data use agreement requires.

The tables `discordance` writes (older result folders may also hold the tables of the retired `mmd analyse`, e.g.
`summary_clean`, `reliance`, `informativeness`; they are left in place and still readable):

| table | what it holds |
|---|---|
| `discordance`, `discordance_model` | (`mmd discordance`) per readout × classifier and modality: necessity, discordance sensitivity, substitution effect, their `expected_*` (late-fusion benchmark) and excess values, modality bias score; per readout × classifier: capture, demographic AUROC, benchmark validity, total modality bias, dominant modality |
| `discordance_aurocs`, `discordance_scores` | the arm AUROCs (with the per-draw range) and the per-stay scores they come from |
| `discordance_cohort_<set>` (zoo) | the stays every model of the set is analysed on, and which models defined them |

---

## 6. Models
| model | takes | uv group | mean swap | MIMIC exposure |
|---|---|---|---|---|
| `llava-med` | x + n | llava-med | projector output | none (PubMed Central figures) |
| `gemma3-4b` | x + n | hf-modern | projector output | none (general web data) |
| `qwen2.5-vl-7b` | x + n | hf-modern | not offered | none (general web data) |
| `llama3.2-vision-11b` | x + v + l + n (vitals / labs as text) | hf-modern | not offered | none (general web data) |
| `qwen3-vl-8b` | x + v + l + n | hf-modern | not offered | none (general web data) |
| `internvl3-8b` | x + v + l + n | hf-modern | not offered | none (general web data) |
| `llama3.1-8b` (text only) | v + l + n | hf-modern | none (no signal) | none (general web data) |
| `opentslm-sp` (Llama-3.2-1B) | e + v + l + n | opentslm | ECG projector output + label statistics | none |
| `opentslm-sp-gemma` (Gemma-3-1B) | e + v + l + n | opentslm | ECG projector output + label statistics | none |
| `opentslm-sp-3b` (Llama-3.2-3B) | e + v + l + n | opentslm | ECG projector output + label statistics | none |
| `opentslm-flamingo` (Llama-3.2-1B) | e + v + l + n | opentslm | not offered | none |
| `opentslm-flamingo-gemma` (Gemma-3-1B) | e + v + l + n | opentslm | not offered | none |
| `opentslm-flamingo-3b` (Llama-3.2-3B) | e + v + l + n | opentslm | not offered | none |
| `chatts-8b` (Qwen3-8B) | e + v + l + n | hf-modern | not offered | none (synthetic training series) |
| `llama3.1-8b-tsfeat` (text only) | e + v + l + n | hf-modern | none (no encoder) | none (general web data) |
| `qwen3-8b-tsfeat` (text only) | e + v + l + n | hf-modern | none (no encoder) | none (general web data) |

A model runs every set inside the modalities it takes; `mmd modsets` shows which.

### Series models and their text baselines
How each model is given the ECG (e) and vitals (v); labs (l) and the note (n) are text for every model here. Run
them on `ecg_notes`, `vitals_notes`, `labs_notes`, `vitals_labs_notes` and `ecg_vitals_labs_notes`.

| model | backbone | how the series enter | e | v |
|---|---|---|---|---|
| `opentslm-sp`, `-sp-gemma`, `-sp-3b` | Llama-3.2-1B, Gemma-3-1B, Llama-3.2-3B | soft prompt (patch encoder → tokens) | 12 leads, 100 Hz × 10 s, z-scored | hourly, one series per charted channel |
| `opentslm-flamingo`, `-flamingo-gemma`, `-flamingo-3b` | the same three | gated cross-attention (perceiver) | same | same (zero-padded to the ECG's length when both are given) |
| `chatts-8b` | Qwen3-8B | patch encoder → tokens; offset / scale / min / max quoted as text | 12 leads, 100 Hz × 10 s, in mV | hourly, raw units |
| `qwen3-8b-tsfeat`, `llama3.1-8b-tsfeat` | Qwen3-8B, Llama-3.1-8B | none: text | the ECG cart's machine readout, verbatim (interval time points, axes, automated statements) | every hourly value |
| `llama3.1-8b` (Zifan) | Llama-3.1-8B | none: text | – | summary (last value, range, hours charted) |

What the comparisons isolate:
- **Fusion type, same backbone:** each `opentslm-sp*` model against its `opentslm-flamingo*` twin.
- **Scale:** the 1B models against the 3B ones.
- **Series encoder against text, same LLM:** `chatts-8b` against `qwen3-8b-tsfeat`.
- **Full vitals against a summary:** `llama3.1-8b-tsfeat` against `llama3.1-8b` (also differ by the ECG).
- **Not run for now:** the ECG as raw numbers (`ecg_text = 'raw'` in `models/ts_text.py`, ~10k tokens, ~25× the
  cost of `-tsfeat`).

Their prompts come from `mmd/series_prompts.py`, a module separate from `prompts.py`: it borrows only the question
and the instructions, so no existing model's prompt changed (`tests/test_existing_prompts.py` checks this against
`tests/golden_prompts.json`). OpenTSLM keeps its original ECG prompt (`FusedPromptBuilder`) for records with only
an ECG and / or a note; records with vitals or labs take `series_prompts.OpenTSLMSeriesBuilder`.

**Why no MIMIC-trained models.** A model trained on MIMIC-CXR (for example MedGemma, CheXagent, Lingshu, RadVLM or
MAIRA-2) may have seen this cohort's films and reports, so its reliance could reflect memorisation rather than
reading. Every model above is free of MIMIC training as far as its papers and model cards report. If one is ever
added, set `mimic_exposure` in its `meta` and leave it out of `mmd discordance --models`.

### Adding a model
1. Write `mmd/models/<name>.py`: a class decorated with `@register` that sets `name`, `hf_id`, `revision`, `group`,
   `signal`, `modalities`, `default_modset`, `readouts` (`ReadoutSpec`s) and `meta`.
   - Subclass `HFImageTextAdapter` (`models/hf_vlm.py`) if it loads with `AutoModelForImageTextToText`.
     `models/gemma.py` is a complete example; `models/qwen_vl.py` also overrides the input handling.
   - Otherwise subclass `Adapter` and implement `load()` and `forward()`.
   - A model taking several signals reads `sample.signals[mod]`.
2. Optional: `signal_mean(signals, mod)` / `inject_mean(mean, mod)` with `supports_mean = True` for the mean swap;
   `extra_readouts()` for pre-fusion lookups; `keymap` to read stored keys under other names.
3. Add it to `MODULES` in `models/base.py`, plus a dependency group in `pyproject.toml` if it needs its own pins.
4. Run step 2, starting with `--smoke 3`.

## 7. Known gaps
- **No adapter takes two signals yet**, so sets such as `cxr_ecg_notes` build and count but cannot run.
- **Vitals and labs** load raw (`data.VitalsLoader`, `data.LabsLoader`). The image-text models and `llama3.1-8b`
  read them as text blocks in the prompt (`models/clinical_text.py`): per vital the last charted hour, range and
  hours charted; per lab the value, flagged low / high against its reference range. The series models take the
  vitals as series and the `-tsfeat` baselines as the full hourly grid (see 6). `VITALS` has no respiratory rate or SpO2
  yet. A set with v / l has more configurations per recipient: start with `--levels L1 --max-order 1`.
- **Vitals are out of distribution for OpenTSLM:** its ECG checkpoints were trained on ECGs only, so 24-point vitals
  series are new to them. ChatTS-8B was aligned on varied synthetic series, short ones included.
- **OpenTSLM-Flamingo** answers in prose (it was trained to reason first); its P(Yes) comes from the first-token
  logits as for every model. With vitals and an ECG in one record, the vitals series are zero-padded to 1000 samples
  (one media tensor per record). The SP models encode each modality at its own length instead (OpenTSLM's own
  batching would pad the vitals to the ECG too), one record at a time.
- **OpenTSLM-Gemma:** opentslm 0.1.0 maps the Gemma checkpoints to `google/gemma-3-1b`, which does not exist; the
  adapters load `google/gemma-3-1b-pt` (the base its README names) through `base_llm`. Without an ECG its answers
  are not words (the base model was never instruction-tuned); P(Yes) still comes from the logits.
- **OpenTSLM-3B** moves P(Yes) very little between inputs (differences in the 4th-5th decimal on synthetic arms);
  read it from `yes_log_odds` and the hidden states rather than from P(Yes).
- **ChatTS-8B** runs one record per forward (its merge step re-pads batches itself) and stores no
  `signal_mean_state`; its pre-fusion readouts are the series encoder's output per modality.
- **ECG text** (`-tsfeat`) is the ECG cart's own readout of the tracing (MIMIC-IV-ECG `machine_measurements`, staged as
  `x_ecg_machine`), pasted field by field as recorded, sentinel codes such as 29999 included. It replaced neurokit2
  measurements on lead II (2026-11-19), whose wavelet intervals were implausible on this cohort (median QRS ~149 ms,
  PR ~98 ms); the `-tsfeat` records were regenerated.
- **First run of every model:** read the `--smoke` output (Yes / No token ids, the signal span, module names).
- **New models, not yet run on a GPU:** `qwen3-vl-8b` (check ~256 merged tokens per film), `internvl3-8b` (check a
  signal span of 256, one tile), `llama3.1-8b` (check the prompt start: the Llama 3.1 template adds a system header).
- **Qwen2.5-VL:** films are resized to about 448×448 pixels (aspect ratio kept), so each gives ~256 image tokens; no mean
  swap yet.
- **Pinning:** pin `revision` for each model, and `LLAVA_MED_COMMIT`, once its smoke test passes.
- **OpenTSLM batch size:** records run one at a time. Embeddings imported from a batched run can differ from these in
  the last digits of P(Yes).
- **Donor AUROCs in `analyse`:** the `auroc` table scores donor arms on predictions averaged over the donor draws,
  which inflates the matched AUROC and deflates the counterfactual one (by about 0.1 for the note). `auroc_by_draw`
  (raw answer) and `mmd discordance` (every readout) score one AUROC per draw.
- **Gemma 3's answer is coarse:** its logits come out in bfloat16 and its log-odds sit near +17, so stored log-odds
  take few distinct values (162 across 2,438 L3 stays) and P(Yes) is 1.0 for most stays. Probes on its hidden states
  are unaffected.
- **Discordance needs a model's donors' single-modality inputs too:** an incomplete `perturb` run leaves few stays
  with every input, which shrinks the shared cohort of its whole modality set.
