# phase0 Dataform project

Builds the cardiac ICU cohort and extracts each stay's records from the MIMIC tables in BigQuery (`physionet-data`,
read only). Everything is written to the `phase0` dataset of your project; `mmd data stage` then copies the tables
that `mmd` reads to the bucket.

## Settings

`workflow_settings.yaml`:

| key | value |
|---|---|
| `defaultProject` | your GCP project (replace `YOUR_GCP_PROJECT`) |
| `defaultLocation` | `US`, the region of `physionet-data` |
| `defaultDataset` / `defaultAssertionDataset` | `phase0` / `phase0_assertions` |
| `pre_h`, `post_h` | the baseline window: 72 h before to 24 h after ICU admission |
| `follow_tail_h` | follow-up ends 24 h after ICU discharge or in-hospital death |
| `cxr_jpg_version`, `cxr_version`, `ecg_version` | the PhysioNet versions used in the download paths |

## Run

```bash
npm i -g @dataform/cli
gcloud auth application-default login        # the Google account linked to PhysioNet
dataform init-creds                          # writes .df-credentials.json (ignored by git)
dataform run                                 # everything
dataform run --tags cohort                   # or one stage at a time: cohort, extract, stay, memo, checks
```

## Folders and tags

| folder | tag | what it makes |
|---|---|---|
| `00_sources/` | — | declares the `physionet-data` source tables (MIMIC-IV 3.1 ICU and hosp, ECG, note, CXR-JPG) |
| `01_cohort/` | `cohort` | `cohort_eligibility`, `cohort`: the stays and the three nested tiers L1–L3 |
| `02_extract/` | `extract` | `x_stays`, `x_vitals`, `x_labs`, `x_notes`, `x_ecg`, `x_ecg_machine`, `x_cxr`, `x_cxr_meta`, `x_file_manifest` (the files to download) |
| `03_stay/` | `stay` | `stay_summary`, `analysis_dataset`: one row per stay, with modality bitmasks |
| `04_memo/` | `memo` | `report_*`, `modality_combos`: attrition, coverage and demographics tables |
| `05_checks/` | `checks` | assertions: nested tiers, denominators, CXR timestamps |

`includes/constants.js` holds the shared constants (ICU unit names, tiers, modality bits) and small SQL helpers.

`mmd data stage` reads `cohort`, `x_stays`, `stay_summary`, `analysis_dataset`, the `x_*` modality tables and
`x_file_manifest` (`mmd/data.py`, `TABLES`).
