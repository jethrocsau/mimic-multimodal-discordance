"""Settings: where the data, the store and the results live, which modality sets exist, what to perturb.

Read, in order of precedence, from MMD_* environment variables, then `mmd.toml` in the working directory, then
the defaults below. `root` is a gs:// bucket path (default) or a local folder (offline / Drive fallback); every
other path is derived from it, so the same commands run on a laptop, Colab or the GPU VM.

    [mmd]
    root = "gs://<bucket>"
    strategies = ["all"]                 # or e.g. ["within_patient", "matched_label_swap"]
    max_order = 2                        # at most this many modalities perturbed at once

    [mmd.modsets]                        # name -> modalities (e ECG, x CXR, v vitals, l labs, n note)
    cxr_ecg_notes = ["e", "x", "n"]

    [mmd.analysis]                       # what `mmd analyze` runs (fields analysis_*, w_step, n_boot, ...)
    modsets = ["ecg_notes", "cxr_notes"]
    state = "answer"
    other_states = ["prompt", "output"]
    level = "L3"

    [mmd.analysis.cohort]                # cohort version of each set's embeddings, where it differs
    ecg_notes = "v1"
"""
import os
import tomllib
from dataclasses import dataclass, field, fields
from typing import Dict, Tuple


@dataclass
class Config:
    project: str = 'ace-apex-508114-n9'        # GCP project with the phase0 BigQuery dataset
    dataset: str = 'phase0'                     # BigQuery dataset built by sql/phase0_dataform
    location: str = 'US'                        # phase0 lives in the US multi-region
    root: str = 'gs://mimic-mmd'                # bucket (or local folder) holding data, cohort, emb, results
    cohort_version: str = 'v1'
    raw_root: str = ''                          # where CXR JPG / ECG files live; '' = {root}/physionet
    levels: Tuple[str, ...] = ('L1', 'L2', 'L3')
    n_splits: int = 5
    n_draws: int = 20                           # donors drawn per recipient (feature-level readouts use all)
    n_draws_model: int = 5                      # donors per recipient that get a model pass
    note_chars: int = 1200
    chunk: int = 200                            # records per saved chunk
    pca_dim: int = 0                            # probes on the full embedding; > 0 = PCA to this width first
    late_fusion: str = 'own'                    # the late fusion the figures compare against: 'own' (the early fusion's
                                                # readout, read on each single-modality input: same token position) |
                                                # 'prefusion' (the signal encoder's output + the note-only prompt state)
    probe_clf: str = 'Logistic regression'      # the classifier the figure modules read: 'Logistic regression' |
                                                # 'XGBoost' (when `mmd discordance --classifiers` scored it)
    modsets: Dict[str, Tuple[str, ...]] = field(default_factory=dict)   # name -> modalities, on top of built-ins
    strategies: Tuple[str, ...] = ('all',)      # perturbation strategies (perturb.STRATEGIES) to build and run
    max_order: int = 2                          # at most this many modalities perturbed at once
    cxr_slot: str = 'latest'                    # which baseline frontal film fills the CXR slot: latest | earliest
    cxr_note: str = 'radiology'                 # the note of a set with a CXR: 'radiology' (the earliest baseline
                                                # radiology report, any exam) | 'film_report' (the MIMIC-CXR report
                                                # of the CXR slot's own study: note and image are one exam)
    encoders_root: str = ''                     # standalone-encoder source embeddings: '' = {emb}/encoders of this
                                                # version; a path (e.g. gs://<bucket>/v1/emb/encoders) reads them from
                                                # there (staged subsets are still written under this version)
    results_run: str = ''                   # '' = the results folders; a name = results/runs/<name>/..., so a
                                                # re-analysis never overwrites them (MMD_RESULTS_RUN=<name>)
    # ── the paper analysis (`mmd analyze`; [mmd.analysis] in mmd.toml) ─────────
    analysis_modsets: Tuple[str, ...] = ('ecg_notes', 'cxr_notes')   # two-modality sets, in figure order
    analysis_state: str = 'answer'              # the readout the early fusion is read from (common.STATES)
    analysis_other_states: Tuple[str, ...] = ('prompt', 'output')    # readouts compared with it (Figure S5)
    analysis_level: str = 'L3'                  # the tier analysed
    analysis_cohort: Dict[str, str] = field(default_factory=dict)    # set -> cohort version of its embeddings
                                                # (default cohort_version), for the steps that refit probes
    w_step: float = 0.05                        # step of the late-fusion note weight w on 0 .. 1
    n_boot: int = 300                           # stay bootstrap resamples (Figures 1, 2)
    n_boot_audit: int = 1000                    # stay bootstrap resamples of the held-out AUROCs (Figure 3)
    margin: float = -0.01                       # non-inferiority margin of late - early fusion AUROC (Figure 1)

    # ── modality sets ───────────────────────────────────────────────────────
    def modset_registry(self, specs=()):
        from .modsets import ModalitySets
        return ModalitySets(self.modsets, specs)

    def modset(self, name, specs=()):
        return self.modset_registry(specs)[name]

    # ── derived paths ───────────────────────────────────────────────────────
    def _p(self, *parts):
        return '/'.join([self.root.rstrip('/')] + [str(p).strip('/') for p in parts])

    def _v(self, *parts):
        """Under this cohort version's folder, {root}/<cohort_version>/: everything a version derives."""
        return self._p(self.cohort_version, *parts)

    @property
    def raw(self):
        return self.raw_root or self._p('physionet')

    def data_dir(self):
        return self._v('data')

    def cohort_dir(self, modset):
        return self._v('cohort', modset)

    def emb_dir(self, model):
        return self._v('emb', model)

    def results_path(self, *parts):
        return self._v('results', *(('runs', self.results_run) if self.results_run else ()), *parts)

    def cohort_of(self, modset) -> 'Config':
        """These settings with the cohort version of `modset`'s embeddings (analysis_cohort), for reading them."""
        from dataclasses import replace
        return replace(self, cohort_version=self.analysis_cohort.get(modset, self.cohort_version))

    def results_dir(self, model, modset):
        return self.results_path(model, modset)

    def zoo_dir(self):
        return self.results_path('zoo')

    def fig_dir(self, model, modset):
        return self._v('figures', model, modset)

    def weights_dir(self, model, revision):
        return self._p('weights', f'{model}@{revision}')

    def table(self, name):
        return f'`{self.project}.{self.dataset}.{name}`'


ANALYSIS_KEYS = ('w_step', 'n_boot', 'n_boot_audit', 'margin')   # [mmd.analysis] keys that keep their own name


def load(path: str = 'mmd.toml', **overrides) -> Config:
    vals = {}
    if os.path.exists(path):
        with open(path, 'rb') as f:
            vals.update(tomllib.load(f).get('mmd', {}))
    for k, v in vals.pop('analysis', {}).items():        # [mmd.analysis] key -> field (modsets -> analysis_modsets)
        vals[k if k in ANALYSIS_KEYS else f'analysis_{k}'] = v
    for f in fields(Config):
        env = os.environ.get(f'MMD_{f.name.upper()}')
        if env is None:
            continue
        if f.name == 'modsets':
            from .modsets import parse_env
            vals[f.name] = {**vals.get('modsets', {}), **parse_env(env)}
        elif f.name == 'analysis_cohort':                 # MMD_ANALYSIS_COHORT="ecg_notes=v1;cxr_notes=v2"
            vals[f.name] = dict(kv.split('=') for kv in env.split(';') if kv)
        else:
            vals[f.name] = (tuple(env.split(',')) if f.name in ('levels', 'strategies', 'analysis_modsets',
                                                               'analysis_other_states') else env)
    vals.update({k: v for k, v in overrides.items() if v is not None})
    cfg = Config(**{k: v for k, v in vals.items() if k in {f.name for f in fields(Config)}})
    for name in ('n_splits', 'n_draws', 'n_draws_model', 'note_chars', 'chunk', 'pca_dim', 'max_order'):
        setattr(cfg, name, int(getattr(cfg, name)))
    for name in ('n_boot', 'n_boot_audit'):
        setattr(cfg, name, int(getattr(cfg, name)))
    for name in ('w_step', 'margin'):
        setattr(cfg, name, float(getattr(cfg, name)))
    cfg.levels = tuple(cfg.levels)
    for name in ('analysis_modsets', 'analysis_other_states'):
        v = getattr(cfg, name)
        setattr(cfg, name, tuple([v] if isinstance(v, str) else v))
    cfg.analysis_cohort = dict(cfg.analysis_cohort)
    cfg.strategies = tuple([cfg.strategies] if isinstance(cfg.strategies, str) else cfg.strategies)
    cfg.modsets = {k: tuple(v) for k, v in dict(cfg.modsets).items()}
    if cfg.cxr_slot not in ('latest', 'earliest'):
        raise ValueError(f'cxr_slot = {cfg.cxr_slot!r}: use latest or earliest')
    if cfg.late_fusion not in ('own', 'prefusion'):
        raise ValueError(f'late_fusion = {cfg.late_fusion!r}: use own or prefusion')
    if cfg.cxr_note not in ('radiology', 'film_report'):
        raise ValueError(f'cxr_note = {cfg.cxr_note!r}: use radiology or film_report')
    return cfg
