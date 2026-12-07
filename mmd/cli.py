"""`mmd` command line: a thin layer over mmd.zoo.Zoo. Settings come from mmd.toml / MMD_* env vars (see
mmd/config.py); --cohort overrides the cohort version, --define adds modality sets for this command.

    mmd setup check | setup llava-med | setup open-flamingo
    mmd data stage
    mmd modsets [--define cxr_ecg_notes=e,x,n] [--strategies ...] [--max-order 2]
    mmd cohort build --modset cxr_notes [--strategies all] [--max-order 2] [--donor-plans <dir>] [--pins <csv>]
    mmd index import --model llava-med --run-folder <notebook run> [--mean-from <npz>] [--lookup name=<dir>]
    mmd weights stage --model gemma3-4b
    mmd perturb --model gemma3-4b [--modset cxr_notes] [--smoke 3 | --plan] [--levels L1]
                [--strategies within_patient,matched_label_swap] [--max-order 1] [--shard 0/2]
    mmd smoke-synthetic --model gemma3-4b [--batch 4]        (made-up inputs: check a model runs, no data needed)
    mmd upload --model gemma3-4b --to gs://<bucket> [--dry-run] [--merge]   (a run generated under a local root)
    mmd discordance [--models gemma3-4b,llava-med] [--modsets cxr_notes,ecg_notes] [--levels L1] [--readouts answer]
                    [--benchmarks own,prefusion] [--classifiers 'Logistic regression']
    mmd encoders stage --modsets cxr_notes,ecg_notes [--names medsiglip,hubert-ecg]
    mmd fusion                 (fusion level and excess discordance across the zoo, from the discordance tables)
    mmd swap [--readouts ...] [--note-from <model>] [--standalone]   (late fusion with swapped encoders vs early)
    MMD_RESULTS_RUN=<name> mmd ...   results under results/runs/<name>/, leaving the results folders untouched
    mmd status --modset cxr_notes
    mmd bq link --modset cxr_notes

Strategies: ablate, within_patient, matched_patient, matched_label_swap, cohort_mean, or all.
"""
import subprocess
import sys
from typing import List, Optional

import typer

from . import config as config_mod
from . import fsio

app = typer.Typer(add_completion=False, no_args_is_help=True)
setup_app, data_app, cohort_app, index_app, weights_app, encoders_app, bq_app = (
    typer.Typer(no_args_is_help=True) for _ in range(7))
for name, sub, text in (
        ('setup', setup_app, 'check settings and access; install LLaVA-Med code'),
        ('data', data_app, 'step 1: snapshot the phase0 BigQuery tables'),
        ('cohort', cohort_app, 'step 1: build the frozen cohort manifest of a modality set'),
        ('index', index_app, "step 2: register a notebook run's embeddings with a model"),
        ('weights', weights_app, 'step 2: stage pinned model weights'),
        ('encoders', encoders_app, 'step 3: stage standalone encoders (analysis.encoders) for the encoder benchmarks'),
        ('bq', bq_app, 'step 4: BigQuery external tables over the results')):
    app.add_typer(sub, name=name, help=text)

CohortOpt = typer.Option(None, '--cohort', help='cohort version (default from mmd.toml)')
ModsetOpt = typer.Option('cxr_notes', '--modset', help='modality set name (mmd modsets lists them)')
ModelModsetOpt = typer.Option(None, '--modset', help="modality set (default: the model's own)")
DefineOpt = typer.Option([], '--define', help='add a modality set: name=e,x,n (repeatable)')
StrategiesOpt = typer.Option(None, '--strategies',
                             help='comma list: ablate, within_patient, matched_patient, matched_label_swap, '
                                  'cohort_mean, or all')
MaxOrderOpt = typer.Option(None, '--max-order', help='perturb at most this many modalities at once')


def _cfg(cohort=None):
    return config_mod.load(cohort_version=cohort)


def _zoo(cohort=None, define=()):
    from .zoo import Zoo
    return Zoo(_cfg(cohort), specs=define)


def _list(s: Optional[str]):
    return [x for x in (s or '').split(',') if x] or None


def _run(fn, *a, **kw):
    """Errors about the user's choices (unknown set, model that cannot take a set) as a usage error, not a trace."""
    try:
        return fn(*a, **kw)
    except (KeyError, ValueError, FileExistsError) as e:
        raise typer.BadParameter(str(e).strip('"'))


def _sh(cmd, check=True):
    print('$', ' '.join(cmd))
    return subprocess.run(cmd, check=check)


# ── setup ────────────────────────────────────────────────────────────────────
@setup_app.command('check')
def setup_check(cohort: Optional[str] = CohortOpt):
    """Print the settings and test access to the store root and the phase0 BigQuery dataset."""
    cfg = _cfg(cohort)
    for k, v in vars(cfg).items():
        print(f'  {k:16} {v}')
    if 'CHANGE-ME' in cfg.root:
        print('! set `root` in mmd.toml (or MMD_ROOT) to your private bucket, e.g. gs://<bucket>')
    try:
        fsio.fs_of(cfg.root).ls(cfg.root)
        print(f'store root reachable: {cfg.root}')
    except Exception as e:
        print(f'! store root not reachable: {cfg.root} ({e})')
    try:
        from google.cloud import bigquery
        rows = bigquery.Client(project=cfg.project).query(
            f'SELECT COUNT(*) n FROM {cfg.table("analysis_dataset")}').to_dataframe()
        print(f'BigQuery {cfg.project}.{cfg.dataset}.analysis_dataset: {int(rows.n[0]):,} rows')
    except Exception as e:
        print(f'! BigQuery not reachable ({e})')
    try:
        import torch
        print('torch', torch.__version__, '| CUDA:', torch.cuda.is_available(),
              torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')
    except ImportError:
        print('torch not installed (core-only environment)')


@setup_app.command('llava-med')
def setup_llava(commit: str = typer.Option(None, help='LLaVA-Med commit the existing runs used')):
    """Install the LLaVA-Med repo code without its outdated dependency pins (after `uv sync --group llava-med`), into
    the environment this command runs in (on Colab, plain `uv pip` would pick the system Python)."""
    from .models.llava_med import LLAVA_MED_COMMIT
    ref = commit or LLAVA_MED_COMMIT
    _sh(['uv', 'pip', 'install', '--python', sys.executable, '--no-deps',
         f'git+https://github.com/microsoft/LLaVA-Med.git@{ref}'])


@setup_app.command('open-flamingo')
def setup_open_flamingo(version: str = typer.Option('2.0.1', help='open-flamingo release OpenTSLM-Flamingo needs')):
    """Install open-flamingo 2.x without its torch==2.0.1 pin (after `uv sync --group opentslm`): the resolver can
    only pick 0.0.2, whose API OpenTSLM-Flamingo does not match. Rerun after every `uv sync` of that environment."""
    _sh(['uv', 'pip', 'install', '--python', sys.executable, '--no-deps', f'open-flamingo=={version}',
         'einops-exts'])


# ── data ───────────────────────────────────────────────────────
@data_app.command('stage')
def data_stage(cohort: Optional[str] = CohortOpt):
    """BigQuery phase0 tables -> parquet snapshot under {root}/<cohort_version>/data/."""
    from .data import stage
    stage(_cfg(cohort))


# ── modality sets and the cohort manifest ────────────────────────────────────
@app.command()
def modsets(cohort: Optional[str] = CohortOpt, define: List[str] = DefineOpt,
            strategies: Optional[str] = StrategiesOpt, max_order: Optional[int] = MaxOrderOpt):
    """The modality sets, which models can run each, and the configurations per recipient."""
    zoo = _zoo(cohort, define)
    tab = _run(zoo.compatibility, strategies, max_order)
    runs = tab[tab.can_run].groupby(['modset', 'mods', 'configs_per_recipient']).model.agg(', '.join)
    print(runs.reset_index().rename(columns={'model': 'models that can run it'}).to_string(index=False))
    idle = sorted(set(tab.modset) - set(tab.modset[tab.can_run]))
    if idle:
        print('no model takes:', ', '.join(f'{s} ({tab.mods[tab.modset == s].iloc[0]})' for s in idle))
    for s in zoo.sets:
        print(f'\n{s.name} ({s.label}):')
        print(_run(zoo.counts, s.name, strategies, min(max_order or zoo.cfg.max_order, s.k)).to_string(index=False))


@cohort_app.command('build')
def cohort_build(modset: str = ModsetOpt, cohort: Optional[str] = CohortOpt, define: List[str] = DefineOpt,
                 strategies: Optional[str] = StrategiesOpt, max_order: Optional[int] = MaxOrderOpt,
                 donor_plans: Optional[str] = typer.Option(None, help='folder with donor_plan_<set>_<L>.csv to reuse'),
                 pins: Optional[str] = typer.Option(None, help='slot_pins_x.csv from the S3 repair'),
                 note_chest_only: bool = False, force: bool = False,
                 recipients_from: Optional[str] = typer.Option(None, help="a cohort folder whose recipients (and so "
                                                               "folds) each tier keeps, e.g. after new slot rules")):
    """Tiers, fixed folds, donors and every configuration, frozen under {root}/<version>/cohort/<set>/. Slot rules
    come from the settings: cxr_slot (latest | earliest film) and cxr_note (radiology | film_report)."""
    _run(_zoo(cohort, define).build_cohort, modset, donor_plans, pins, note_chest_only, _list(strategies),
         max_order, force, recipients_from)


# ── index and weights ────────────────────────────────────────────────────────
@index_app.command('import')
def index_import(model: str = typer.Option(...),
                 run_folder: str = typer.Option(..., help='notebook run folder, e.g. gs://<bucket>/v1/emb/<model>/imported/<run> '
                                                         '(read only)'),
                 modset: Optional[str] = ModelModsetOpt, cohort: Optional[str] = CohortOpt,
                 define: List[str] = DefineOpt,
                 mean_from: Optional[str] = typer.Option(None, help='cohort-mean npz of the notebook run (key "mean")'),
                 lookup: List[str] = typer.Option([], help='name=<dir>: a single-signal run the adapter looks '
                                                           'pre-fusion vectors up in (OpenTSLM: sp-prefix, flamingo)')):
    """Register a notebook run folder as a read-only source of a model and index it. Nothing is written into it."""
    _run(_zoo(cohort, define).import_notebook_run, model, run_folder, modset, mean_from, lookup)


@index_app.command('rebuild')
def index_rebuild(model: str = typer.Option(...), cohort: Optional[str] = CohortOpt):
    """Re-list a model's stored chunks into a fresh index (after its folder was copied or moved)."""
    _run(_zoo(cohort).rebuild_index, model)


@weights_app.command('stage')
def weights_stage(model: str = typer.Option(...), cohort: Optional[str] = CohortOpt,
                  local: str = typer.Option('~/.cache/mmd/weights', help='local folder on the VM')):
    """Pinned weights: from the bucket if staged before, else from Hugging Face (then copied to the bucket)."""
    print('weights at', _zoo(cohort).stage_weights(model, local))


# ── run ──────────────────────────────────────────────────────────────────────
@app.command()
def perturb(model: str = typer.Option(...), modset: Optional[str] = ModelModsetOpt,
            cohort: Optional[str] = CohortOpt, define: List[str] = DefineOpt,
            levels: str = typer.Option('', help='comma list, default all'),
            strategies: Optional[str] = StrategiesOpt, max_order: Optional[int] = MaxOrderOpt,
            factors: bool = typer.Option(True, help='include the prompt-factor records'),
            smoke: int = typer.Option(0, help='run N records without storing'),
            plan: bool = typer.Option(False, '--plan', help='only print records / to do / GPU-hours'),
            sec_per_record: float = typer.Option(None, help='for --plan; measured by --smoke'),
            shard: str = typer.Option('', help='k/n'), device: str = 'cuda',
            weights: str = typer.Option('~/.cache/mmd/weights', help='local weights folder from `weights stage`'),
            batch: int = typer.Option(1, help='records per forward pass; with --smoke, also checks batched '
                                              'against single-record readouts')):
    """Generate a model's missing perturbation records into its run folder, then refresh the index."""
    out = _run(_zoo(cohort, define).perturb, model, modset, _list(levels), _list(strategies), max_order, factors,
               smoke, plan, sec_per_record, tuple(int(x) for x in shard.split('/')) if shard else None, device,
               weights, batch)
    if plan:
        print(out.to_string(index=False))


@app.command('smoke-synthetic')
def smoke_synthetic(model: str = typer.Option(...), device: str = 'cuda',
                    batch: int = typer.Option(1, help='also run a batch of this many and compare with single')):
    """Load a model and run every arm of its modalities on made-up inputs (no MIMIC data, no manifest, nothing
    stored): the first check of an adapter on a new machine."""
    from .models.base import get
    from .runner import synthetic_smoke
    A = get(model)
    adapter = A(_cfg()).load(device)
    synthetic_smoke(adapter, batch=batch)


@app.command()
def upload(model: str = typer.Option(...),
           to: str = typer.Option(..., help='the shared root, e.g. gs://mimic-mmd'),
           merge: bool = typer.Option(False, help='add to chunks of the model already there'),
           dry_run: bool = typer.Option(False, '--dry-run', help='list what would be copied, copy nothing'),
           cohort: Optional[str] = CohortOpt, define: List[str] = DefineOpt):
    """Copy a model's locally generated run (MMD_ROOT=<local folder>) and any cohort it needs to the shared root."""
    _run(_zoo(cohort, define).upload, model, to, merge, dry_run)


@app.command()
def discordance(models: str = typer.Option('', help='comma list (default: every model with stored records)'),
                modsets: str = typer.Option('', help='comma list (default: every set each model can run)'),
                levels: str = typer.Option('', help='comma list of tiers (default: all)'),
                readouts: str = typer.Option('', help="comma list of readout names or keys, 'answer' for the "
                                                      "model's own answer (default: all)"),
                benchmarks: str = typer.Option('', help="comma list: own (late fusion of the model's single-"
                                                        "modality states), prefusion (signal encoder + note) "
                                                        "(default: all)"),
                classifiers: str = typer.Option('', help="comma list, e.g. 'Logistic regression' (default: all)"),
                workers: int = typer.Option(1, help='models analysed at once (one process each); cap BLAS threads, '
                                                   'e.g. OMP_NUM_THREADS=4'),
                compute: bool = typer.Option(True, '--compute/--stack',
                                             help='--stack: compute nothing, stack the saved per-model tables into '
                                                  'results/zoo/discordance{,_model} (after scoring sets separately)'),
                save: bool = typer.Option(True, help='--no-save: compute and print only, write nothing'),
                cohort: Optional[str] = CohortOpt, define: List[str] = DefineOpt):
    """Necessity, discordance sensitivity and modality bias per model and modality against each late-fusion
    benchmark, for its answer and every readout x classifier, on the stored records (CPU)
    -> results/<model>/<set>/discordance* and results/zoo/discordance{,_model}."""
    tabs = _run(_zoo(cohort, define).discordance_table, _list(models), _list(modsets), levels=_list(levels),
                readouts=_list(readouts), save=save, benchmarks=_list(benchmarks), classifiers=_list(classifiers),
                workers=workers, compute=compute)
    pm = tabs.per_model
    if not len(pm):
        print('no stored records')
        return
    cols = ['model', 'modset', 'level_id', 'readout', 'clf', 'benchmark', 'n', 'auroc_reference', 'demographic_auroc',
            'capture', 'benchmark_auroc_reference', 'benchmark_valid', 'total_modality_bias', 'dominant_modality',
            'max_substitution_effect']
    print('\nper model (one row per readout x classifier and tier):')
    print(pm[[c for c in cols if c in pm]].round(3).to_string(index=False))
    mod = tabs.per_mod
    cols = ['model', 'level_id', 'readout', 'clf', 'benchmark', 'mod', 'necessity', 'expected_necessity',
            'discordance_sensitivity', 'expected_discordance_sensitivity', 'excess_discordance_sensitivity',
            'substitution_effect', 'modality_bias_score', 'benchmark_valid']
    print('\nper modality (expected_* = the late-fusion benchmark; excess = model - expected):')
    print(mod[[c for c in cols if c in mod]].round(3).to_string(index=False))


@encoders_app.command('stage')
def encoders_stage(modsets: str = typer.Option('cxr_notes,ecg_notes', help='comma list of modality sets'),
                   names: str = typer.Option('', help='comma list of encoders (default: every one whose modality '
                                                      'the set holds; analysis.encoders.ENCODERS)'),
                   cohort: Optional[str] = CohortOpt, define: List[str] = DefineOpt):
    """Read each standalone encoder's source once and keep the vectors of every signal the set's manifest holds (the
    stays and their donors) -> {emb}/encoders/staged/<set>/<name>.npz, for `mmd discordance --benchmarks
    encoder:<name>`."""
    from .analysis import encoders as EN
    zoo = _zoo(cohort, define)
    for ms in _list(modsets):
        mods = zoo.sets[ms].mods
        for name in _list(names) or [n for n, e in EN.ENCODERS.items() if e.mod in mods]:
            if EN.get(name).mod in mods:
                _run(EN.stage, zoo.cfg, zoo.manifest(ms), name)


@app.command()
def fusion(cohort: Optional[str] = CohortOpt):
    """Which fusion level works and how each model handles conflicting modalities, across the zoo, from the
    discordance tables (run `mmd discordance` first) -> results/zoo/fusion_*.{csv,png}."""
    from .analysis import fusion as F
    zoo_dir = _cfg(cohort).zoo_dir()
    per_mod, per_model = (fsio.read_parquet(f'{zoo_dir}/{k}.parquet') for k in ('discordance', 'discordance_model'))
    tabs = F.report(per_mod, per_model, zoo_dir)
    print('\nmedian AUROC per fusion level:')
    print(tabs['levels'].groupby(['pair', 'level_id'])[list(F.level_colours(tabs['levels'].columns))].median()
          .round(3).to_string())
    print('\nleast-squares fits (early fusion ~ late fusion; dAUROC ~ discordance measure):')
    print(tabs['stats'][['fit', 'pair', 'level', 'n', 'slope', 'intercept', 'mean_gap', 'r2', 'rho', 'p']].round(3)
          .to_string(index=False))


StateOpt = typer.Option('answer', help="what the early fusion is read from: 'answer' (answer mean state; the main "
                                        "analysis), 'prompt' (prompt mean / last state; sensitivity) or 'output' (the "
                                        "model's own yes / no answer, no probe)")


def _state_out(cfg, out, state):
    return out or f'{cfg.zoo_dir()}/{state}'


@app.command()
def swap(modsets: str = typer.Option('cxr_notes,ecg_notes', help='comma list of modality sets'),
         state: str = StateOpt,
         readouts: str = typer.Option('', help="comma list of early-fusion readouts to keep instead of the state's"),
         note_from: Optional[str] = typer.Option(None, help="one model's note score for every model (default: "
                                                           "each model's own)"),
         standalone: bool = typer.Option(False, help='also swap in standalone encoders not trained on MIMIC'),
         boot: int = typer.Option(300, help='bootstrap resamples of the stays'),
         level: str = typer.Option('L3', help='tier of Figures 1 and 1b'),
         out: Optional[str] = typer.Option(None, help='output folder (default: results/zoo/<state> of the results run)'),
         cohort: Optional[str] = CohortOpt):
    """Figures 1 and 1b: late fusion with each model's own and every swapped signal encoder against the model's
    early fusion, from the saved discordance scores (run `mmd discordance` first)
    -> results/zoo/<state>/swap_*.{csv,parquet}, swap_levels.png, fig1_early_vs_late.png, fig1b_encoder_swap.png."""
    from .analysis import swap as SW
    cfg = _cfg(cohort)
    t = SW.report(cfg, _list(modsets), _state_out(cfg, out, state), note_from, standalone, _list(readouts), boot, level,
                  state)
    if len(t):
        print(SW.summary(t).round(3).to_string(index=False))


@app.command('note-weight')
def note_weight(modsets: str = typer.Option('ecg_notes,cxr_notes', help='comma list of modality sets'),
                state: str = StateOpt, level: str = typer.Option('L3', help='tier'),
                boot: int = typer.Option(300, help='bootstrap resamples of the stays'),
                redraw: bool = typer.Option(False, help='only redraw the figure from the saved modality_bias.csv'),
                out: Optional[str] = typer.Option(None, help='output folder (default: results/zoo/<state>)'),
                cohort: Optional[str] = CohortOpt):
    """Figure 2: each model's modality bias, its excess discordance sensitivity on one scale (-1 only the ECG / X-ray,
    0 balanced late fusion, +1 only the note) from the note swap and the ECG / X-ray swap, from the saved discordance
    scores -> results/zoo/<state>/modality_bias.csv, fig2_modality_bias.png."""
    from .analysis import noteweight as NW
    cfg = _cfg(cohort)
    folder = _state_out(cfg, out, state)
    if redraw:
        print('saved', NW.redraw(folder, state, level))
        return
    t = NW.report(cfg, _list(modsets), folder, state, level=level, n_boot=boot)
    print(t[['label', 'auroc', 'ds_note', 'ds_lf_note', 'ds_only_note', 'lean_note', 'lean_note_lo', 'lean_note_hi', 'lean_signal']].round(3).to_string(index=False))


@app.command()
def audit(modsets: str = typer.Option('cxr_notes,ecg_notes', help='comma list of modality sets'),
          state: str = StateOpt,
          compute: bool = typer.Option(True, help='compute the nested audit scores not yet cached (reads the '
                                                  'vectors: run it on a VM in the bucket\'s region)'),
          models: str = typer.Option('', help='comma list (default: the paper models of each set)'),
          boot: int = typer.Option(1000, help='bootstrap resamples of the held-out stays'),
          out: Optional[str] = typer.Option(None, help='output folder (default: results/zoo/<state>)'),
          cohort: Optional[str] = CohortOpt):
    """Figure 3: discordance sensitivity to a misleading note on training folds only (nested, cached in
    results/zoo/audit_cache/<state>) against held-out AUROC on all patients and on those whose note / signal is
    misleading -> results/zoo/<state>/audit.csv, audit_folds.csv, fig3_audit.png."""
    from .analysis import audit as AU
    zoo = _zoo(cohort, [])
    AU.report(zoo.cfg, zoo, _list(modsets), _state_out(zoo.cfg, out, state), state, compute, _list(models) or None, boot)


@app.command()
def status(modset: str = ModsetOpt, cohort: Optional[str] = CohortOpt, define: List[str] = DefineOpt):
    """Done / to-do per model run folder and family, from each folder's index."""
    tab = _run(_zoo(cohort, define).status, modset)
    print(tab.to_string(index=False) if len(tab) else 'no model runs yet')


@bq_app.command('link')
def bq_link(modset: str = ModsetOpt, cohort: Optional[str] = CohortOpt, dataset: str = 'mmd_results'):
    """BigQuery external tables over each model's discordance tables (nothing loaded or copied)."""
    from google.cloud import bigquery
    from .zoo import TABLES
    cfg = _cfg(cohort)
    client = bigquery.Client(project=cfg.project, location=cfg.location)
    for k in TABLES:
        ext = bigquery.ExternalConfig('PARQUET')
        ext.source_uris = [cfg.results_path(f'*/{modset}/{k}.parquet')]
        t = bigquery.Table(f'{cfg.project}.{dataset}.{k}_{cfg.cohort_version}_{modset}')
        t.external_data_configuration = ext
        client.create_table(t, exists_ok=True)
        print('linked', t.table_id, '->', ext.source_uris[0])


def main():
    app()


if __name__ == '__main__':
    main()
