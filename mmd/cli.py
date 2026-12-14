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
    mmd swap [--readouts ...] [--first-from <model>] [--standalone]   (late fusion with swapped encoders vs early)
    mmd analyze [--no-supplement]   (Figures 1-3 and the supplementary S1-S5, with the [mmd.analysis] settings)
    mmd note-weight | audit [--state answer]   (Figures 2 and 3 one by one)
    mmd pair-weight | same-outcome | compare-states   (Figures S2, S3, S5 one by one)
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


StateOpt = typer.Option(None, help="what the early fusion is read from: 'answer' (answer mean state; the main "
                                   "analysis), 'prompt' (prompt mean / last state; sensitivity) or 'output' (the "
                                   "model's own yes / no answer, no probe); default: analysis.state in mmd.toml")
SetsOpt = typer.Option(None, help='comma list of modality sets (default: analysis.modsets in mmd.toml)')
LevelOpt = typer.Option(None, help='tier (default: analysis.level in mmd.toml)')
BootOpt = typer.Option(None, help='bootstrap resamples of the stays (default: analysis.n_boot in mmd.toml)')


def _analysis(cohort, modsets=None, state=None, level=None, scored=True):
    """(cfg, sets, state, level): the [mmd.analysis] settings unless given. Every set must be a known two-modality
    set; with `scored`, sets without saved discordance scores for any of their models are left out."""
    from .analysis.common import models, pair
    cfg = _cfg(cohort)
    sets = _list(modsets) or list(cfg.analysis_modsets)
    for ms in sets:
        _run(lambda: pair(cfg.modset(ms).mods))          # refuse unknown and non-two-modality sets before any work
    if scored:
        empty = [ms for ms in sets if not models(ms, None, cfg)]
        if empty:
            print(f'no saved discordance scores for {", ".join(empty)}: left out')
        sets = [ms for ms in sets if ms not in empty]
        if not sets:
            raise typer.BadParameter('no set with saved discordance scores; run `mmd discordance` first')
    return cfg, sets, state or cfg.analysis_state, level or cfg.analysis_level


def _state_out(cfg, out, state):
    return out or f'{cfg.zoo_dir()}/{state}'


def _record(cfg, out: str, sets, state: str, level: str):
    """<out>/analysis_settings.json: the settings, sets, code version and library versions a run used."""
    import dataclasses
    import platform
    from importlib.metadata import PackageNotFoundError, version
    root = __file__.rsplit('/mmd/', 1)[0]
    git = lambda *a: subprocess.run(['git', '-C', root, *a], capture_output=True, text=True).stdout.strip()
    libs = {}
    for lib in ('numpy', 'pandas', 'scipy', 'scikit-learn', 'matplotlib', 'joblib'):
        try:
            libs[lib] = version(lib)
        except PackageNotFoundError:
            libs[lib] = None
    rec = dict(settings=dataclasses.asdict(cfg), modsets=list(sets), state=state, level=level,
               commit=git('rev-parse', 'HEAD') or None, uncommitted=bool(git('status', '--porcelain', 'mmd')),
               python=platform.python_version(), libraries=libs)
    fsio.write_json(rec, f'{out}/analysis_settings.json')


@app.command()
def swap(modsets: Optional[str] = SetsOpt, state: Optional[str] = StateOpt,
         readouts: str = typer.Option('', help="comma list of early-fusion readouts to keep instead of the state's"),
         first_from: Optional[str] = typer.Option(None, help="one model's first-modality score for every model "
                                                            "(default: each model's own)"),
         standalone: bool = typer.Option(False, help='also swap in standalone encoders not trained on MIMIC'),
         boot: Optional[int] = BootOpt, level: Optional[str] = LevelOpt,
         out: Optional[str] = typer.Option(None, help='output folder (default: results/zoo/<state> of the results run)'),
         cohort: Optional[str] = CohortOpt):
    """Figures 1 and 1b: late fusion with each model's own and every swapped encoder of the second modality against
    the model's early fusion, from the saved discordance scores (run `mmd discordance` first)
    -> results/zoo/<state>/swap_*.{csv,parquet}, swap_levels.png, fig1_early_vs_late.png, fig1b_encoder_swap.png."""
    from .analysis import swap as SW
    cfg, sets, state, level = _analysis(cohort, modsets, state, level)
    t = SW.report(cfg, sets, _state_out(cfg, out, state), first_from, standalone, _list(readouts), boot or cfg.n_boot,
                  level, state, margin=cfg.margin)
    if len(t):
        print(SW.summary(t).round(3).to_string(index=False))


@app.command('note-weight')
def note_weight(modsets: Optional[str] = SetsOpt, state: Optional[str] = StateOpt, level: Optional[str] = LevelOpt,
                boot: Optional[int] = BootOpt,
                redraw: bool = typer.Option(False, help='only redraw the figures from the saved CSVs'),
                out: Optional[str] = typer.Option(None, help='output folder (default: results/zoo/<state>)'),
                cohort: Optional[str] = CohortOpt):
    """Figure 2: each model's weight on the set's first modality (the note), read on the late-fusion curve of its
    own probes under a swap of that modality, and its excess over the balanced and the weighted late fusion, from the
    saved discordance scores
    -> results/zoo/<state>/note_weight.csv, note_weight_curves.csv, fig2b_table.{csv,md}, fig2a_curves.png,
    fig2b_weights.png, figS1_two_swaps.png."""
    from .analysis import noteweight as NW
    cfg, sets, state, level = _analysis(cohort, modsets, state, level)
    folder = _state_out(cfg, out, state)
    if redraw:
        print('saved', NW.redraw(folder))
        return
    t = NW.report(cfg, sets, folder, state, level=level, n_boot=boot or cfg.n_boot, w_step=cfg.w_step)
    print(NW.numbers(t).to_string(index=False))


def _readout_folders(cfg, folder: str, state: str) -> dict:
    """state -> folder of its outputs: the main state in `folder`, each of analysis.other_states in
    <folder>/readout_<state>."""
    return {state: folder, **{st: f'{folder}/readout_{st}' for st in cfg.analysis_other_states if st != state}}


@app.command('compare-states')
def compare_states(folder: Optional[str] = typer.Option(None, help='folder of the main state\'s outputs (default: '
                                                                   'results/zoo/<state>); the other states are read '
                                                                   'from its readout_<state> subfolders'),
                   cohort: Optional[str] = CohortOpt):
    """Figure S5: Figures 1-3 with the early fusion read at the main state and at each of analysis.other_states in
    mmd.toml, from the summary tables of `swap`, `note-weight` and `audit` (run for each other state with
    --state <state> --out <folder>/readout_<state>; `mmd analyze` does this)
    -> <folder>/readout_compare.csv, readout_stats.csv, figS5_readout.png."""
    from .analysis import states as ST
    cfg, sets, state, level = _analysis(cohort)
    folder = _state_out(cfg, folder, state)
    t, _ = ST.report(_readout_folders(cfg, folder, state), folder, sets, level)
    print(t[['label', 'state', 'auroc_early', 'diff', 'excess_balanced']].round(3).to_string(index=False))


@app.command('donor-match')
def donor_match(modsets: Optional[str] = SetsOpt, level: Optional[str] = LevelOpt,
                out: Optional[str] = typer.Option(None, help='output folder (default: results/zoo/donors)'),
                cohort: Optional[str] = CohortOpt):
    """Donor match: how close each swap donor is to its recipient in age (donors share the recipient's fold
    and age band x sex cell), with sex / fold / band checks and donor reuse, from the cohort manifest's donor plans
    -> results/zoo/donors/donor_match.csv, fig_donor_match.png."""
    from .analysis import donors as DN
    cfg, sets, _, level = _analysis(cohort, modsets, level=level, scored=False)
    s = DN.report(cfg, sets, out or f'{cfg.zoo_dir()}/donors', level)
    print(s[['modset', 'family', 'band', 'recipients', 'pairs', 'median_abs_gap', 'abs_gap_q1', 'abs_gap_q3',
             'within_5y', 'within_10y', 'max_abs_gap', 'same_sex', 'same_fold', 'same_band', 'outcome_as_planned',
             'min_pool', 'donor_uses_median', 'donor_uses_max']].round(3).to_string(index=False))


@app.command('pair-weight')
def pair_weight(modsets: Optional[str] = SetsOpt, state: Optional[str] = StateOpt, level: Optional[str] = LevelOpt,
                boot: Optional[int] = BootOpt,
                out: Optional[str] = typer.Option(None, help='output folder (default: results/zoo/<state>)'),
                cohort: Optional[str] = CohortOpt):
    """Figure S2: the weight from every swap pair (model log-odds change regressed on the swapped modality's own
    probe change; first-modality share = first slope / (first slope + second slope)) against Figure 2's w-hat, and the
    dose-response, from the saved discordance scores (run `mmd note-weight` into the same folder first)
    -> results/zoo/<state>/pair_weight.csv, pair_weight_bins.csv, figS2_pair_weight.png."""
    from .analysis import pairweight as PW
    cfg, sets, state, level = _analysis(cohort, modsets, state, level)
    t = PW.report(cfg, sets, _state_out(cfg, out, state), state, level=level, n_boot=boot or cfg.n_boot)
    print(t[['label', 'n_pairs', 'slope_first', 'slope_second', 'first_share', 'first_share_lo', 'first_share_hi',
             'w_hat']].round(3).to_string(index=False))


@app.command('same-outcome')
def same_outcome(modsets: Optional[str] = SetsOpt, state: Optional[str] = StateOpt, level: Optional[str] = LevelOpt,
                 boot: Optional[int] = BootOpt,
                 out: Optional[str] = typer.Option(None, help='output folder (default: results/zoo/<state>)'),
                 cohort: Optional[str] = CohortOpt):
    """Figure S3: DS of the model and of its equal-weight late fusion when a modality is swapped in from a
    same-outcome donor (the control) and from an opposite-outcome donor, from the saved discordance scores
    -> results/zoo/<state>/same_outcome.csv, figS3_same_outcome.png."""
    from .analysis import control as CT
    cfg, sets, state, level = _analysis(cohort, modsets, state, level)
    t = CT.report(cfg, sets, _state_out(cfg, out, state), state, level=level, n_boot=boot or cfg.n_boot)
    print(t[['label', 'swapped', 'ds_model_opposite', 'ds_model_same', 'ds_late_opposite', 'ds_late_same']]
          .round(3).to_string(index=False))


ComputeOpt = typer.Option(True, help="compute the nested audit scores not yet cached (reads the vectors of each set's "
                                     "cohort version, analysis.cohort in mmd.toml: run it on a VM in the bucket's "
                                     "region)")


@app.command()
def audit(modsets: Optional[str] = SetsOpt, state: Optional[str] = StateOpt, level: Optional[str] = LevelOpt,
          compute: bool = ComputeOpt,
          models: str = typer.Option('', help='comma list (default: the default models of each set, common.ORDER)'),
          boot: Optional[int] = typer.Option(None, help='bootstrap resamples of the held-out stays (default: '
                                                        'analysis.n_boot_audit in mmd.toml)'),
          out: Optional[str] = typer.Option(None, help='output folder (default: results/zoo/<state>)'),
          cohort: Optional[str] = CohortOpt):
    """Figure 3: the excess weight on the first modality from training folds only (nested, cached in
    results/zoo/audit_cache/...) against held-out AUROC on patients whose first / second modality is misleading or
    whose calls agree
    -> results/zoo/<state>/audit.csv, audit_folds.csv, audit_curves.csv, audit_stats.csv, fig3a_balanced.png,
    fig3b_weighted.png (points only; *_bars.png: with intervals, for the supplement), figS4_selection.png (Figure 3
    without the groups' selection on the outcome)."""
    from .analysis import audit as AU
    cfg, sets, state, level = _analysis(cohort, modsets, state, level)
    AU.report(cfg, sets, _state_out(cfg, out, state), state, compute, _list(models), boot or cfg.n_boot_audit, level,
              cfg.w_step)


@app.command()
def analyze(compute: bool = ComputeOpt,
            supplement: bool = typer.Option(True, help='also the supplementary Figures S2-S5'),
            out: Optional[str] = typer.Option(None, help='output folder (default: results/zoo/<state>)'),
            cohort: Optional[str] = CohortOpt):
    """The paper analysis in one run, with the [mmd.analysis] settings of mmd.toml (sets, state, tier, w step,
    bootstrap resamples, margin): Figure 1 (early vs late fusion), Figure 2 (the weight on the first modality) and
    Figure 3 (that weight from training folds vs held-out AUROC), from the saved discordance scores, into one folder
    with the settings used (analysis_settings.json). The supplementary figures extend them: S1 (Figure 2 from a swap
    of the second modality), S2 (the weight from swap pairs), S3 (the same-outcome control), S4 (Figure 3 without
    selection on the outcome) and S5 (Figures 1-3 at each of analysis.other_states, in readout_<state>/). Any
    two-modality set; the note is the first modality when the set has one (analysis.common.pair)."""
    from .analysis import audit as AU, control as CT, noteweight as NW, pairweight as PW, states as ST, swap as SW
    cfg, sets, state, level = _analysis(cohort)
    folder = _state_out(cfg, out, state)
    _record(cfg, folder, sets, state, level)
    print(f'── Figure 1 ({", ".join(sets)}; {state} state, {level}) -> {folder}')
    SW.report(cfg, sets, folder, n_boot=cfg.n_boot, level=level, state=state, margin=cfg.margin)
    print('── Figure 2')
    print(NW.numbers(NW.report(cfg, sets, folder, state, level=level, n_boot=cfg.n_boot, w_step=cfg.w_step))
          .to_string(index=False))
    print('── Figure 3 (and Figure S4)')
    AU.report(cfg, sets, folder, state, compute, None, cfg.n_boot_audit, level, cfg.w_step)
    if not supplement:
        return
    print('── Figure S2: the weight from swap pairs')
    PW.report(cfg, sets, folder, state, level=level, n_boot=cfg.n_boot)
    print('── Figure S3: the same-outcome control')
    CT.report(cfg, sets, folder, state, level=level, n_boot=cfg.n_boot)
    folders = _readout_folders(cfg, folder, state)
    for st, sub in folders.items():
        if st == state:
            continue
        print(f'── Figure S5: Figures 1-3 at the {st} state -> {sub}')
        SW.report(cfg, sets, sub, n_boot=cfg.n_boot, level=level, state=st, margin=cfg.margin)
        NW.report(cfg, sets, sub, st, level=level, n_boot=cfg.n_boot, w_step=cfg.w_step)
        AU.report(cfg, sets, sub, st, compute, None, cfg.n_boot_audit, level, cfg.w_step)
    ST.report(folders, folder, sets, level)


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
