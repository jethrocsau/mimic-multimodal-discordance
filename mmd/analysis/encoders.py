"""Standalone single-modality encoders: embeddings of every MIMIC-CXR image / MIMIC-IV-ECG recording made outside the
zoo ({emb}/encoders/), used as late-fusion evidence for the signal (the `encoder:<name>` benchmarks of
analysis.discordance). Same cohort, arms, donors, probe and note evidence as every other benchmark; only the
signal's representation changes.

    ENCODERS                     name -> Encoder: modality, source file(s), how a stored vector reduces to one row
    stage(cfg, manifest, name)   the vectors of every signal the manifest's slots hold, read once from the (large)
                                 source -> {emb}/encoders/staged/<modset>/<name>.npz   (mmd encoders stage)
    embeddings(cfg, manifest, name)   probe.Embeddings over the staged vectors (lookup by slot; mean slot = mean)

Sources are read as streams: a numeric array row by row (49-96 GB sources never sit in memory), a pickled (object)
array whole, a CSV in chunks; only the rows of the manifest's signals are kept.
"""
import zipfile
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Optional

import numpy as np

from .. import fsio

STAGED = 'staged'


def _same(d: str) -> str:
    return d


def _ecg_file(d: str) -> str:
    """A manifest ECG slot (`{raw}/mimic-iv-ecg/1.0/files/p1000/...`) -> the MIMIC-IV-ECG file key (`files/...`)."""
    return d.split('/1.0/', 1)[-1]


@dataclass(frozen=True)
class Encoder:
    label: str                              # shown in tables and figures
    mod: str                                # the modality it encodes
    source: str                             # under {emb}/encoders/: an .npz, a folder of .npz batches, or a .csv
    feature_axis: int = -1                  # a stored vector with more axes is averaged over all but this one
    key: Callable[[str], str] = _same       # manifest slot value -> the source's file key
    note: str = ''
    mimic_exposure: str = ''                # what of MIMIC it was trained on (from its paper; not on outcomes)

    @property
    def fmt(self) -> str:
        return 'csv' if self.source.endswith('.csv') else 'npz' if self.source.endswith('.npz') else 'npz_dir'


CXR = 'MIMIC-CXR images'                    # to be confirmed against each paper before publication
ENCODERS: Dict[str, Encoder] = {
    'medsiglip': Encoder('MedSigLIP', 'x', 'cxr_medsiglip/medsiglip_all.npz', mimic_exposure=CXR),
    'chexfound': Encoder('CheXFound', 'x', 'cxr_chexfound_concat/chexfound_concat_all.npz', mimic_exposure=CXR),
    'evax': Encoder('EVA-X', 'x', 'cxr_evax_concat/evax_concat_all.npz', mimic_exposure=CXR),
    'xrv-resnet': Encoder('XRV ResNet', 'x', 'cxr_xrv_r/cxr_xrv_r_all.npz', mimic_exposure=CXR),
    'xrv-densenet': Encoder('XRV DenseNet', 'x', 'cxr_xrv_d/cxr_xrv_d_all.npz', feature_axis=0,
                            note='1024 x 7 x 7 feature map, averaged over space', mimic_exposure=CXR),
    'chexagent': Encoder('CheXagent', 'x', 'cxr_chexagent_batch', note='1 x 128 x 768 tokens, averaged',
                         mimic_exposure=CXR),
    'elixir': Encoder('ELIXR', 'x', 'cxr_elixir_batch', mimic_exposure=CXR),
    'hubert-ecg': Encoder('HuBERT-ECG', 'e', 'ecg_hubert_embedding.csv', key=_ecg_file,
                          note='pretraining data: check whether MIMIC-IV-ECG is included'),
}


def get(name: str) -> Encoder:
    if name not in ENCODERS:
        raise ValueError(f'unknown encoder {name!r}; known: {", ".join(ENCODERS)}')
    return ENCODERS[name]


def _root(cfg) -> str:
    """Where the (large) source embeddings are read: cfg.encoders_root if set (e.g. another cohort version's
    {emb}/encoders, so a new version reuses them without a copy), else this version's {emb}/encoders."""
    return (getattr(cfg, 'encoders_root', '') or cfg.emb_dir('encoders')).rstrip('/')


def staged_path(cfg, modset: str, name: str) -> str:
    """Staged vectors always live under this version's own {emb}/encoders."""
    return f'{cfg.emb_dir("encoders")}/{STAGED}/{modset}/{name}.npz'


def _reduce(v, axis: int) -> np.ndarray:
    a = np.asarray(v, np.float32)
    if a.ndim <= 1:
        return a.ravel()
    a = np.moveaxis(a, axis, 0)
    return a.reshape(a.shape[0], -1).mean(1)


def _read_npz(f, want: set, axis: int) -> Dict[str, np.ndarray]:
    """{file key: vector} for the keys in `want`, from one .npz with `filenames` and `embeddings`."""
    out = {}
    with zipfile.ZipFile(f) as z:
        with z.open('filenames.npy') as m:
            names = np.lib.format.read_array(m, allow_pickle=True).astype(str)
        rows = {i for i, n in enumerate(names) if n in want}
        if not rows:
            return out
        with z.open('embeddings.npy') as m:
            version = np.lib.format.read_magic(m)
            shape, fortran, dtype = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                                     else np.lib.format.read_array_header_2_0)(m)
            if dtype.hasobject or fortran:                     # pickled rows (or column-major): read it whole
                m.close()
                with z.open('embeddings.npy') as m2:
                    a = np.lib.format.read_array(m2, allow_pickle=True)
                return {names[i]: _reduce(a[i], axis) for i in sorted(rows)}
            row = int(np.prod(shape[1:], dtype=np.int64)) * dtype.itemsize
            last = max(rows)
            for i in range(last + 1):                          # stream: row by row, keep the wanted ones
                buf = m.read(row)
                if i in rows:
                    out[names[i]] = _reduce(np.frombuffer(buf, dtype).reshape(shape[1:]), axis)
    return out


def _read_csv(path: str, want: set, chunk: int = 20000) -> Dict[str, np.ndarray]:
    import pandas as pd
    out = {}
    with fsio.open_(path) as f:
        for part in pd.read_csv(f, chunksize=chunk):
            part = part[part.iloc[:, 0].astype(str).isin(want)]
            for k, v in zip(part.iloc[:, 0].astype(str), part.iloc[:, 1:].to_numpy(np.float32)):
                out[k] = v
    return out


def slot_values(manifest, mod: str) -> set:
    """Every signal the manifest can resolve for `mod`: its per-stay slot tables (every tier), which hold the
    recipients AND their donors (Manifest.resolve reads the same tables)."""
    return {v for c in manifest.cohorts.values() if mod in c.slots
            for col in c.slots[mod].columns for v in c.slots[mod][col].dropna() if isinstance(v, str)}


def read_source(cfg, name: str, slots: Iterable[str]) -> Dict[str, np.ndarray]:
    """{manifest slot value: vector} for `slots`, read from the encoder's source."""
    enc = get(name)
    by_key = {enc.key(d): d for d in slots}
    want, src = set(by_key), f'{_root(cfg)}/{enc.source}'
    if enc.fmt == 'csv':
        got = _read_csv(src, want)
    else:
        files = [src] if enc.fmt == 'npz' else fsio.glob(f'{src}/*.npz')
        got = {}
        for p in files:
            with fsio.open_(p) as f:
                got.update(_read_npz(f, want - set(got), enc.feature_axis))
            print(f'  {name}: {len(got):,}/{len(want):,} signals after {p.rsplit("/", 1)[-1]}', flush=True)
    return {by_key[k]: v for k, v in got.items()}


def stage(cfg, manifest, name: str) -> str:
    """Read the source once and save the vectors of every signal the manifest holds -> staged_path."""
    enc = get(name)
    slots = slot_values(manifest, enc.mod)
    vec = read_source(cfg, name, slots)
    keys = sorted(vec)
    path = staged_path(cfg, manifest.name, name)
    fsio.save_npz(dict(keys=np.array(keys), vectors=np.stack([vec[k] for k in keys]).astype(np.float32)), path)
    print(f'  {name} ({enc.label}): {len(keys):,} of {len(slots):,} {enc.mod} signals -> {path}')
    return path


def vectors(cfg, modset: str, name: str) -> Optional[Dict[str, np.ndarray]]:
    """{manifest slot value: vector} from the staged file; None when the encoder is not staged for the set."""
    path = staged_path(cfg, modset, name)
    if not fsio.exists(path):
        return None
    z = fsio.load_npz(path, keys=['keys', 'vectors'])
    return dict(zip(z['keys'].astype(str), z['vectors']))


def embeddings(cfg, manifest, name: str):
    """probe.Embeddings over the staged vectors (None when not staged): a record's row is its slot's signal; the
    mean slot gets the mean vector. A signal the source lacks also gets the mean vector, so the encoder benchmark
    keeps the analysis's cohort (every stay and donor) instead of dropping the stays it touches."""
    from .probe import Embeddings
    enc, vec = get(name), vectors(cfg, manifest.name, name)
    if not vec:
        return None
    vec = {k: v for k, v in vec.items() if np.isfinite(v).all()}     # a source row that failed (NaN) = missing
    mean = np.mean(np.stack(list(vec.values())), 0)
    missing = slot_values(manifest, enc.mod) - set(vec)
    if missing:
        print(f'  encoder {name}: {len(missing)} of {len(missing) + len(vec)} {enc.mod} signals missing or NaN in the '
              'source, given the mean vector')
        vec = {**vec, **{d: mean for d in missing}}
    return Embeddings.from_lookup(enc.label, 'encoder', manifest, enc.mod, vec, mean_vec=mean)
