"""Series modalities written out as text, for the text-only baselines of the series models (models/ts_text.py).

A text LLM reads the same records the series models read, with no series encoder: the ECG and the vitals become
text in the prompt. Every function is deterministic (fixed precision, '–' for missing).

    vitals_grid(bundle)        the vitals window, one line per charted channel: every hourly value in order
    ecg_raw_text(bundle)       the 12 leads at 25 Hz (bin means of the 500 Hz record), 250 values per lead in mV
    ecg_machine_text(bundle)   the ECG cart's own readout of the tracing (MIMIC-IV-ECG machine_measurements, staged
                               as x_ecg_machine), pasted field by field as recorded: interval time points, axes,
                               acquisition settings and the automated statements

The machine readout is what the cart printed from this same tracing, measured by its own algorithm over all 12 leads.
It is given verbatim (nothing derived, cleaned or reworded), so no formatting choice of ours enters the prompt; empty
fields (unused report_k) are left out. It replaces the earlier neurokit2 measurements (lead II wavelet delineation),
whose intervals were implausible on this cohort (median QRS ~149 ms, PR ~98 ms, PR down to 24 ms).
"""
from threading import Lock

import numpy as np
import pandas as pd

from .clinical_text import VITAL_NAMES, nice

UNITS = {'degF': '°F', 'degC': '°C'}
VITAL_DIGITS = {'temperature_f': 1}            # the rest in whole units
ECG_HZ = 25

MACHINE_TABLE = 'x_ecg_machine'
MACHINE_FIELDS = ('rr_interval', 'p_onset', 'p_end', 'qrs_onset', 'qrs_end', 't_end', 'p_axis', 'qrs_axis', 't_axis',
                  'bandwidth', 'filtering', *(f'report_{k}' for k in range(18)))
MACHINE_HEADER = 'ECG machine readout, as recorded by the ECG cart (time points in ms, axes in degrees):'
# runner.dry_run's synthetic ECG has no study: it is shown this fixed readout (a real cohort ECG's, study 46484598)
SYNTHETIC = {'rr_interval': 652, 'p_onset': 40, 'p_end': 150, 'qrs_onset': 198, 'qrs_end': 274, 't_end': 572,
             'p_axis': 39, 'qrs_axis': -1, 't_axis': 13, 'bandwidth': '0.005-150 Hz',
             'filtering': '60 Hz notch Baseline filter', 'report_0': 'Sinus rhythm', 'report_2': 'Normal ECG'}
_machine, _machine_lock = None, Lock()


def _num(x, d=0):
    return '–' if x is None or not np.isfinite(x) else f'{x:.{d}f}'


def vitals_grid(bundle):
    """data.Bundle of vitals (K channels x L hours, NaN = not charted) -> one line per charted channel, or None."""
    if bundle is None:
        return None
    v = np.asarray(bundle.values, float)
    units = bundle.units or [''] * len(bundle.names)
    L = v.shape[1]
    lines = []
    for name, unit, row in zip(bundle.names, units, v):
        if not np.isfinite(row).any():
            continue
        u = UNITS.get(unit, unit)
        d = VITAL_DIGITS.get(name, 0)
        head = f'{nice(name, VITAL_NAMES)}{f" ({u})" if u else ""}, hourly, h0–h{L - 1}'
        lines.append(f'{head}: ' + ', '.join(_num(x, d) for x in row))
    if not lines:
        return None
    return '\n'.join([f'Hourly means over a {L} h window, in time order ("–" = not charted).'] + lines)


def ecg_raw_text(bundle, hz: int = ECG_HZ):
    """Raw 12-lead Bundle (mV, 500 Hz) -> 12 lines of `hz` x 10 s values (mean of each bin, gaps filled), 2 decimals."""
    if bundle is None:
        return None
    from ..data import prepare
    b = prepare(bundle, hz=hz, length=int(hz * 10), how='mean', fill=True)
    lines = [f'{len(b.names)} leads, {b.values.shape[1]} samples each at {hz} Hz over 10 s, in mV.']
    lines += [f'Lead {n}: ' + ', '.join(f'{x:.2f}' for x in row) for n, row in zip(b.names, b.values)]
    return '\n'.join(lines)


def machine_table() -> pd.DataFrame:
    """x_ecg_machine indexed by study_id, read once per process from the staged snapshot (mmd data stage)."""
    global _machine
    with _machine_lock:
        if _machine is None:
            from .. import config, data
            t = data.Tables(config.load()).get(MACHINE_TABLE)
            if t.study_id.duplicated().any():
                raise ValueError(f'{MACHINE_TABLE}: more than one row for some study_id')
            _machine = t.set_index('study_id')
    return _machine


def study_id(bundle) -> int:
    """The MIMIC-IV-ECG study of a loaded ECG: its record path ends in <study_id> (data.EcgLoader sets info['record'])."""
    record = (bundle.info or {}).get('record')
    if record is None:
        raise ValueError('ECG bundle without info["record"]: cannot find its machine readout')
    return int(str(record).rstrip('/').rsplit('/', 1)[-1])


def machine_readout(bundle) -> dict:
    """{field: value} of the ECG's machine row as recorded, empty fields left out. A cohort ECG without a row is an
    error (never a silent fallback)."""
    if (bundle.info or {}).get('record') == 'synthetic-ecg':
        return dict(SYNTHETIC)
    sid, t = study_id(bundle), machine_table()
    if sid not in t.index:
        raise KeyError(f'ECG study {sid}: no row in {MACHINE_TABLE}')
    row = t.loc[sid]
    return {k: row[k] for k in MACHINE_FIELDS if not pd.isna(row[k])}


def ecg_machine_text(bundle):
    """The machine readout pasted as text: a fixed header, then one `field: value` line per recorded field."""
    if bundle is None:
        return None
    return '\n'.join([MACHINE_HEADER] + [f'{k}: {v}' for k, v in machine_readout(bundle).items()])
