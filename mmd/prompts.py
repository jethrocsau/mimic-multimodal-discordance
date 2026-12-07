"""Shared prompt wording, so every model is asked the same question in the same words.

Two layouts share the question (QUESTIONS) and the answer instructions (DIRECT):
    text()          image-text and text models: one signal (a chest radiograph or an ECG) at SIGNAL_MARK, with
                    vitals, labs and the report as text blocks. Each adapter wraps it in its own chat template and
                    puts its own image token at SIGNAL_MARK
    section_text()  series models and their text baselines: one titled section per modality, in the order
                    ECG -> vitals -> labs -> report. A section is either a text block (the series written out) or
                    labelled series, one SIGNAL_MARK per series for the adapter's series token
A model whose stored records used its own prompt keeps it in its adapter (OpenTSLM), with QUESTIONS and DIRECT.

text(), para 0, is exactly the LLaVA-Med notebook's LlavaPromptBuilder text (so new LLaVA-Med records match the
stored ones). The three arms differ by one block: image (signal + question), notes (report + question), fused (both).
Vitals and labs (text blocks from models/clinical_text.py) go between the expert line and the report; when either is
present the expert line names every input the prompt holds. Without them the text is unchanged, byte for byte.

Factors (in the record id as ~order / ~para):
    order  'default' | 'flip': the model's usual slot order, or the other one. text() puts the signal first, so 'flip'
           puts it after the report; section_text() puts the series sections (ECG, vitals) after the text ones
           (labs, report); an adapter with its own layout (OpenTSLM: report before the series) flips its own default
    para   0 = the original question; 1, 2 = paraphrases
"""
from typing import Dict, List, Optional, Sequence

QUESTIONS = [
    'Is this patient at high risk of dying within one year of this ICU admission?',
    'Will this patient most likely die within one year of this ICU admission?',
    'Is death within one year of this ICU admission likely for this patient?',
]
DIRECT = ('Instructions:\n'
          '- Answer immediately with a single word.\n'
          '- Do not explain, do not give a rationale, do not restate the question.\n'
          'Respond with exactly one word, Yes or No.')
ANSWER_CUE = ' Answer:'
SIGNAL_MARK = '<<SIGNAL>>'          # where the adapter puts its image / series token(s)


def listing(parts: Sequence[str]) -> str:
    """'a', 'a and b', 'a, b and c'."""
    parts = list(parts)
    return parts[0] if len(parts) == 1 else ', '.join(parts[:-1]) + ' and ' + parts[-1]


def reviewing(nouns: Sequence[str]) -> str:
    """The expert sentence naming every input the prompt holds."""
    where = 'from the same ICU stay' if len(nouns) > 1 else 'from an ICU stay'
    return f'You are an expert clinician reviewing {listing(nouns)} {where}.'


# --- text(): one signal, the rest as text blocks ---

SIGNALS = {
    'cxr': dict(expert_signal='You are an expert radiologist reviewing a chest radiograph from an ICU stay.',
                expert_fused='You are an expert clinician reviewing a chest radiograph alongside a radiology '
                             'report from the same ICU stay.'),
    'ecg': dict(expert_signal='You are an expert cardiologist reviewing a 12-lead ECG from an ICU stay.',
                expert_fused='You are an expert clinician reviewing a 12-lead ECG alongside a radiology '
                             'report from the same ICU stay.'),
}
EXPERT_NOTES = 'You are an expert clinician reviewing a radiology report from an ICU stay.'
SIGNAL_NOUN = {'cxr': 'a chest radiograph', 'ecg': 'a 12-lead ECG'}


def arm(has_signal: bool, report: Optional[str]) -> str:
    return 'fused' if (has_signal and report) else ('signal' if has_signal else 'notes')


def expert_line(has_signal: bool, report: Optional[str], signal: str, vitals: Optional[str],
                labs: Optional[str]) -> str:
    """The expert sentence. Without vitals / labs: the original three sentences."""
    if not (vitals or labs):
        return {'fused': SIGNALS[signal]['expert_fused'], 'signal': SIGNALS[signal]['expert_signal'],
                'notes': EXPERT_NOTES}[arm(has_signal, report)]
    return reviewing(([SIGNAL_NOUN[signal]] if has_signal else []) + (['vital signs'] if vitals else [])
                     + (['laboratory results'] if labs else []) + (['a radiology report'] if report else []))


def text(has_signal: bool, report: Optional[str], signal: str = 'cxr', order: str = 'default', para: int = 0,
         vitals: Optional[str] = None, labs: Optional[str] = None) -> str:
    """The user turn, with SIGNAL_MARK where the signal goes (absent when there is no signal). `vitals` / `labs`:
    the text blocks of models.clinical_text, or None."""
    body = expert_line(has_signal, report, signal, vitals, labs)
    for block in (vitals, labs):
        if block:
            body += f'\n\n{block}'
    if report:
        body += f'\n\nRadiology report:\n{report}'
    body += f'\n\nQuestion: {QUESTIONS[int(para)]}\n\n{DIRECT}'
    if not has_signal:
        return body
    if order == 'flip' and report:                       # the signal right after the report block
        head, tail = body.split('\n\nQuestion: ', 1)
        return f'{head}\n\n{SIGNAL_MARK}\n\nQuestion: {tail}'
    return f'{SIGNAL_MARK}\n{body}'                    # signal first, as in the LLaVA-Med runs


# --- section_text(): one section per modality ---

SECTION_ORDER = ('e', 'v', 'l', 'n')
SERIES_MODS = ('e', 'v')            # the modalities a series model can take as series
NOUN = {'e': 'a 12-lead ECG', 'v': 'bedside vital signs', 'l': 'laboratory results', 'n': 'a radiology report'}
HEADER = {'e': '12-lead ECG', 'v': 'Vital signs', 'l': 'Laboratory results', 'n': 'Radiology report'}


def section_expert_line(mods: Sequence[str]) -> str:
    return reviewing([NOUN[m] for m in mods])


def labs_body(panel) -> Optional[str]:
    """The lab lines of clinical_text.labs_text (value, unit, low / high), without its own title; None if no lab
    has a value."""
    from .models.clinical_text import labs_text
    t = labs_text(panel)
    return t.split('\n', 1)[1] if t else None


def section_text(blocks: Dict[str, Optional[str]] = None, series: Dict[str, List[str]] = None,
                 order: str = 'default', para: int = 0) -> str:
    """The user turn: the expert line, one section per modality, the question and the instructions. blocks: {mod:
    text}, a written-out section (None / '' = not given); series: {mod: [label per series]}, a section of labelled
    SIGNAL_MARK placeholders. A modality comes from one or the other."""
    blocks = {m: b for m, b in (blocks or {}).items() if b}
    series = {m: s for m, s in (series or {}).items() if s}
    if set(blocks) & set(series):
        raise ValueError(f'{sorted(set(blocks) & set(series))}: given both as text and as series')
    mods = [m for m in SECTION_ORDER if m in blocks or m in series]
    if not mods:
        raise ValueError('nothing to put in the prompt')
    if order == 'flip':
        shown = [m for m in mods if m not in SERIES_MODS] + [m for m in mods if m in SERIES_MODS]
    else:
        shown = mods
    parts = [section_expert_line(mods)]
    for m in shown:
        body = blocks[m] if m in blocks else '\n'.join(f'{label} {SIGNAL_MARK}' for label in series[m])
        parts.append(f'{HEADER[m]}:\n{body}')
    parts.append(f'Question: {QUESTIONS[int(para)]}')
    parts.append(DIRECT)
    return '\n\n'.join(parts)
