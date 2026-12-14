"""OpenTSLM-LFM3-1.7B-ECG (nathanrchn): OpenTSLM-SoftPrompt on LFM3-1.7B-Base with a fine-tuned Chronos-2 ECG encoder,
trained with OpenTSLM's curriculum ending in ECG-QA-CoT, on PTB-XL only (model card); no MIMIC. A third base LLM
family (LiquidAI's hybrid conv / attention) in the SP recipe, next to Llama 3.2 and Gemma 3.

Asked exactly as the other OpenTSLM-SP models (OpenTSLMSP): FusedPromptBuilder's prompt (the report in the
clinical-context block before the series, the same expert line, question, instructions and closing "Answer:"), one
labelled soft-prompt segment per lead ("This is ECG Lead II, it has mean ... and std ...:"), the same readouts (P(Yes)
at "Answer:", the state there, the answer-span mean) and the ECG projector mean from its own records.

What differs is what this checkpoint was trained with, reproduced from the checkpoint's inference.py (which follows
its training code): the ECG at 500 Hz, 10 s (5,000 samples; the other OpenTSLM checkpoints take PTB-XL at 100 Hz);
each lead z-scored and rounded through float16; Chronos-2 encoding the 12 leads of a record together (one group),
pairs of patch embeddings merged and projected into the LLM; the sequence BOS + pre-prompt + (label, ECG tokens) per
lead + post-prompt, text tokenized without special tokens. Runs in the `lfm3` uv group (transformers 5, the
checkpoint's remote LFM3 code, chronos-forecasting). One record per forward unless `--batch` (left padding, checked
by the smoke test); no mean swap.
"""
import numpy as np

from .base import register
from .hf_vlm import readouts_from_generate
from .opentslm import FusedPromptBuilder, OpenTSLMSP


@register
class OpenTSLMSPLFM3(OpenTSLMSP):
    name = 'opentslm-sp-lfm3'
    hf_id = 'nathanrchn/OpenTSLM-LFM3-1.7B-ECG'
    revision = '11e8813a7c8cdcb189bb8dc10dac369e517db5eb'   # main, 2026-12-11
    group = 'lfm3'
    modalities = ('e', 'n')
    meta = dict(fusion='prefix (soft prompt)', domain='time series', params='1.7B', mimic_exposure='none',
                base='lfm3-1.7b')
    keymap = {}
    lookups = [('ECG projector mean', 'pre-fusion', 'projector_mean', 'sp-prefix')]
    note_blind = ('ECG projector mean',)
    store_prefix = True
    supports_mean = False
    batches = True
    attn = 'sdpa'
    series_spec = {'e': dict(hz=500, length=5000, fill=True, znorm=True)}

    @classmethod
    def info(cls) -> dict:
        return dict(super(OpenTSLMSP, cls).info(), attention=cls.attn)

    def load(self, device='cuda'):
        import json
        import os

        import torch
        from chronos import Chronos2Pipeline
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        path = snapshot_download(self.hf_id, revision=self.revision)
        self.ts_cfg = json.load(open(os.path.join(path, 'ts_config.json')))
        self.tok = AutoTokenizer.from_pretrained(os.path.join(path, 'llm'))
        self.tok.padding_side = 'left'
        self.llm = AutoModelForCausalLM.from_pretrained(os.path.join(path, 'llm'), dtype=torch.bfloat16,
                                                        trust_remote_code=True, attn_implementation=self.attn
                                                        ).to(device).eval()
        self.model = self.llm
        self.attention = self.llm.config._attn_implementation
        enc = Chronos2Pipeline.from_pretrained(os.path.join(path, 'encoder'), device_map=device).model
        self.encoder = enc.float().eval()
        self.context = enc.chronos_config.context_length
        self.patch = enc.chronos_config.input_patch_size
        self.merge = self.ts_cfg['merge_tokens']
        d_in, d_out = enc.config.d_model * self.merge, self.llm.config.hidden_size
        self.projector = torch.nn.Sequential(torch.nn.LayerNorm(d_in), torch.nn.Linear(d_in, d_out), torch.nn.GELU(),
                                             torch.nn.Dropout(0.0))
        sd = load_file(os.path.join(path, 'projector.safetensors'))
        self.projector.load_state_dict({k.removeprefix('projector.'): v for k, v in sd.items()})
        self.projector.to(device).eval()
        self.dev = torch.device(device)
        first = lambda s: self.tok.encode(s, add_special_tokens=False)[0]
        yes = {first(s) for s in (' Yes', ' yes', 'Yes', 'yes')}
        no = {first(s) for s in (' No', ' no', 'No', 'no')}
        self.yes_ids, self.no_ids = sorted(yes - no), sorted(no - yes)
        self.prompts = FusedPromptBuilder()
        self.stat_mean = self.stat_std = None
        self.hidden = d_out
        self.stop_ids = {self.tok.eos_token_id}
        return self

    def describe(self):
        d = lambda ids: [self.tok.decode([i]) for i in ids]
        return dict(yes_ids=self.yes_ids, yes=d(self.yes_ids), no_ids=self.no_ids, no=d(self.no_ids),
                    bos=self.tok.bos_token_id, eos=self.tok.eos_token_id, pad=self.tok.pad_token_id,
                    context=self.context, patch=self.patch, merge=self.merge, attention=self.attention)

    # ── the input as the checkpoint's inference.py builds it ─────────────────
    def _text(self, s):
        ids = self.tok(s, add_special_tokens=False, return_tensors='pt').input_ids.to(self.dev)
        return self.llm.get_input_embeddings()(ids)[0]

    def _ecg_tokens(self, series):
        """One projected token block per lead; the leads of a record are one Chronos-2 group."""
        torch = self.torch
        n_max = max(len(x) for x in series)
        ctx = torch.full((len(series), n_max), float('nan'))
        for k, x in enumerate(series):
            x = x[-self.context:]
            ctx[k, n_max - len(x):] = x
        hidden = self.encoder.encode(context=ctx.to(self.dev),
                                     group_ids=torch.zeros(len(series), dtype=torch.long, device=self.dev))[0][0]
        out, m = [], self.merge
        for k, x in enumerate(series):
            n = -(-min(len(x), self.context) // self.patch)
            h = hidden[k, -(n + 2):-1].float()                    # n patch tokens + [REG]
            if m > 1:
                patches, reg = h[:-1], h[-1:]
                pad = (-n) % m
                if pad:
                    patches = torch.cat([patches.new_zeros(pad, patches.size(1)), patches])
                h = torch.cat([patches.reshape(-1, m * patches.size(1)), reg.repeat(1, m)])
            out.append(self.projector(h).to(torch.bfloat16))
        return out

    def _embed(self, d):
        """(sequence embeddings (L, H), the ECG tokens' mean (H,) or None) for one FusedPromptBuilder sample dict."""
        torch = self.torch
        bos = self.llm.get_input_embeddings()(torch.tensor([self.tok.bos_token_id], device=self.dev))
        parts = [bos, self._text(d['pre_prompt'])]
        ecg_mean = None
        if d['time_series_text']:
            # inference.py: each z-scored lead as float16, then float32
            series = [torch.tensor(np.asarray(x, np.float16), dtype=torch.float32) for x in d['time_series']]
            toks = self._ecg_tokens(series)
            for t, e in zip(d['time_series_text'], toks):
                parts += [self._text(t), e]
            ecg_mean = torch.cat(toks).float().mean(0)
        parts.append(self._text(d['post_prompt']))
        return torch.cat(parts), ecg_mean

    def forward(self, sample) -> dict:
        return self.forward_batch([sample])[0]

    def forward_batch(self, samples) -> list:
        torch = self.torch
        ss = [self.sample_dict(s) for s in samples]
        with torch.no_grad():
            rows, means = zip(*[self._embed(d) for d in ss])
            L = max(r.shape[0] for r in rows)
            embeds = rows[0].new_zeros(len(rows), L, rows[0].shape[-1])
            attn = torch.zeros(len(rows), L, dtype=torch.long, device=self.dev)
            for i, r in enumerate(rows):                          # left padding: all end at "Answer:"
                embeds[i, L - r.shape[0]:] = r
                attn[i, L - r.shape[0]:] = 1
            gen = self.llm.generate(inputs_embeds=embeds, attention_mask=attn, max_new_tokens=self.answer_tokens,
                                    do_sample=False, num_beams=1, eos_token_id=self.tok.eos_token_id,
                                    pad_token_id=self.tok.pad_token_id, output_hidden_states=True,
                                    output_logits=True, return_dict_in_generate=True)
        n_new = len(gen.logits)
        start = gen.sequences.shape[1] - n_new                    # 0 when only new tokens are returned
        res = []
        for i in range(len(ss)):
            r = readouts_from_generate(torch, gen, start, None, self.yes_ids, self.no_ids, self.tok, row=i,
                                       mask=attn[i].bool(), stop=self.stop_ids)
            res.append(dict(yes_probability=r['yes_probability'], yes_log_odds=r['yes_log_odds'],
                            prompt_last_state=r['prompt_last_state'], answer_mean_state=r['answer_mean_state'],
                            answer_text=r['answer_text'],
                            projector_mean=(means[i].cpu().numpy() if means[i] is not None
                                            else np.full(self.hidden, np.nan, np.float32))))
        return res
