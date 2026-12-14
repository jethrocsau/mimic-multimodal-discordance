"""Med-Flamingo-9B: OpenFlamingo-9B (CLIP ViT-L/14 + LLaMA-7B, gated cross-attention every 4th layer) trained on
medical textbooks (MTB, 4,721 books) and PMC-OA (PubMed Central figures); no MIMIC (arXiv 2307.15189, section 3.1).
The CXR set's medical cross-attention model, next to the prefix-fusion ones.

Built as the Med-Flamingo demo builds it (scripts/demo.py): open_flamingo's create_model_and_transforms with
ViT-L-14 / openai, LLaMA-7B (v1, huggyllama/llama-7b) and cross_attn_every_n_layers=4, then the checkpoint
(model.pt: the trained perceiver, cross-attention layers and token embeddings). The demo loads it with
strict=False, which would skip a renamed weight silently: load() refuses to run unless every checkpoint key is
used and the only weights it leaves out are the frozen CLIP and LLaMA ones. The weights are created in bf16 (an fp32
LLaMA-7B does not fit an L4's host memory); open-flamingo 2.0.1, installed by `mmd setup open-flamingo`.

The prompt is prompts.text() with `<image>` at the signal mark and the shared answer cue, the format the model was
trained on (`<image>` before its text, "Question: ... Answer:"); no chat template (a base model). The film goes
through the model's own CLIP preprocessing (224 px resize and centre crop). A record without the film gets a blank
image that no `<image>` token points to, so the cross-attention gives zero (open_flamingo masks text with no media).

Readouts as Flamingo.generate() runs: the image is encoded once, the cached media are used for every generated token
(`_use_cached_vision_x`), the layers are cleared after. Common readouts from the prefill and the generated steps;
signal_mean_state is NaN (the image enters by cross-attention, not as tokens); media_mean is the perceiver output
averaged over its 64 latents (NaN without the film), encoder_mean the CLIP patch tokens' mean. One record per
forward; no mean swap.
"""
import contextlib

import numpy as np

from .. import prompts
from .base import Adapter, ReadoutSpec, Sample, register, to_np
from .clinical_text import labs_text, vitals_text
from .hf_vlm import readouts_from_generate, yes_no_ids


@contextlib.contextmanager
def _default_dtype(torch, dtype):
    old = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old)


@register
class MedFlamingo(Adapter):
    name = 'med-flamingo'
    hf_id = 'med-flamingo/med-flamingo'
    revision = '7243cd83bd426ceade9c4de9844cc5e5f3ff75e0'   # main, 2026-12-11
    llama_id = 'huggyllama/llama-7b'                       # LLaMA-7B v1, the demo's base
    group = 'med-flamingo'
    signal, modalities, default_modset = 'cxr', ('x', 'n'), 'cxr_notes'
    meta = dict(fusion='gated cross-attention (Flamingo)', domain='medical', params='9B', mimic_exposure='none',
                base='llama-7b')
    readouts = [ReadoutSpec('yes probability', 'post-fusion', 'yes_probability'),
                ReadoutSpec('answer mean state', 'post-fusion', 'answer_mean_state', 'pca'),
                ReadoutSpec('prompt mean state', 'post-fusion', 'prompt_mean_state', 'pca'),
                ReadoutSpec('image media mean', 'cross-attention', 'media_mean', 'pca')]
    note_blind = ('image media mean',)
    encoder_readout = 'image media mean'
    batches = False
    supports_mean = False
    answer_tokens = 8
    frozen = ('vision_encoder.', 'lang_encoder.')         # weights the checkpoint may leave out (frozen backbones)
    trained = ('perceiver.', 'gated_cross_attn_layers')   # weights it must carry

    def load(self, device='cuda'):
        import torch
        from huggingface_hub import hf_hub_download
        import open_clip
        from open_flamingo import create_model_and_transforms
        self.torch = torch
        # OpenAI's CLIP weights were trained with QuickGELU. open_clip used to build them so for 'openai' (as when
        # Med-Flamingo was trained); current open_clip builds ViT-L-14 with GELU and only warns, so force it here.
        make = open_clip.create_model_and_transforms
        open_clip.create_model_and_transforms = lambda *a, **kw: make(*a, **{**kw, 'force_quick_gelu': True})
        try:
            with _default_dtype(torch, torch.bfloat16):
                model, self.image_processor, self.tok = create_model_and_transforms(
                    clip_vision_encoder_path='ViT-L-14', clip_vision_encoder_pretrained='openai',
                    lang_encoder_path=self.llama_id, tokenizer_path=self.llama_id, cross_attn_every_n_layers=4)
        finally:
            open_clip.create_model_and_transforms = make
        acts = {type(m).__name__ for m in model.vision_encoder.modules() if 'GELU' in type(m).__name__}
        if acts != {'QuickGELU'}:
            raise RuntimeError(f'med-flamingo: CLIP built with {acts}, not QuickGELU')
        self.clip_act = 'QuickGELU'
        sd = torch.load(hf_hub_download(self.hf_id, 'model.pt', revision=self.revision), map_location='cpu')
        res = model.load_state_dict(sd, strict=False)
        bad = [k for k in res.missing_keys if not k.startswith(self.frozen) or any(t in k for t in self.trained)]
        # the checkpoint (older transformers) stores each layer's rotary inv_freq buffer, a constant that newer LLaMA
        # code computes once for the model: accepted only if it equals the model's own
        rope = getattr(model.lang_encoder.model, 'rotary_emb', None)
        unexpected = []
        for k in res.unexpected_keys:
            if k.endswith('rotary_emb.inv_freq') and rope is not None and torch.allclose(
                    sd[k].float(), rope.inv_freq.float().cpu(), rtol=1e-3, atol=1e-6):
                continue
            unexpected.append(k)
        self.n_rope_buffers = len(res.unexpected_keys) - len(unexpected)
        if unexpected or bad:
            raise RuntimeError(f'med-flamingo checkpoint does not match the model: unexpected '
                               f'{unexpected[:5]} ({len(unexpected)}), missing trained {bad[:5]} '
                               f'({len(bad)})')
        self.n_loaded, self.n_missing = len(sd), len(res.missing_keys)
        del sd
        self.model = model.to(device=device, dtype=torch.bfloat16).eval()
        self.dev = next(self.model.parameters()).device
        self.tok.padding_side = 'left'
        self.yes_ids, self.no_ids = yes_no_ids(self.tok)
        self.media_id = self.tok.convert_tokens_to_ids('<image>')
        self.stop_ids = {self.model.eoc_token_id, self.tok.eos_token_id}
        self.hidden = self.model.lang_encoder.get_input_embeddings().embedding_dim
        return self

    def describe(self):
        d = lambda ids: [self.tok.decode([i]) for i in ids]
        return dict(yes_ids=self.yes_ids, yes=d(self.yes_ids), no_ids=self.no_ids, no=d(self.no_ids),
                    media_token_id=self.media_id, eoc_token_id=self.model.eoc_token_id,
                    checkpoint_keys=self.n_loaded, frozen_keys_from_backbones=self.n_missing,
                    rope_buffers_checked=self.n_rope_buffers, clip_act=self.clip_act,
                    vocab=len(self.tok), dtype=str(next(self.model.parameters()).dtype))

    def prompt(self, sample: Sample) -> str:
        has = sample.signals.get('x') is not None
        body = prompts.text(has, sample.report, self.signal, sample.order, sample.para,
                            vitals=vitals_text(sample.signals.get('v')), labs=labs_text(sample.signals.get('l')))
        return body.replace(prompts.SIGNAL_MARK, '<image>') + prompts.ANSWER_CUE

    def vision_x(self, sample: Sample):
        """(B=1, T_img=1, F=1, C, H, W) through the model's CLIP preprocessing; a blank film without the signal."""
        from PIL import Image
        im = sample.signals.get('x')
        if im is None:
            im = Image.new('RGB', (224, 224))
        x = self.image_processor(im.convert('RGB')).unsqueeze(0)
        return x[None, :, None].to(self.dev, self.torch.bfloat16)

    def forward(self, sample: Sample) -> dict:
        torch, fl = self.torch, self.model
        has = sample.signals.get('x') is not None
        enc = self.tok([self.prompt(sample)], return_tensors='pt').to(self.dev)
        ids, att = enc['input_ids'], enc['attention_mask']
        cap = {}
        h1 = fl.perceiver.register_forward_hook(lambda m, i, o: cap.__setitem__('media', o.detach().float()))
        h2 = fl.vision_encoder.register_forward_hook(
            lambda m, i, o: cap.__setitem__('vision', (o[1] if isinstance(o, tuple) else o).detach().float()))
        try:
            with torch.no_grad():
                fl.lang_encoder._use_cached_vision_x = True          # as Flamingo.generate()
                fl._encode_vision_x(vision_x=self.vision_x(sample))
                gen = fl.lang_encoder.generate(ids, attention_mask=att, eos_token_id=sorted(self.stop_ids),
                                               max_new_tokens=self.answer_tokens, do_sample=False, num_beams=1,
                                               pad_token_id=self.tok.pad_token_id, output_hidden_states=True,
                                               output_logits=True, return_dict_in_generate=True)
        finally:
            fl.lang_encoder.clear_conditioned_layers()
            fl.lang_encoder._use_cached_vision_x = False
            h1.remove()
            h2.remove()
        r = readouts_from_generate(torch, gen, ids.shape[1], None, self.yes_ids, self.no_ids, self.tok,
                                   stop=self.stop_ids)
        m, v = cap.get('media'), cap.get('vision')
        r['media_mean'] = (to_np(m.reshape(-1, m.shape[-1]).mean(0)) if has and m is not None
                           else np.full(m.shape[-1] if m is not None else 1024, np.nan, np.float32))
        r['encoder_mean'] = (to_np(v.reshape(-1, v.shape[-1]).mean(0)) if has and v is not None
                             else np.full(v.shape[-1] if v is not None else 1024, np.nan, np.float32))
        r['n_media_tokens'] = int((ids == self.media_id).sum())
        return r
