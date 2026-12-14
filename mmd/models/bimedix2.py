"""BiMediX2-4B (MBZUAI): a medical VLM on Phi-3.5-vision-instruct with no MIMIC training. Its instruction data
(BiMed-V: PMC-OA, Rad-VQA, Path-VQA, SLAKE, PMC-VQA, LLaVA-Med subsets and medical text QA) leaves MIMIC-CXR and
MIMIC-III to evaluation (arXiv 2412.07769). Prefix fusion: CLIP ViT-L/14-336 features (layer -2, CLS dropped) of
the film's HD crops plus a global view, through an MLP `img_projection` into Phi-3.5-mini (3.8B).

Run as hf_vlm runs the other image-text models, with what this checkpoint needs:
- Phi-3.5-vision is remote code (`trust_remote_code`), written for transformers < 4.48: it runs in the `phi3v` uv
  group, with eager attention (the remote code has no SDPA path; flash-attention is not installed);
- the prompt is the model's own chat template (`<|user|>\\n...<|end|>\\n<|assistant|>\\n`) around prompts.text(),
  with `<|image_1|>` at the signal mark, then the shared answer cue;
- the processor is the checkpoint's own (num_crops 4, from its preprocessor_config): the film is resized into up to
  four 336 px crops plus a global view, as the model was trained;
- the image positions in input_ids are negative (-1 for image 1); they give the signal span;
- encoder_mean is the layer the model reads (CLIP layer -2, CLS dropped), averaged over crops and patches;
  projector_mean the img_projection output averaged over its tokens (what the LLM receives).
One record per forward (batches = False); no mean swap. bf16 weights (~8 GB): a T4 holds it.
"""
import numpy as np

from .. import prompts
from .base import Sample, register, to_np
from .clinical_text import labs_text, vitals_text
from .hf_vlm import HFImageTextAdapter, _hooks, find_module, readouts_from_generate, yes_no_ids


@register
class BiMediX2_4B(HFImageTextAdapter):
    name = 'bimedix2-4b'
    hf_id = 'MBZUAI/BiMediX2-4B'
    revision = '06cf97dfddf73cc9524b5dd3c6e52840c3526913'   # main, 2026-12-11
    group = 'phi3v'
    batches = False
    supports_mean = False
    signal, modalities, default_modset = 'cxr', ('x', 'n'), 'cxr_notes'
    meta = dict(fusion='prefix (MLP projector)', domain='medical', params='4B', mimic_exposure='none',
                base='phi-3.5-vision')
    torch_dtype = 'bfloat16'
    encoder_readout = 'signal projector mean'
    image_marker = '<|image_1|>'

    def load(self, device='cuda'):
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor
        self.torch = torch
        self.proc = AutoProcessor.from_pretrained(self.hf_id, revision=self.revision, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.hf_id, revision=self.revision, trust_remote_code=True, torch_dtype=getattr(torch, self.torch_dtype),
            attn_implementation='eager', device_map=device).eval()
        self.tok = self.proc.tokenizer
        gc = self.model.generation_config
        eos = gc.eos_token_id if isinstance(gc.eos_token_id, (list, tuple)) else [gc.eos_token_id]
        end = self.tok.convert_tokens_to_ids('<|end|>')
        self.stop_ids = {i for i in eos if i is not None} | {end}
        self.dev = next(self.model.parameters()).device
        self.yes_ids, self.no_ids = yes_no_ids(self.tok)
        self.image_token_id = None
        self.vt_name, self.vt = find_module(self.model, 'img_processor')
        self.pj_name, self.pj = find_module(self.model, 'img_projection')
        self.layer_idx = getattr(self.model.model.vision_embed_tokens, 'layer_idx', -2)
        return self

    def describe(self):
        d = super().describe()
        d.update(stop_ids=sorted(self.stop_ids), num_crops=getattr(self.proc.image_processor, 'num_crops', None),
                 attention=self.model.config._attn_implementation, layer_idx=self.layer_idx)
        return d

    def prompt(self, sample: Sample) -> str:
        body = prompts.text(self.image(sample) is not None, sample.report, self.signal, sample.order, sample.para,
                            vitals=vitals_text(sample.signals.get('v')), labs=labs_text(sample.signals.get('l')))
        body = body.replace(prompts.SIGNAL_MARK, self.image_marker)
        return self.tok.apply_chat_template([{'role': 'user', 'content': body}], tokenize=False,
                                            add_generation_prompt=True) + self.answer_cue

    def inputs(self, sample: Sample):
        im = self.image(sample)
        x = self.proc(self.prompt(sample), [im] if im is not None else None, return_tensors='pt').to(self.dev)
        if 'pixel_values' in x:
            x['pixel_values'] = x['pixel_values'].to(self.model.dtype)
        return x

    def _span(self, ids):
        pos = (ids[0] < 0).nonzero().flatten()
        return (int(pos[0]), int(pos[-1]) + 1) if len(pos) else None

    def forward(self, sample: Sample) -> dict:
        torch = self.torch
        x = self.inputs(sample)
        cap = {}

        def vision(m, i, o):                     # the layer the model reads, CLS dropped, every crop
            hs = getattr(o, 'hidden_states', None)
            t = hs[self.layer_idx] if hs is not None else (o[0] if isinstance(o, tuple) else o.last_hidden_state)
            cap['vision'] = t[:, 1:].detach().float()

        def proj(m, i, o):
            cap.setdefault('proj', []).append(o.detach().float())
        with torch.no_grad(), _hooks([(self.vt, vision), (self.pj, proj)]):
            gen = self.model.generate(**x, max_new_tokens=self.answer_tokens, do_sample=False, use_cache=True,
                                      eos_token_id=sorted(self.stop_ids), pad_token_id=self.tok.pad_token_id,
                                      output_hidden_states=True, output_logits=True, return_dict_in_generate=True)
        ids = x['input_ids']
        r = readouts_from_generate(torch, gen, ids.shape[1], self._span(ids), self.yes_ids, self.no_ids, self.tok,
                                   stop=self.stop_ids)
        H = self.model.config.hidden_size
        if self.image(sample) is not None and 'proj' in cap:
            p = cap['proj'][0]
            r['projector_mean'] = to_np(p.reshape(-1, p.shape[-1]).mean(0))
            v = cap['vision']
            r['encoder_mean'] = to_np(v.reshape(-1, v.shape[-1]).mean(0))
        else:
            r['projector_mean'] = np.full(H, np.nan, np.float32)
            r['encoder_mean'] = np.full(self.model.config.img_processor['image_dim_out'], np.nan, np.float32)
        return r

    def forward_batch(self, samples) -> list:
        return [self.forward(s) for s in samples]
