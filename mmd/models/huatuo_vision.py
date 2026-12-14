"""HuatuoGPT-Vision-7B (the transformers LLaVA-format `-hf` checkpoint): a medical VLM with no reported MIMIC
training. Its images are PubMed figures (PubMedVision, built from LLaVA-Med PMC, PMC-Inline and PMC-OA) plus the
general LLaVA-1.5 data (arXiv 2406.19280; the model card: "built with PubMedVision"). Prefix fusion as in
LLaVA-1.5: CLIP ViT-L/14-336 features (layer -2, CLS dropped, 576 tokens) through an MLP `multi_modal_projector`
into Qwen2-7B. A second medical CXR model next to llava-med, with another LLM and far more medical data.

Differences from the Gemma-style models in hf_vlm:
- the prompt format is the one the model was trained with (`<|user|>\\n...\\n<|assistant|>\\n`, the template on the
  model card). The tokenizer ships Qwen's ChatML template instead and the processor has none, so prompt() writes it;
- the checkpoint's processor_config leaves patch_size and vision_feature_select_strategy empty, which recent
  transformers needs to expand `<image>` into its 576 tokens; load() sets them from the model config;
- generation_config's pad_token_id (32001) is not this tokenizer's pad; load() uses the tokenizer's (<pad>);
- films are padded to a square with the CLIP mean colour before the processor (LLaVA-1.5's `pad` aspect ratio, as
  llava-med), so the 336 px centre crop keeps the whole film.

bf16 weights (~16 GB): an L4 or A100, not a T4.
"""
from .. import prompts
from .base import Sample, register
from .clinical_text import labs_text, vitals_text
from .hf_vlm import HFImageTextAdapter


def expand2square(im, fill):
    """LLaVA-1.5's pad-to-square: the film centred on a square of the image-mean colour."""
    from PIL import Image
    w, h = im.size
    if w == h:
        return im
    s = max(w, h)
    out = Image.new(im.mode, (s, s), fill)
    out.paste(im, ((s - w) // 2, (s - h) // 2))
    return out


@register
class HuatuoGPTVision7B(HFImageTextAdapter):
    name = 'huatuogpt-vision-7b'
    hf_id = 'FreedomIntelligence/HuatuoGPT-Vision-7B-hf'
    revision = 'a092ca6536fe74015770f603e24b4e1538f0f2ac'   # main, 2026-12-11
    signal, modalities, default_modset = 'cxr', ('x', 'n'), 'cxr_notes'
    meta = dict(fusion='prefix (MLP projector)', domain='medical', params='7B', mimic_exposure='none',
                base='qwen2-7b')
    torch_dtype = 'bfloat16'
    encoder_readout = 'signal projector mean'   # the pre-fusion readout for the analysis (what the LLM receives)

    def load(self, device='cuda'):
        super().load(device)
        cfg = self.model.config
        self.proc.patch_size = cfg.vision_config.patch_size                       # 14
        self.proc.vision_feature_select_strategy = cfg.vision_feature_select_strategy   # 'default': CLS dropped
        self.proc.num_additional_image_tokens = 1                                 # the CLS token
        gc = self.model.generation_config
        gc.pad_token_id = self.tok.pad_token_id
        eos = gc.eos_token_id if isinstance(gc.eos_token_id, (list, tuple)) else [gc.eos_token_id]
        self.stop_ids = {i for i in eos if i is not None} | {gc.pad_token_id}
        ip = self.proc.image_processor
        self.fill = tuple(int(round(255 * m)) for m in ip.image_mean)
        return self

    def describe(self):
        d = super().describe()
        d.update(patch_size=self.proc.patch_size, select=self.proc.vision_feature_select_strategy,
                 pad_token_id=self.tok.pad_token_id, stop_ids=sorted(self.stop_ids))
        return d

    def image(self, sample: Sample):
        im = sample.signals.get(self.image_mod)
        return None if im is None else expand2square(im, self.fill)

    def prompt(self, sample: Sample) -> str:
        body = prompts.text(self.image(sample) is not None, sample.report, self.signal, sample.order, sample.para,
                            vitals=vitals_text(sample.signals.get('v')), labs=labs_text(sample.signals.get('l')))
        body = body.replace(prompts.SIGNAL_MARK, self.proc.image_token)
        return f'<|user|>\n{body}\n<|assistant|>\n' + self.answer_cue

    def signal_mean(self, images, mod=None, batch=8):
        return super().signal_mean([None if im is None else expand2square(im, self.fill) for im in images],
                                   mod=mod, batch=batch)
