"""Analysis of the stored model runs: how each multimodal model combines a clinical note with a physiological signal
(ECG or chest X-ray), measured against late fusion of single-modality probes, and the cross-model figures. Everything
here runs on CPU from saved embeddings or saved per-stay scores.

    discordance.py   one model and modality set: swap arms, probes and the discordance tables (`mmd discordance`)
    probe.py         embeddings and the probe pipeline the analyses share
    encoders.py      standalone single-modality encoders as alternative late-fusion inputs (`mmd encoders stage`)
    common.py        shared helpers: readout states, model order and labels, the set's two modalities, saved
                     scores, DS, the late-fusion curve and the weight read from it
    fusion.py        cross-model summary of fusion level and discordance (`mmd fusion`)
    swap.py          Figure 1: early vs late fusion, with each model's own and swapped encoders (`mmd swap`)
    noteweight.py    Figure 2: the model read on its own late-fusion curve, its weight and excess; S1, the same
                     from a swap of the second modality (`mmd note-weight`)
    audit.py         Figure 3: the excess weight on training folds against held-out AUROC when an input misleads;
                     S4, the same without selection on the outcome (`mmd audit`)
    pairweight.py    Figure S2: the weight from every swap pair, and the dose-response (`mmd pair-weight`)
    control.py       Figure S3: the same-outcome swap as a control (`mmd same-outcome`)
    states.py        Figure S5: Figures 1-3 with the early fusion read at other states (`mmd compare-states`)
    donors.py        how closely swap donors match their recipients (`mmd donor-match`)

`mmd analyze` runs Figures 1-3 and S1-S5 in one pass with the [mmd.analysis] settings.
"""
