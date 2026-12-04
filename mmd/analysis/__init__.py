"""Steps 3 and 4, analyse and compare: the stored runs -> discordance tables -> cross-model figures (CPU only).

    discordance.py   one model x modality set: the model track against late-fusion benchmarks (own, prefusion,
                     encoder:<name>) on the same paired stays -> necessity, discordance sensitivity, excess
                     (zoo.Zoo.discordance / discordance_table, `mmd discordance`)
    encoders.py      standalone single-modality encoders staged per set, for the encoder:<name> benchmarks
                     (`mmd encoders stage`)
    fusion.py        across the zoo, from the stacked discordance tables: fusion level and excess discordance
                     (`mmd fusion`)
    common.py        what the paper figures share: the state each reads (answer / prompt), the models in figure
                     order and their labels, the saved per-stay scores, DS and excess
    swap.py          Figures 1, 1b, from the saved per-stay scores: late fusion with the model's own and every
                     swapped encoder against its early fusion, stay-bootstrap intervals (`mmd swap`)
    noteweight.py    Figure 2: modality bias, excess DS on one scale (-1 only the signal, 0 balanced, +1 only
                     the note) from the note and the signal swap
                     (`mmd note-weight`)
    audit.py         Figure 3: discordance sensitivity from training folds only (nested cross-fitting) against held-out
                     AUROC on all patients and on those whose note / signal is misleading (`mmd audit`)
    probe.py         Embeddings (record ids -> feature matrix) and Probe (the probe pipeline); also used by the
                     model adapters' lookup readouts (models/*.extra_readouts)
"""
