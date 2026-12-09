"""Trained early fusion with a modality bias: can M-BLEND read the bias of a black box from outside?

Each black box is a small network trained on its own pretraining cohort (simulated as in recovery.py) and then frozen.
Each modality enters as an embedding h_a, h_b: its evidence along its own direction of a D-dim space, with noise
(recovery.state). Four modes, three that build a bias in and one control:

    attention   a FIXED mixing layer z = w h_a + (1 - w) h_b + eps, then a trained MLP. The weights renormalise over
                the modalities present, as attention does: with one modality, z = h + eps. The noise eps is added
                after the mix, so a down-weighted modality is buried under noise no later layer can remove (without it
                a trained MLP rescales the two directions back and the weight vanishes). The bias is set by hand: w.
    shared      control: the same fixed mix, but it also runs with one modality (the other at its mean), so the
                down-weighting is part of each modality's own encoding rather than of the fusion. M-BLEND, which
                measures the fusion against the model's own unimodal readouts, should report no built-in bias here.
    corrupt     no fixed weights: a standard early fusion (the two embeddings concatenated, then an MLP) trained with
                the ECG corrupted in a share p of training stays, drawn afresh every epoch. A corrupted ECG is another
                random stay's ECG, so the network cannot tell it is corrupted; the ECG simply looks less reliable,
                and the network learns to lean on the note. The bias is learned, not written in: dose p.
    corrupt_note  the same with the note corrupted instead, so the network learns to lean on the ECG: the bias
                should go the other way (w-hat below 1/2).

The MLP has two ReLU layers (64, 32) and a logistic output; its readout is the last hidden layer. As in the study,
the late-fusion readouts come from the same frozen network with one modality only (the other modality's embedding set
to its pretraining mean; in 'attention' the renormalised mix), and M-BLEND runs unchanged on a fresh study cohort:
cross-fitted probes, the note swap (J donors, opposite outcome, same fold), the curve and its inverse.

In 'attention' the true weight is the fixed w. In the corrupt modes the network learns its own bias, so there is no
exact true weight. Three checks:
    dose-response   w-hat should rise with the dose (w, or p)
    white box       w-hat against the network's own gradient share on the note:
                    w_grad = E|ds/dp_a| / (E|ds/dp_a| + E|ds/dp_b|), s the network's output log-odds and p_a, p_b
                    each modality's own calibrated log-odds (the scale of M-BLEND's weight); w_grad_raw is the same
                    share per unit of the simulated true evidence. The gradient share needs white-box access and
                    evidence on a common scale, which the simulation has and a real multimodal model does not.
    swap scale      the same share measured under the swaps themselves rather than a small step: w_swap from
                    E|s(a_d, b) - s(a, b)| / E|p_a(d) - p_a| for the note and likewise for the ECG (the same donors'
                    ECGs). A gradient is local; the swaps move a modality's evidence a long way, which is what w-hat
                    reads.

Each row also keeps the late-fusion curve c(w) (columns c_0.00 ... c_1.00), for the EDA charts. Runs are seeded from
(mode, setting, dose, rep), so a rerun gives the same rows. The sweep takes about 2 minutes with 31 workers on 32 cores; the
figures are drawn from the CSV by figures.py.

    python modality_eda/synthetic/trained_fusion.py [--out DIR] [--reps R] [--jobs N] [--smoke]
    -> trained_fusion_runs.csv
"""
import argparse
import os
import sys
import time
import warnings
import zlib

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier

sys.path.insert(0, os.path.dirname(__file__))
import recovery as R  # noqa: E402

MIX_NOISE = .3                         # SD per dimension of the noise added after the fixed mix
DELTA = .1                             # finite-difference step in log-odds, for the gradient share
EPOCHS = 40                            # training epochs of the corrupt-mode network (fresh corruption each)
CORRUPT = (0., .15, .3, .45, .6, .75, .9)
DOSES = {'attention': (.1, .3, .5, .7, .9), 'shared': (.1, .3, .5, .7, .9), 'corrupt': CORRUPT, 'corrupt_note': CORRUPT}


def hidden(net, Z):
    A = Z
    for W, b in zip(net.coefs_[:-1], net.intercepts_[:-1]):
        A = np.maximum(A @ W + b, 0)
    return A


def logit_out(net, Z):
    return (hidden(net, Z) @ net.coefs_[-1] + net.intercepts_[-1]).ravel()


def one(mode, setting, dose, rep):
    warnings.filterwarnings('ignore')
    s = R.SETTINGS[setting]
    rng = np.random.default_rng(zlib.crc32(repr(('trained', mode, setting, dose, rep)).encode()))
    u = rng.normal(size=(2, R.D))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    w = dose
    noise = lambda shape: rng.normal(0, MIX_NOISE, shape)
    if mode.startswith('corrupt'):
        joint = lambda Ha, Hb: np.concatenate(np.broadcast_arrays(Ha, Hb), axis=-1)
    else:
        joint = lambda Ha, Hb: w * Ha + (1 - w) * Hb + noise(np.broadcast(Ha, Hb).shape)

    # pretraining cohort: the black box is fitted here and then frozen
    yt, _, lat, lbt, _, _ = R.simulate(rng, **s)
    sca, scb = (float(lat.mean()), float(lat.std())), (float(lbt.mean()), float(lbt.std()))
    Hat, Hbt = R.state(lat, u[0], rng, sca), R.state(lbt, u[1], rng, scb)
    mean_a, mean_b = Hat.mean(0), Hbt.mean(0)
    if mode.startswith('corrupt'):
        net = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, learning_rate_init=1e-3, random_state=rep)
        nt = len(yt)
        for _ in range(EPOCHS):
            Ha_c, Hb_c = Hat.copy(), Hbt.copy()
            bad = rng.random(nt) < dose                          # fresh corruption every epoch
            if mode == 'corrupt':                                # the ECG: another random stay's, undetectable
                Hb_c[bad] = Hbt[rng.integers(0, nt, bad.sum())]
            else:                                                # corrupt_note: the note, likewise
                Ha_c[bad] = Hat[rng.integers(0, nt, bad.sum())]
            net.partial_fit(joint(Ha_c, Hb_c), yt, classes=[0, 1])
    else:
        net = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, max_iter=400, early_stopping=True,
                            random_state=rep).fit(joint(Hat, Hbt), yt)

    # study cohort (clean inputs), read through the frozen network
    y, folds, la, lb, donors, _ = R.simulate(rng, **s)
    n = len(y)
    Ha, Hb = R.state(la, u[0], rng, sca), R.state(lb, u[1], rng, scb)
    Z = joint(Ha, Hb)
    he = hidden(net, Z)                                          # early fusion: both modalities
    if mode == 'attention':                                      # renormalised: alone, a modality has weight 1
        ha, hb = hidden(net, Ha + noise(Ha.shape)), hidden(net, Hb + noise(Hb.shape))
    else:                                                        # the other modality at its mean
        ha, hb = hidden(net, joint(Ha, mean_b[None, :])), hidden(net, joint(mean_a[None, :], Hb))
    Zcf = joint(Ha[donors], Hb[:, None, :])
    he_cf = hidden(net, Zcf.reshape(n * R.J, -1)).reshape(n, R.J, -1)
    pa, pa_d = R.probe_scores(y, folds, ha, ha[donors])
    pb, pb_d = R.probe_scores(y, folds, hb, hb[donors])
    pe, pe_cf = R.probe_scores(y, folds, he, he_cf)
    c = R.fusion_curve(y, pa, pb, R.WS, a_cf=pa_d)
    d = R.ds(y, pe, pe_cf)

    # white box: the network's own sensitivity to each modality's evidence
    step_a, step_b = (DELTA / sca[1]) * u[0], (DELTA / scb[1]) * u[1]
    if mode.startswith('corrupt'):
        da, db = np.r_[step_a, np.zeros(R.D)], np.r_[np.zeros(R.D), step_b]
    else:
        da, db = w * step_a, (1 - w) * step_b
    s0 = logit_out(net, Z)
    ga, gb = (logit_out(net, Z + da) - s0) / DELTA, (logit_out(net, Z + db) - s0) / DELTA
    w_grad_raw = float(np.mean(np.abs(ga)) / (np.mean(np.abs(ga)) + np.mean(np.abs(gb))))
    # per unit of each modality's OWN calibrated log-odds: d s / d p = (d s / d l) / (d p / d l)
    ka, kb = np.polyfit(la, pa, 1)[0], np.polyfit(lb, pb, 1)[0]
    sa, sb = np.mean(np.abs(ga)) / ka, np.mean(np.abs(gb)) / kb
    # swap scale: the change in the network's output per unit change of each modality's own calibrated log-odds,
    # under the swaps (the same donors give their note, then their ECG). Its noise is drawn after every other quantity,
    # so the other columns do not depend on it.
    head = lambda H: (H @ net.coefs_[-1] + net.intercepts_[-1])[..., 0]
    move_a = np.mean(np.abs(head(he_cf) - s0[:, None])) / np.mean(np.abs(pa_d - pa[:, None]))
    Zcf_b = joint(Ha[:, None, :], Hb[donors])
    move_b = (np.mean(np.abs(logit_out(net, Zcf_b.reshape(n * R.J, -1)).reshape(n, R.J) - s0[:, None]))
              / np.mean(np.abs(pb_d - pb[:, None])))
    st = LogisticRegression(C=1e6, max_iter=2000).fit(np.c_[pa, pb], y).coef_[0]
    return dict(mode=mode, setting=setting, dose=dose, rep=rep, w_hat=R.read_w(R.WS, c, d),
                w_grad=float(sa / (sa + sb)), w_grad_raw=w_grad_raw, w_swap=float(move_a / (move_a + move_b)),
                w_mle=float(st[0] / st.sum()) if (st > 0).all() else np.nan,
                identifiable=R.identifiable(R.WS, c), ds_model=d,
                auroc_model=roc_auc_score(y, pe), auroc_a=roc_auc_score(y, pa), auroc_b=roc_auc_score(y, pb),
                auroc_net=roc_auc_score(y, s0), **{f'c_{v:.2f}': float(x) for v, x in zip(R.WS, c)})


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default=R.RESULTS)
    p.add_argument('--reps', type=int, default=20)
    p.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument('--modes', default='attention,shared,corrupt,corrupt_note')
    p.add_argument('--smoke', action='store_true', help='one ECG-like run per mode at a middle dose')
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    modes = a.modes.split(',')
    if a.smoke:
        for m in modes:
            t = time.time()
            r = one(m, 'ECG-like', DOSES[m][3], 0)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if not k.startswith('c_')},
                  f'{time.time() - t:.0f}s', flush=True)
        return
    todo = [(m, st, dz, r) for m in modes for st in R.SETTINGS for dz in DOSES[m] for r in range(a.reps)]
    t0 = time.time()
    print(f'{len(todo)} runs on {a.jobs} workers', flush=True)
    df = pd.DataFrame(Parallel(n_jobs=a.jobs, verbose=2)(delayed(one)(*j) for j in todo))
    df.to_csv(f'{a.out}/trained_fusion_runs.csv', index=False)
    ok = df[df.identifiable]
    print(f'{len(df)} runs in {(time.time() - t0) / 60:.1f} min; identifiable {df.identifiable.mean():.0%}')
    print(df.groupby(['mode', 'setting', 'dose'])[['w_hat', 'w_grad', 'w_swap', 'w_mle', 'auroc_model',
                                                   'auroc_a', 'auroc_b']].mean().round(3).to_string())
    for (m, st), g in ok.groupby(['mode', 'setting']):
        print(f'{m} {st}: Spearman(dose, w_hat) {spearmanr(g.dose, g.w_hat).statistic:+.2f}; '
              f'mean |w_hat - w_grad| {np.mean(np.abs(g.w_hat - g.w_grad)):.3f}; '
              f'mean |w_hat - w_swap| {np.mean(np.abs(g.w_hat - g.w_swap)):.3f}')


if __name__ == '__main__':
    main()
