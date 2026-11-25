"""Bayesian facies classification in impedance space (blind wells, LOWO) - variants.

    posterior(f | z, ctx)  ~  p(z | f, zone) * prior(f | ctx)
z    : inverted properties at the cell (s10), as AI x VP/VS or AI x EI(30 deg) (Paiva 2021: best
       reservoir separation in AI x EI30). p(z | f, zone) = weighted Gaussian KDE from the training wells
       (inverted values at the wells, so the inversion noise is in the likelihood).
prior: 'zona'     class proportions of the zone in the training wells
       'contexto' p(f | zone, relative position, time below seabed, property trends) - classifier
                  without seismic (no class balancing, i.e. calibrated proportions)
'markov': vertical first-order Markov chain prior along each well column (Larsen et al. 2006):
       transition matrix counted on consecutive cells of the training wells, forward-backward
       with local evidence  p(z|f) * prior(f|ctx) / p(f).
Usage: python -m faciesgan_export.s10c_bayes_facies [suffix]   (suffix of time_INV_*{suffix}.npy)
Output: WORK/bayes_facies_test{suffix}.json
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from sklearn.ensemble import HistGradientBoostingClassifier

from faciesgan_export import config as C
from faciesgan_export.s03_model import (DERIVED_WEIGHT, NZONE, PROPS, STACKS, Trend, build_X, gbc,
                                        seismic_features, upscale_wells)

INV_PROPS = ("AI", "VPVS", "RHO")
EI_DEG = 30.0


def load(suffix=""):
    ax = np.load(C.WORK / "axes.npy", allow_pickle=True).item()
    ils, xls, ts = ax["il"], ax["xl"], ax["t"]
    hs = np.load(C.WORK / "framework.npz")["horizons"]
    wells = pd.read_parquet(C.WORK / "wells.parquet")
    heads = pd.read_csv(C.WORK / "well_heads.csv")
    S = upscale_wells(wells, heads, ils, xls, ts, hs)
    inv = {p: np.load(C.WORK / f"time_INV_{p}{suffix}.npy", mmap_mode="r") for p in INV_PROPS}
    cubes = {s: np.load(C.WORK / f"seis_{s}.npy", mmap_mode="r") for s in STACKS}
    scale = {s: float(np.std(cubes[s][::8, ::8, :])) for s in STACKS}
    rows, feats, seis = [], [], []
    for (i, j), g in S.groupby(["I", "J"], sort=False):
        k = g.K.values + g.TIEK.values
        seis.append(seismic_features(cubes, scale, i, np.array([j]), k))
        kk = np.clip(k[:, None] + np.array([-1, 0, 1])[None], 0, len(ts) - 1)
        feats.append(np.stack([np.nanmean(np.log(np.asarray(inv[p][i, j])[kk]), 1) for p in INV_PROPS], 1))
        rows.append(g.assign(KT=k))
    S = pd.concat(rows, ignore_index=True)
    F = np.concatenate(feats)
    jz = set(np.unique(S.ZONE[S.FAC7.notna() & S.JIFI]))
    S.loc[S.FAC7.notna() & ~S.JIFI & ~S.ZONE.isin(jz), "FAC7"] = np.nan
    return S, F, np.concatenate(seis)


def ei_log(F, vpvs_med):
    lai, lvpvs, lrho = F[:, 0], F[:, 1], F[:, 2]
    lvp = lai - lrho
    lvs = lvp - lvpvs
    K = 1.0 / vpvs_med ** 2
    th = np.radians(EI_DEG)
    s2, t2 = np.sin(th) ** 2, np.tan(th) ** 2
    return (1 + t2) * lvp - 8 * K * s2 * lvs + (1 - 4 * K * s2) * lrho


def forward_backward(psi, P):
    """psi (n, c) local evidence, P (c, c) transitions -> marginal posteriors (n, c)."""
    n, c = psi.shape
    a = np.zeros((n, c))
    b = np.ones((n, c))
    a[0] = psi[0] / psi[0].sum()
    for t in range(1, n):
        a[t] = psi[t] * (a[t - 1] @ P)
        a[t] /= a[t].sum()
    for t in range(n - 2, -1, -1):
        b[t] = P @ (psi[t + 1] * b[t + 1])
        b[t] /= b[t].sum()
    post = a * b
    return post / post.sum(1, keepdims=True)


def main():
    suffix = sys.argv[1] if len(sys.argv) > 1 else ""
    S, F, SE = load(suffix)
    zone, r, tbs = S.ZONE.values, S.R.values.astype(np.float32), S.TBS.values.astype(np.float32)
    trends = {p: Trend(S, p) for p in PROPS}
    T = np.stack([trends[p](zone, r, tbs, S.X.values, S.Y.values) for p in PROPS], 1)
    XG = build_X(SE, zone, r, tbs, T)              # s03 seismic classifier features
    CTX = np.hstack([np.eye(NZONE)[zone], r[:, None], tbs[:, None] / 1000.0, T]).astype(np.float32)
    y = S.FAC7.values
    ok = np.isfinite(y) & np.isfinite(F).all(1)
    jifi = S.JIFI.values.astype(bool)
    wgt = np.where(jifi, 1.0, DERIVED_WEIGHT)
    wn, sw, kt = S.WELL.values, S.SW.values, S.KT.values
    vpvs_med = float(np.exp(np.nanmedian(F[ok, 1])))
    Z = {"AI_VPVS": F[:, :2], "AI_EI30": np.stack([F[:, 0], ei_log(F, vpvs_med)], 1)}
    classes = np.unique(y[ok]).astype(int)
    ci = {c: n for n, c in enumerate(classes)}

    # (impedance pair, prior, markov, likelihood exponent: <1 tempers a noisy likelihood)
    variants = [("AI_VPVS", "zona", False, 1.0), ("AI_EI30", "zona", False, 1.0),
                ("AI_EI30", "contexto", False, 1.0), ("AI_EI30", "contexto", False, 0.5),
                ("AI_VPVS", "contexto", False, 0.5), ("AI_EI30", "contexto", True, 0.5),
                (None, "contexto", False, 1.0), (None, "contexto", True, 1.0),
                # ensembles with the s03 classifier ('gbc'): its probabilities alone, x impedance
                # likelihood^alpha, or the mean of its probabilities and the Bayesian posterior
                (None, "gbc", False, 1.0), ("AI_EI30", "gbc", False, 0.5), ("AI_EI30", "gbc", False, 1.0),
                ("AI_VPVS", "gbc", False, 0.5), ("AI_EI30", "media", False, 0.5),
                # 2- and 3-member ensembles (classifier, Bayesian, context-only prior), with/without Markov
                ("AI_EI30", "media", True, 0.5), ("AI_EI30", "media3", False, 0.5), ("AI_EI30", "media3", True, 0.5)]
    preds = {v: np.full(len(S), np.nan) for v in variants}
    for w in np.unique(wn[ok & jifi]):
        te = ok & jifi & (wn == w)
        if te.sum() < 20:
            continue
        tr = ok & (wn != w)
        # priors
        pz = np.zeros((len(S), len(classes)))
        for zz in np.unique(zone[te]):
            m = tr & (zone == zz)
            for c in classes:
                pz[zone == zz, ci[c]] = wgt[m & (y == c)].sum() + 1.0
        pz /= pz.sum(1, keepdims=True).clip(1e-12)
        pc = np.zeros_like(pz)
        hgb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                             min_samples_leaf=40, l2_regularization=1.0, random_state=0)
        hgb.fit(CTX[tr], y[tr].astype(int), sample_weight=wgt[tr])
        pc[:, [ci[c] for c in hgb.classes_]] = hgb.predict_proba(CTX)
        pg = np.zeros_like(pz)
        mg = gbc().fit(XG[tr], y[tr].astype(int), sample_weight=wgt[tr])
        tmp = np.zeros((int(te.sum()), len(classes)))
        tmp[:, [ci[c] for c in mg.classes_]] = mg.predict_proba(XG[te])
        pg[te] = tmp
        pbar = np.array([wgt[tr & (y == c)].sum() for c in classes]) + 1.0
        pbar /= pbar.sum()
        # vertical transitions on consecutive cells of the training wells
        P = np.ones((len(classes), len(classes)))
        for _, g in S[tr].groupby("WELL"):
            g = g.sort_values("KT")
            f, k = g.FAC7.values.astype(int), g.KT.values
            for t in range(1, len(g)):
                if k[t] - k[t - 1] == 1:
                    P[ci[f[t - 1]], ci[f[t]]] += 1
        P /= P.sum(1, keepdims=True)
        # likelihoods p(z | f, zone)
        lik = {}
        for zn, Zf in Z.items():
            L = np.full((len(S), len(classes)), 1e-12)
            for zz in np.unique(zone[te]):
                ez = te & (zone == zz)
                for c in classes:
                    m = tr & (zone == zz) & (y == c)
                    if m.sum() < 10:
                        m = tr & (y == c)
                    if m.sum() < 10:
                        continue
                    L[ez, ci[c]] = gaussian_kde(Zf[m].T, weights=wgt[m])(Zf[ez].T) + 1e-12
            lik[zn] = L
        order = np.nonzero(te)[0][np.argsort(kt[te])]
        for v in variants:
            zn, prior, markov, alpha = v
            pri = {"zona": pz, "contexto": pc, "gbc": pg, "media": pc, "media3": pc}[prior]
            L = lik[zn] ** alpha if zn else np.ones_like(pri)
            post = L * pri
            if prior == "media":                 # mean of Bayesian posterior and classifier probabilities
                post = 0.5 * post / post.sum(1, keepdims=True).clip(1e-300) + 0.5 * pg
            elif prior == "media3":              # + context-only prior as third member
                post = (post / post.sum(1, keepdims=True).clip(1e-300) + pg + pc) / 3.0
            if markov:
                psi = (post / pbar)[order]
                psi /= psi.sum(1, keepdims=True)
                seg = np.concatenate([[0], np.nonzero(np.diff(kt[order]) != 1)[0] + 1, [len(order)]])
                out = np.zeros_like(psi)
                for a, b in zip(seg[:-1], seg[1:]):
                    out[a:b] = forward_backward(psi[a:b], P)
                preds[v][order] = classes[out.argmax(1)]
            else:
                preds[v][te] = classes[post[te].argmax(1)]
    res = {}
    for v, pred in preds.items():
        m = np.isfinite(pred)
        acc4 = float((C.facies7_to_4(pred[m], sw[m]) == C.facies7_to_4(y[m], sw[m])).mean())
        acc7 = float((pred[m] == y[m]).mean())
        p4, y4 = C.facies7_to_4(pred[m], sw[m]), C.facies7_to_4(y[m], sw[m])
        rec = {int(c): float((p4[y4 == c] == c).mean()) for c in np.unique(y4)}
        bal = float(np.mean(list(rec.values())))
        name = f"{v[0] or 'sem_impedancia'}|prior_{v[1]}|{'markov' if v[2] else 'independente'}|a{v[3]}"
        res[name] = dict(acc4=round(acc4, 4), acc7=round(acc7, 4), bal4=round(bal, 4),
                         recall4={k: round(x, 3) for k, x in rec.items()}, n=int(m.sum()))
        print(f"{name:46s} FAC4 {acc4:.3f}  FAC7 {acc7:.3f}  balanced4 {bal:.3f}  recall {res[name]['recall4']}",
              flush=True)
    (C.WORK / f"bayes_facies_test{suffix}.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
