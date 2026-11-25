"""Kohonen self-organising map (SOM) for seismic facies - blind-well (LOWO) test.

The SOM is trained without labels (batch SOM, hexagon-free rectangular grid, Gaussian neighbourhood)
on the standardised attributes of all labelled well cells (labels unused, as when training on the
whole cube). Calibration: each node gets the weighted facies proportions of the *training-well* cells
mapped to it, smoothed over neighbouring nodes; a blind cell takes the probabilities of its node.
Variants: SOM alone, and SOM as a 4th member of the 3-member ensemble + vertical Markov (s10c
configuration: alpha 0.5, equal weights, global transition matrix, beta 1).
Attribute sets: 'sismica' (s03 seismic window features), 'sismica+imp' (+ inverted AI, EI30, VP/VS).
Output: WORK/som_test.json
"""

from __future__ import annotations

import json

import numpy as np
from scipy.stats import gaussian_kde
from sklearn.ensemble import HistGradientBoostingClassifier

from faciesgan_export import config as C
from faciesgan_export.s03_model import DERIVED_WEIGHT, NZONE, PROPS, Trend, build_X, gbc
from faciesgan_export.s10c_bayes_facies import ei_log, forward_backward, load

GRID = (12, 12)
EPOCHS = 40
NODE_SMOOTH = 1.0           # neighbourhood (nodes) used to smooth the node facies proportions


def train_som(X, grid=GRID, epochs=EPOCHS, seed=0):
    rng = np.random.default_rng(seed)
    gy, gx = np.meshgrid(np.arange(grid[0]), np.arange(grid[1]), indexing="ij")
    pos = np.stack([gy.ravel(), gx.ravel()], 1).astype(float)
    # initialise on the first two principal components
    u, s, vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
    pc = (pos - pos.mean(0)) / pos.std(0)
    W = X.mean(0) + pc[:, :1] * s[0] / np.sqrt(len(X)) * vt[0] + pc[:, 1:2] * s[1] / np.sqrt(len(X)) * vt[1]
    d2pos = ((pos[:, None] - pos[None]) ** 2).sum(-1)
    s0, s1 = max(grid) / 2.0, 0.7
    for e in range(epochs):
        sig = s0 * (s1 / s0) ** (e / max(epochs - 1, 1))
        bmu = np.argmin(((X[:, None, :] - W[None]) ** 2).sum(-1), 1)
        H = np.exp(-d2pos[bmu] / (2 * sig * sig))           # (n, nodes)
        W = (H.T @ X) / H.sum(0)[:, None].clip(1e-12)
    return W, pos


def bmu_of(X, W):
    return np.argmin(((X[:, None, :] - W[None]) ** 2).sum(-1), 1)


def main():
    S, F, SE = load("")
    zone, r, tbs = S.ZONE.values, S.R.values.astype(np.float32), S.TBS.values.astype(np.float32)
    trends = {p: Trend(S, p) for p in PROPS}
    T = np.stack([trends[p](zone, r, tbs, S.X.values, S.Y.values) for p in PROPS], 1)
    XG = build_X(SE, zone, r, tbs, T)
    CTX = np.hstack([np.eye(NZONE)[zone], r[:, None], tbs[:, None] / 1000.0, T]).astype(np.float32)
    y = S.FAC7.values
    ok = np.isfinite(y) & np.isfinite(F).all(1)
    jifi = S.JIFI.values.astype(bool)
    wgt = np.where(jifi, 1.0, DERIVED_WEIGHT)
    wn, sw, kt = S.WELL.values, S.SW.values, S.KT.values
    ei = ei_log(F, float(np.exp(np.nanmedian(F[ok, 1]))))
    Zf = np.stack([F[:, 0], ei], 1)
    classes = np.unique(y[ok]).astype(int)
    ci = {c: n for n, c in enumerate(classes)}
    nc = len(classes)

    def std(A):
        A = np.nan_to_num(A.astype(float))
        return (A - A[ok].mean(0)) / A[ok].std(0).clip(1e-9)
    sets = {"sismica": std(SE), "sismica+imp": np.hstack([std(SE), 2.0 * std(np.stack([F[:, 0], ei, F[:, 1]], 1))])}
    soms = {}
    for name, A in sets.items():
        W, pos = train_som(A[ok])
        soms[name] = (bmu_of(A, W), pos)
        print(f"SOM {name}: {A.shape[1]} attributes, {GRID[0]}x{GRID[1]} nodes, "
              f"{len(np.unique(soms[name][0][ok]))} nodes used", flush=True)

    variants = ["som_sismica", "som_sismica+imp", "ens3_markov", "ens4_sismica_markov", "ens4_sismica+imp_markov",
                "ens4_sismica+imp"]
    preds = {v: np.full(len(S), np.nan) for v in variants}
    for w in np.unique(wn[ok & jifi]):
        te = ok & jifi & (wn == w)
        if te.sum() < 20:
            continue
        tr = ok & (wn != w)
        order = np.nonzero(te)[0][np.argsort(kt[te])]
        # SOM node calibration on the training wells
        ps = {}
        for name, (bmu, pos) in soms.items():
            nn = len(pos)
            cnt = np.zeros((nn, nc))
            np.add.at(cnt, (bmu[tr], np.array([ci[int(c)] for c in y[tr]])), wgt[tr])
            K = np.exp(-((pos[:, None] - pos[None]) ** 2).sum(-1) / (2 * NODE_SMOOTH ** 2))
            prob = K @ cnt + 0.5
            prob /= prob.sum(1, keepdims=True)
            ps[name] = prob[bmu[order]]
        # the 3 members of s10c
        hgb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                             min_samples_leaf=40, l2_regularization=1.0, random_state=0)
        hgb.fit(CTX[tr], y[tr].astype(int), sample_weight=wgt[tr])
        pc = np.zeros((len(order), nc))
        pc[:, [ci[c] for c in hgb.classes_]] = hgb.predict_proba(CTX[order])
        mg = gbc().fit(XG[tr], y[tr].astype(int), sample_weight=wgt[tr])
        pg = np.zeros((len(order), nc))
        pg[:, [ci[c] for c in mg.classes_]] = mg.predict_proba(XG[order])
        L = np.full((len(order), nc), 1e-12)
        zo = zone[order]
        for zz in np.unique(zo):
            ez = zo == zz
            for c in classes:
                m = tr & (zone == zz) & (y == c)
                if m.sum() < 10:
                    m = tr & (y == c)
                if m.sum() >= 10:
                    L[ez, ci[c]] = gaussian_kde(Zf[m].T, weights=wgt[m])(Zf[order][ez].T) + 1e-12
        pb = (L ** 0.5) * pc
        pb /= pb.sum(1, keepdims=True)
        pbar = np.array([wgt[tr & (y == c)].sum() for c in classes]) + 1.0
        pbar /= pbar.sum()
        P = np.ones((nc, nc))
        for _, g in S[tr].groupby("WELL"):
            g = g.sort_values("KT")
            f, k = g.FAC7.values.astype(int), g.KT.values
            for t in range(1, len(g)):
                if k[t] - k[t - 1] == 1:
                    P[ci[f[t - 1]], ci[f[t]]] += 1
        P /= P.sum(1, keepdims=True)
        seg = np.concatenate([[0], np.nonzero(np.diff(kt[order]) != 1)[0] + 1, [len(order)]])

        def markov(e):
            psi = e / pbar
            psi /= psi.sum(1, keepdims=True)
            out = np.zeros_like(psi)
            for a, b in zip(seg[:-1], seg[1:]):
                out[a:b] = forward_backward(psi[a:b], P)
            return out
        E = {"som_sismica": ps["sismica"], "som_sismica+imp": ps["sismica+imp"],
             "ens3_markov": markov((pg + pb + pc) / 3),
             "ens4_sismica_markov": markov((pg + pb + pc + ps["sismica"]) / 4),
             "ens4_sismica+imp_markov": markov((pg + pb + pc + ps["sismica+imp"]) / 4),
             "ens4_sismica+imp": (pg + pb + pc + ps["sismica+imp"]) / 4}
        for v in variants:
            preds[v][order] = classes[E[v].argmax(1)]
    res = {}
    for v, pred in preds.items():
        m = np.isfinite(pred)
        p4, y4 = C.facies7_to_4(pred[m], sw[m]), C.facies7_to_4(y[m], sw[m])
        acc4 = float((p4 == y4).mean())
        rec = {int(c): round(float((p4[y4 == c] == c).mean()), 3) for c in np.unique(y4)}
        bal = float(np.mean(list(rec.values())))
        res[v] = dict(acc4=round(acc4, 4), acc7=round(float((pred[m] == y[m]).mean()), 4), bal4=round(bal, 4), recall4=rec)
        print(f"{v:26s} FAC4 {acc4:.3f}  balanced4 {bal:.3f}  recall {rec}", flush=True)
    (C.WORK / "som_test.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
