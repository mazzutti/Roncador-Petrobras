"""Improved Kohonen SOM variants for seismic facies - blind-well (LOWO) test (see s10e for the basic SOM).

Attributes (standardised):
    sis   s03 seismic window features
    imp   inverted AI, EI30, VP/VS
    rel   relative impedances: inverted minus the low-frequency model (removes compaction trends)
    ctx   zone one-hot and relative position in the zone
Variants (per blind well everything supervised uses the training wells only):
    fisher : attributes weighted by their Fisher ratio (between-class / within-class variance)
    skn    : supervised Kohonen - one-hot facies of the training cells appended (weight LAMBDA) while
             training; best matching unit found on the attributes only
    grids 8x8 and 12x12; node probabilities smoothed over neighbours
Best SOM variants are also tested as 4th member of the 3-member ensemble + Markov.
Output: WORK/som_improved_test.json
"""

from __future__ import annotations

import json

import numpy as np
from scipy.stats import gaussian_kde
from sklearn.ensemble import HistGradientBoostingClassifier

from faciesgan_export import config as C
from faciesgan_export.s03_model import DERIVED_WEIGHT, NZONE, PROPS, Trend, build_X, gbc
from faciesgan_export.s10c_bayes_facies import INV_PROPS, ei_log, forward_backward, load
from faciesgan_export.s10e_som_test import bmu_of, train_som

LAMBDA = 3.0                # weight of the facies one-hot block in the supervised SOM
NODE_SMOOTH = 1.0


def lfm_at_cells(S):
    """Low-frequency model (log) at the well cells, from the inversion LFM resampled like time_INV_*."""
    ax = np.load(C.WORK / "axes.npy", allow_pickle=True).item()
    ts = ax["t"]
    out = []
    lfm = {"AI": np.load(C.WORK / "time_VP.npy", mmap_mode="r"), "RHO": np.load(C.WORK / "time_RHO.npy", mmap_mode="r"),
           "VS": np.load(C.WORK / "time_VS.npy", mmap_mode="r")}
    from scipy import ndimage
    for (i, j), g in S.groupby(["I", "J"], sort=False):
        k = np.clip(g.KT.values, 0, len(ts) - 1)
        vp = ndimage.gaussian_filter1d(np.asarray(lfm["AI"][i, j], float), 30.0 / C.DT)
        rho = ndimage.gaussian_filter1d(np.asarray(lfm["RHO"][i, j], float), 30.0 / C.DT)
        vs = ndimage.gaussian_filter1d(np.clip(np.asarray(lfm["VS"][i, j], float), 0.05, None), 30.0 / C.DT)
        out.append(np.stack([np.log(vp * rho)[k], np.log(vp / vs)[k], np.log(rho)[k]], 1))
    return np.concatenate(out)


def fisher(A, y, w):
    mu = np.average(A, axis=0, weights=w)
    sb = np.zeros(A.shape[1])
    sw_ = np.zeros(A.shape[1])
    for c in np.unique(y):
        m = y == c
        mc = np.average(A[m], axis=0, weights=w[m])
        sb += w[m].sum() * (mc - mu) ** 2
        sw_ += (w[m][:, None] * (A[m] - mc) ** 2).sum(0)
    return sb / sw_.clip(1e-12)


def node_probs(bmu_tr, ytr_idx, wtr, pos, nc):
    cnt = np.zeros((len(pos), nc))
    np.add.at(cnt, (bmu_tr, ytr_idx), wtr)
    K = np.exp(-((pos[:, None] - pos[None]) ** 2).sum(-1) / (2 * NODE_SMOOTH ** 2))
    p = K @ cnt + 0.5
    return p / p.sum(1, keepdims=True)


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
    yi = np.array([ci[int(c)] if np.isfinite(c) else -1 for c in y])

    def std(A):
        A = np.asarray(A, float).copy()
        bad = ~np.isfinite(A)
        if bad.any():                                    # e.g. log(0) in the water column -> column median
            med = np.nanmedian(np.where(bad, np.nan, A)[ok], 0)
            A[bad] = np.take(med, np.nonzero(bad)[1])
        return (A - A[ok].mean(0)) / A[ok].std(0).clip(1e-9)
    LF = lfm_at_cells(S)
    REL = np.stack([F[:, 0] - LF[:, 0], F[:, 1] - LF[:, 1], F[:, 2] - LF[:, 2]], 1)
    blocks = {"sis": std(SE), "imp": std(np.stack([F[:, 0], ei, F[:, 1]], 1)), "rel": std(REL),
              "ctx": std(np.hstack([np.eye(NZONE)[zone], r[:, None]]))}
    attr_sets = {"sis+imp": ["sis", "imp"], "rel+ctx": ["rel", "ctx"], "sis+rel+ctx": ["sis", "rel", "ctx"],
                 "sis+imp+rel+ctx": ["sis", "imp", "rel", "ctx"]}
    # (attribute set, mode, grid)
    variants = [(a, m, g) for a in attr_sets for m in ("fisher", "skn", "fisher+skn") for g in ((8, 8), (12, 12))]
    preds = {v: np.full(len(S), np.nan) for v in variants}
    ens = {}
    print(f"{len(variants)} SOM variants", flush=True)
    for w in np.unique(wn[ok & jifi]):
        te = ok & jifi & (wn == w)
        if te.sum() < 20:
            continue
        tr = ok & (wn != w)
        order = np.nonzero(te)[0][np.argsort(kt[te])]
        som_p = {}
        for v in variants:
            aset, mode, grid = v
            A = np.hstack([blocks[b] for b in attr_sets[aset]])
            if "fisher" in mode:
                fw = fisher(A[tr], yi[tr], wgt[tr])
                A = A * np.sqrt(fw / fw.mean())[None]
            if "skn" in mode:
                Y = np.eye(nc)[yi[tr]] * LAMBDA * np.sqrt(A.shape[1] / nc)
                Wf, pos = train_som(np.hstack([A[tr], Y]), grid=grid)
                Wx = Wf[:, :A.shape[1]]
            else:
                Wx, pos = train_som(A[ok], grid=grid)        # unsupervised: all cells, labels unused
            p = node_probs(bmu_of(A[tr], Wx), yi[tr], wgt[tr], pos, nc)
            som_p[v] = p[bmu_of(A[order], Wx)]
            preds[v][order] = classes[som_p[v].argmax(1)]
        # ensemble members (s10c configuration) for the 4th-member test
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
        ens[w] = dict(order=order, pg=pg, pb=pb, pc=pc, pbar=pbar, P=P, seg=seg, som=som_p)
        print(f"  {w} done", flush=True)

    def summary(pred):
        m = np.isfinite(pred)
        p4, y4 = C.facies7_to_4(pred[m], sw[m]), C.facies7_to_4(y[m], sw[m])
        rec = {int(c): round(float((p4[y4 == c] == c).mean()), 3) for c in np.unique(y4)}
        return float((p4 == y4).mean()), float(np.mean(list(rec.values()))), rec

    res = {}
    for v in variants:
        acc, bal, rec = summary(preds[v])
        name = f"som|{v[0]}|{v[1]}|{v[2][0]}x{v[2][1]}"
        res[name] = dict(acc4=round(acc, 4), bal4=round(bal, 4), recall4=rec)
    best = sorted(variants, key=lambda v: -(res[f"som|{v[0]}|{v[1]}|{v[2][0]}x{v[2][1]}"]["acc4"]
                                           + res[f"som|{v[0]}|{v[1]}|{v[2][0]}x{v[2][1]}"]["bal4"]))
    for v in best:
        n = f"som|{v[0]}|{v[1]}|{v[2][0]}x{v[2][1]}"
        print(f"{n:36s} FAC4 {res[n]['acc4']:.3f}  balanced4 {res[n]['bal4']:.3f}  recall {res[n]['recall4']}")

    def markov(c, e):
        psi = e / c["pbar"]
        psi /= psi.sum(1, keepdims=True)
        out = np.zeros_like(psi)
        for a, b in zip(c["seg"][:-1], c["seg"][1:]):
            out[a:b] = forward_backward(psi[a:b], c["P"])
        return out
    for tag, v in [("ens3_markov", None)] + [(f"ens4_markov+{v[0]}|{v[1]}|{v[2][0]}x{v[2][1]}", v) for v in best[:3]]:
        pred = np.full(len(S), np.nan)
        for w, c in ens.items():
            e = (c["pg"] + c["pb"] + c["pc"] + (c["som"][v] if v else 0)) / (4 if v else 3)
            pred[c["order"]] = classes[markov(c, e).argmax(1)]
        acc, bal, rec = summary(pred)
        res[tag] = dict(acc4=round(acc, 4), bal4=round(bal, 4), recall4=rec)
        print(f"{tag:36s} FAC4 {acc:.3f}  balanced4 {bal:.3f}  recall {rec}")
    (C.WORK / "som_improved_test.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
