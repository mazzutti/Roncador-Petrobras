"""Tuning of the 3-member ensemble + vertical Markov chain (blind wells, LOWO) with a nested estimate.

Members per blind well (all trained without that well):
    pg  s03 seismic classifier probabilities
    pb  Bayesian posterior  p(AI, EI30 | f, zone)^alpha * prior(f | context)
    pc  context-only prior  p(f | zone, relative position, time below seabed, trends)
ensemble  e = (wg pg + wb pb + wc pc) / (wg + wb + wc)
Markov    forward-backward with local evidence e / p(f) and transitions P^beta (row-normalised;
          beta < 1 weakens the vertical smoothing), P global or per zone (shrunk to the global one).
Grid over alpha, member weights, beta, P type. Score = FAC4 accuracy + balanced FAC4 accuracy.
Nested estimate: for each blind well the configuration is chosen on the other wells only.
Output: WORK/ensemble_tuning.json
"""

from __future__ import annotations

import itertools
import json

import numpy as np
from scipy.stats import gaussian_kde
from sklearn.ensemble import HistGradientBoostingClassifier

from faciesgan_export import config as C
from faciesgan_export.s03_model import DERIVED_WEIGHT, NZONE, PROPS, Trend, build_X, gbc
from faciesgan_export.s10c_bayes_facies import ei_log, forward_backward, load

ALPHAS = (0.3, 0.5, 0.75)
WEIGHTS = ((1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 0.5), (1, 1, 2), (2, 2, 1))
BETAS = (0.0, 0.5, 0.75, 1.0)
PTYPES = ("global", "zona")
ZONE_SHRINK = 20.0          # pseudo-counts of the global matrix added to each zone matrix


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
    Zf = np.stack([F[:, 0], ei_log(F, float(np.exp(np.nanmedian(F[ok, 1]))))], 1)
    classes = np.unique(y[ok]).astype(int)
    ci = {c: n for n, c in enumerate(classes)}
    nc = len(classes)

    comp = {}
    for w in np.unique(wn[ok & jifi]):
        te = ok & jifi & (wn == w)
        if te.sum() < 20:
            continue
        tr = ok & (wn != w)
        order = np.nonzero(te)[0][np.argsort(kt[te])]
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
        pbar = np.array([wgt[tr & (y == c)].sum() for c in classes]) + 1.0
        pbar /= pbar.sum()
        Pg = np.ones((nc, nc))
        Pz = {z: np.zeros((nc, nc)) for z in range(NZONE)}
        for _, g in S[tr].groupby("WELL"):
            g = g.sort_values("KT")
            f, k, zz = g.FAC7.values.astype(int), g.KT.values, g.ZONE.values
            for t in range(1, len(g)):
                if k[t] - k[t - 1] == 1:
                    Pg[ci[f[t - 1]], ci[f[t]]] += 1
                    Pz[zz[t]][ci[f[t - 1]], ci[f[t]]] += 1
        Pg /= Pg.sum(1, keepdims=True)
        Pz = {z: (M + ZONE_SHRINK * Pg) / (M + ZONE_SHRINK * Pg).sum(1, keepdims=True) for z, M in Pz.items()}
        seg = np.concatenate([[0], np.nonzero(np.diff(kt[order]) != 1)[0] + 1, [len(order)]])
        comp[w] = dict(order=order, pc=pc, pg=pg, L=L, pbar=pbar, Pg=Pg, Pz=Pz, zo=zo, seg=seg)
        print(f"components {w}: {len(order)} cells", flush=True)

    def fb_zone(psi, zo, Pz, beta):
        """forward-backward with the transition matrix of the zone of the arriving cell."""
        n = len(psi)
        Ps = {z: (M ** beta) / (M ** beta).sum(1, keepdims=True) for z, M in Pz.items()}
        a = np.zeros_like(psi)
        b = np.ones_like(psi)
        a[0] = psi[0] / psi[0].sum()
        for t in range(1, n):
            a[t] = psi[t] * (a[t - 1] @ Ps[zo[t]])
            a[t] /= a[t].sum()
        for t in range(n - 2, -1, -1):
            b[t] = Ps[zo[t + 1]] @ (psi[t + 1] * b[t + 1])
            b[t] /= b[t].sum()
        p = a * b
        return p / p.sum(1, keepdims=True)

    configs = [c for c in itertools.product(ALPHAS, WEIGHTS, BETAS, PTYPES) if not (c[2] == 0 and c[3] == "zona")]
    print(f"{len(configs)} configurations", flush=True)
    # per configuration and well: predicted 4-class labels on the blind cells
    y4 = {w: C.facies7_to_4(y[c["order"]], sw[c["order"]]) for w, c in comp.items()}
    P4 = {}
    for cfg in configs:
        alpha, (wg, wb, wc), beta, ptype = cfg
        P4[cfg] = {}
        for w, c in comp.items():
            pb = (c["L"] ** alpha) * c["pc"]
            pb /= pb.sum(1, keepdims=True)
            e = (wg * c["pg"] + wb * pb + wc * c["pc"]) / (wg + wb + wc)
            if beta > 0:
                psi = e / c["pbar"]
                psi /= psi.sum(1, keepdims=True)
                out = np.zeros_like(psi)
                for a, b in zip(c["seg"][:-1], c["seg"][1:]):
                    if ptype == "global":
                        M = c["Pg"] ** beta
                        out[a:b] = forward_backward(psi[a:b], M / M.sum(1, keepdims=True))
                    else:
                        out[a:b] = fb_zone(psi[a:b], c["zo"][a:b], c["Pz"], beta)
                e = out
            o = c["order"]
            P4[cfg][w] = C.facies7_to_4(classes[e.argmax(1)].astype(float), sw[o])

    def score(cfg, wells_):
        p = np.concatenate([P4[cfg][w] for w in wells_])
        t = np.concatenate([y4[w] for w in wells_])
        acc = float((p == t).mean())
        rec = {int(k): float((p[t == k] == k).mean()) for k in np.unique(t)}
        return acc, float(np.mean(list(rec.values()))), rec

    allw = list(comp)
    table = []
    for cfg in configs:
        acc, bal, rec = score(cfg, allw)
        table.append(dict(alpha=cfg[0], weights=list(cfg[1]), beta=cfg[2], P=cfg[3], acc4=round(acc, 4),
                          bal4=round(bal, 4), recall4={k: round(v, 3) for k, v in rec.items()}))
    table.sort(key=lambda d: -(d["acc4"] + d["bal4"]))
    print("\nbest 12 (acc4 + balanced4):")
    for d in table[:12]:
        print(f"  alpha {d['alpha']:<4} w(gbc,bayes,ctx) {str(d['weights']):12s} beta {d['beta']:<4} P {d['P']:6s} "
              f"FAC4 {d['acc4']:.3f} bal {d['bal4']:.3f} recall {d['recall4']}")
    ref = [d for d in table if d["alpha"] == 0.5 and d["weights"] == [1, 1, 1] and d["beta"] == 1.0
           and d["P"] == "global"][0]
    print(f"current (alpha 0.5, 1/1/1, beta 1, global): FAC4 {ref['acc4']:.3f} bal {ref['bal4']:.3f}")

    # nested: configuration chosen without the blind well
    pn, tn, chosen = [], [], {}
    for w in allw:
        others = [x for x in allw if x != w]
        best = max(configs, key=lambda cfg: sum(score(cfg, others)[:2]))
        chosen[w] = best
        pn.append(P4[best][w])
        tn.append(y4[w])
    pn, tn = np.concatenate(pn), np.concatenate(tn)
    acc = float((pn == tn).mean())
    rec = {int(k): round(float((pn[tn == k] == k).mean()), 3) for k in np.unique(tn)}
    bal = float(np.mean(list(rec.values())))
    print(f"nested estimate (tuning without the blind well): FAC4 {acc:.3f} bal {bal:.3f} recall {rec}")
    from collections import Counter
    print("configurations chosen in the nested loop:", Counter(map(str, chosen.values())).most_common(3))
    (C.WORK / "ensemble_tuning.json").write_text(json.dumps(dict(table=table, current=ref,
                                                                nested=dict(acc4=acc, bal4=bal, recall4=rec)), indent=1))


if __name__ == "__main__":
    main()
