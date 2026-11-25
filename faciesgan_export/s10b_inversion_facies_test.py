"""Blind-well (LOWO) test: do the inverted cubes (s10: AI, VP/VS, RHO) improve the seismic facies
classifier of s03? Same features and labels as s03 (derived labels at weight DERIVED_WEIGHT);
variants add the inverted properties at the well cell (+/- 1 sample mean). Output: WORK/inversion_facies_test.json
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from faciesgan_export import config as C
from faciesgan_export.s03_model import (DERIVED_WEIGHT, PROPS, STACKS, Trend, build_X, gbc, seismic_features,
                                        upscale_wells)

INV_PROPS = ("AI", "VPVS", "RHO")
VARIANTS = {"atual": (), "+AI": ("AI",), "+AI+VPVS": ("AI", "VPVS"), "+AI+VPVS+RHO": INV_PROPS}
if __import__("sys").argv[1:] == ["--bayes-only"]:
    VARIANTS = {}
if __import__("sys").argv[1:] == ["--balanced"]:
    VARIANTS = {"atual": (), "+AI": ("AI",)}


def main():
    ax = np.load(C.WORK / "axes.npy", allow_pickle=True).item()
    ils, xls, ts = ax["il"], ax["xl"], ax["t"]
    hs = np.load(C.WORK / "framework.npz")["horizons"]
    wells = pd.read_parquet(C.WORK / "wells.parquet")
    heads = pd.read_csv(C.WORK / "well_heads.csv")
    S = upscale_wells(wells, heads, ils, xls, ts, hs)
    cubes = {s: np.load(C.WORK / f"seis_{s}.npy", mmap_mode="r") for s in STACKS}
    inv = {p: np.load(C.WORK / f"time_INV_{p}.npy", mmap_mode="r") for p in INV_PROPS}
    scale = {s: float(np.std(cubes[s][::8, ::8, :])) for s in STACKS}
    parts, invf = [], []
    for (i, j), g in S.groupby(["I", "J"], sort=False):
        k = g.K.values + g.TIEK.values
        parts.append(seismic_features(cubes, scale, i, np.array([j]), k))
        kk = np.clip(k[:, None] + np.array([-1, 0, 1])[None], 0, len(ts) - 1)
        invf.append(np.stack([np.nanmean(np.log(np.asarray(inv[p][i, j])[kk]), 1) for p in INV_PROPS], 1))
    seis = np.concatenate(parts)
    IF = np.concatenate(invf)
    S = pd.concat([g for _, g in S.groupby(["I", "J"], sort=False)], ignore_index=True)
    jz = set(np.unique(S.ZONE[S.FAC7.notna() & S.JIFI]))
    S.loc[S.FAC7.notna() & ~S.JIFI & ~S.ZONE.isin(jz), "FAC7"] = np.nan
    zone, r, tbs = S.ZONE.values, S.R.values.astype(np.float32), S.TBS.values.astype(np.float32)
    trends = {p: Trend(S, p) for p in PROPS}
    T = np.stack([trends[p](zone, r, tbs, S.X.values, S.Y.values) for p in PROPS], 1)
    X0 = build_X(seis, zone, r, tbs, T)
    y = S.FAC7.values
    ok = np.isfinite(y)
    jifi = S.JIFI.values.astype(bool)
    wgt = np.where(jifi, 1.0, DERIVED_WEIGHT)
    wn, sw = S.WELL.values, S.SW.values
    print(f"cells: Ji-Fi {int((ok & jifi).sum())}, derived {int((ok & ~jifi).sum())}; "
          f"inversion defined in {np.isfinite(IF[ok, 0]).mean():.0%} of labelled cells", flush=True)
    jf = C.WORK / "inversion_facies_test.json"
    out = json.loads(jf.read_text()) if jf.exists() else {}
    for name, use in VARIANTS.items():
        X = np.hstack([X0] + [IF[:, [INV_PROPS.index(p)]] for p in use]) if use else X0
        pred = np.full(len(S), np.nan)
        for w in np.unique(wn[ok & jifi]):
            te = ok & jifi & (wn == w)
            tr = ok & (wn != w)
            if te.sum() < 20:
                continue
            pred[te] = gbc().fit(X[tr], y[tr].astype(int), sample_weight=wgt[tr]).predict(X[te])
        v = np.isfinite(pred)
        acc4 = float((C.facies7_to_4(pred[v], sw[v]) == C.facies7_to_4(y[v], sw[v])).mean())
        acc7 = float((pred[v] == y[v]).mean())
        p4, y4 = C.facies7_to_4(pred[v], sw[v]), C.facies7_to_4(y[v], sw[v])
        rec = {int(c): round(float((p4[y4 == c] == c).mean()), 3) for c in np.unique(y4)}
        bal = float(np.mean(list(rec.values())))
        out[name] = dict(acc4=round(acc4, 4), acc7=round(acc7, 4), bal4=round(bal, 4), recall4=rec, n_test=int(v.sum()))
        print(f"{name:14s} FAC4 {acc4:.3f}  FAC7 {acc7:.3f}  balanced4 {bal:.3f}  recall {rec}", flush=True)
    # Bayesian classification in impedance space: per zone, class-conditional densities (Gaussian KDE)
    # of the inverted properties at the training wells x class prior of the zone (same spirit as Ji-Fi)
    from scipy.stats import gaussian_kde
    for name, use in ({} if __import__("sys").argv[1:] == ["--balanced"] else
                      {"bayes_AI_VPVS": ("AI", "VPVS"), "bayes_AI_VPVS_RHO": INV_PROPS}).items():
        Z = IF[:, [INV_PROPS.index(p) for p in use]]
        pred = np.full(len(S), np.nan)
        for w in np.unique(wn[ok & jifi]):
            te = ok & jifi & (wn == w)
            if te.sum() < 20:
                continue
            tr = ok & (wn != w) & np.isfinite(Z).all(1)
            for zz in np.unique(zone[te]):
                tz, ez = tr & (zone == zz), te & (zone == zz)
                if tz.sum() < 30:
                    tz = tr
                cls = [c for c in np.unique(y[tz]) if (tz & (y == c)).sum() >= 10]
                post = []
                for c in cls:
                    m = tz & (y == c)
                    kde = gaussian_kde(Z[m].T, weights=wgt[m])
                    post.append(kde(Z[ez].T) * wgt[m].sum())
                pred[ez] = np.array(cls)[np.argmax(post, 0)]
        v = np.isfinite(pred)
        acc4 = float((C.facies7_to_4(pred[v], sw[v]) == C.facies7_to_4(y[v], sw[v])).mean())
        acc7 = float((pred[v] == y[v]).mean())
        p4, y4 = C.facies7_to_4(pred[v], sw[v]), C.facies7_to_4(y[v], sw[v])
        rec = {int(c): round(float((p4[y4 == c] == c).mean()), 3) for c in np.unique(y4)}
        bal = float(np.mean(list(rec.values())))
        out[name] = dict(acc4=round(acc4, 4), acc7=round(acc7, 4), bal4=round(bal, 4), recall4=rec, n_test=int(v.sum()))
        print(f"{name:14s} FAC4 {acc4:.3f}  FAC7 {acc7:.3f}  balanced4 {bal:.3f}  recall {rec}", flush=True)
    (C.WORK / "inversion_facies_test.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
