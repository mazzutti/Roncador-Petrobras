"""Blind-well (LOWO) test of how the log-derived facies labels should enter the seismic facies classifier.

Same features as s03 (seismic windows + zone + r + TBS + property trends). Test wells: Ji-Fi wells only
(blind accuracy on interpreted facies, 4 classes). Variants differ only in the derived training labels:
weight and minimum classifier confidence (FAC7_PROB from s01). Output: WORK/facies_ablation.json
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from faciesgan_export import config as C
from faciesgan_export.s03_model import (PROPS, STACKS, Trend, build_X, gbc, seismic_features,
                                        upscale_wells)

VARIANTS = {                      # name: (min confidence, weight) for derived labels; None = not used
    "so_JiFi": None,
    "derivadas_peso1": (0.0, 1.0),
    "derivadas_peso0.5": (0.0, 0.5),
    "derivadas_p>=0.6": (0.6, 1.0),
    "derivadas_p>=0.7": (0.7, 1.0),
    "derivadas_p>=0.8": (0.8, 1.0),
    "derivadas_p>=0.7_peso0.5": (0.7, 0.5),
}


def main():
    ax = np.load(C.WORK / "axes.npy", allow_pickle=True).item()
    ils, xls, ts = ax["il"], ax["xl"], ax["t"]
    hs = np.load(C.WORK / "framework.npz")["horizons"]
    wells = pd.read_parquet(C.WORK / "wells.parquet")
    heads = pd.read_csv(C.WORK / "well_heads.csv")
    S = upscale_wells(wells, heads, ils, xls, ts, hs)
    cubes = {s: np.load(C.WORK / f"seis_{s}.npy", mmap_mode="r") for s in STACKS}
    scale = {s: float(np.std(cubes[s][::8, ::8, :])) for s in STACKS}
    seis = np.concatenate([seismic_features(cubes, scale, i, np.array([j]), g.K.values + g.TIEK.values)
                           for (i, j), g in S.groupby(["I", "J"], sort=False)])
    S = pd.concat([g for _, g in S.groupby(["I", "J"], sort=False)], ignore_index=True)
    jz = set(np.unique(S.ZONE[S.FAC7.notna() & S.JIFI]))
    S.loc[S.FAC7.notna() & ~S.JIFI & ~S.ZONE.isin(jz), "FAC7"] = np.nan
    zone, r, tbs = S.ZONE.values, S.R.values.astype(np.float32), S.TBS.values.astype(np.float32)
    trends = {p: Trend(S, p) for p in PROPS}
    T = np.stack([trends[p](zone, r, tbs, S.X.values, S.Y.values) for p in PROPS], 1)
    X = build_X(seis, zone, r, tbs, T)
    y = S.FAC7.values
    ok = np.isfinite(y)
    jifi = S.JIFI.values.astype(bool)
    prob = S.PROB.values.astype(float)
    wn = S.WELL.values
    sw = S.SW.values
    print(f"cells: Ji-Fi {int((ok & jifi).sum())}, derived {int((ok & ~jifi).sum())}", flush=True)

    out = {}
    for name, spec in VARIANTS.items():
        wgt = np.where(jifi, 1.0, 0.0)
        if spec is not None:
            pmin, w_d = spec
            wgt = np.where(~jifi & (prob >= pmin), w_d, wgt)
        use = ok & (wgt > 0)
        pred = np.full(len(S), np.nan)
        for w in np.unique(wn[ok & jifi]):
            te = ok & jifi & (wn == w)
            tr = use & (wn != w)
            if te.sum() < 20:
                continue
            m = gbc().fit(X[tr], y[tr].astype(int), sample_weight=wgt[tr])
            pred[te] = m.predict(X[te])
        v = np.isfinite(pred)
        acc4 = float((C.facies7_to_4(pred[v], sw[v]) == C.facies7_to_4(y[v], sw[v])).mean())
        acc7 = float((pred[v] == y[v]).mean())
        out[name] = dict(acc4=round(acc4, 4), acc7=round(acc7, 4), n_derived=int((use & ~jifi).sum()), n_test=int(v.sum()))
        print(f"{name:26s} FAC4 {acc4:.3f}  FAC7 {acc7:.3f}  derived cells used {out[name]['n_derived']}", flush=True)
    (C.WORK / "facies_ablation.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
