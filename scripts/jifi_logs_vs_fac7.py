"""Ji-Fi facies logs (seismic Ji-Fi cubes sampled at the wells, 1D well QC, log-based Bayesian classification) vs FAC7
(Facies_petrofisica9), per zone. In-sample for Ji-Fi (its trends and proportions were fitted on these wells).
Result 04/12/2026 (log samples, 15-16 wells with Ji-Fi cube logs, 10 in the basal zone; 816 conglomerate / 532 brine):
                        basal zone: cong rec/prec   brine rec/prec   cong-vs-brine samples right
    Ji_Fi06_IL5_XL5_Z4ms            0.16 / 0.31       0.01 / 0.18      10 %
    Ji_Fi07_07                      0.45 / 0.39       0.03 / 0.12      28 %
    Ji_Fi18_18                      0.48 / 0.40       0.11 / 0.18      33 %
    BayesianClassification3         0.19 / 0.33       0.00 / 0.00      13 %
    (our production, blind LOWO at 4 ms cells: cong 0.53 / 0.41, brine 0.57 / 0.42)
No Ji-Fi code isolates brine sand: the samples Ji-Fi calls conglomerate (code 2) are ~1/3 conglomerate, 1/4 brine,
1/4 LNR; real brine falls mostly in Ji-Fi's oil code (9) or its conglomerate code. The Ji-Fi code -> FAC7 mapping is
only certain for 2 / 9 / 12 / 13 (codes 3-6, 10, 11 also occur); the row compositions do not depend on it."""
import glob, sys
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
from faciesgan_export import config as C, readers as R
from faciesgan_export import s12_experiments as X

W = pd.read_parquet(C.WORK / "wells.parquet")
W = W[W.FAC7_SRC == "jifi"]
ax = np.load(C.WORK / "axes.npy", allow_pickle=True).item(); ts = np.asarray(ax["t"], float)
S, _, _ = X.load()
zmap = {(w, k): z for w, k, z in zip(S.WELL.values, S.KT.values, S.ZONE.values)}
names = list(C.FRAMEWORK); z2, zb = names.index("Ksis") + 1, names.index("RO330sA_b") + 1
CURV = ["Facies_petrofisica9", "Facies_Ji_Fi06_IL5_XL5_Z4ms", "Facies_Ji_Fi07_07", "Facies_Ji_Fi10_10", "Facies_Ji_Fi12_12",
        "Facies_Ji_Fi15_15", "Facies_Ji_Fi18_18", "Facies_Ji_Fi_WellQC", "Facies_BayesianClassification",
        "Facies_BayesianClassification2", "Facies_BayesianClassification3", "Facies_BayesianClassificationFinal"]
rows, seen = [], set()
for f in sorted(glob.glob(str(R.ROOT / "wells_jifi" / "*.las"))):
    h = R.las_header(f); k = R.well_key(h.name)
    if k in seen: continue
    seen.add(k)
    d = R.read_las(f, CURV)
    w = W[W.WELL.map(R.well_key) == k]
    if w.empty: continue
    d = d.reset_index(); md = d.columns[0]
    d = pd.merge_asof(d.sort_values(md), w[["MD", "TWT", "WELL"]].sort_values("MD"), left_on=md, right_on="MD",
                      direction="nearest", tolerance=0.3)
    d = d[d.TWT.notna()]
    kt = np.rint((d.TWT.values - ts[0]) / C.DT).astype(int)
    d["ZONE"] = [zmap.get((wn, kk), np.nan) for wn, kk in zip(d.WELL.values, kt)]
    rows.append(d)
D = pd.concat(rows, ignore_index=True)
D = D[D.Facies_petrofisica9.notna()]
y = D.Facies_petrofisica9.round().values
print("samples with FAC7:", len(D), " wells:", D.WELL.nunique())
out = []
for c in CURV[1:]:
    if c not in D: continue
    p = D[c].round().values
    for zn, zm in (("Ksis→Macae", D.ZONE.notna() & (D.ZONE > 0)), ("zona basal", D.ZONE == zb)):
        m = (zm & np.isfinite(p)).values
        if m.sum() < 50: continue
        r = {"curva": c.replace("Facies_", ""), "zona": zn, "poços": D.WELL[m].nunique(), "amostras": int(m.sum()),
             "acerto FAC7": round(float((p[m] == y[m]).mean()), 3)}
        for cl, nm in ((2, "cong"), (8, "brine"), (9, "óleo")):
            t, q = y[m] == cl, p[m] == cl
            r[f"{nm} rec/prec"] = f"{(t & q).sum() / max(t.sum(), 1):.2f}/{(t & q).sum() / max(q.sum(), 1):.2f}"
        t = np.isin(y[m], (2, 8)); 
        cb = m.copy(); cb[m] = t
        r["cong×brine (só areias cong/brine): acerto"] = round(float((p[cb] == y[cb]).mean()), 3) if cb.sum() else None
        r["n cong/brine reais"] = f"{int((y[m] == 2).sum())}/{int((y[m] == 8).sum())}"
        out.append(r)
T = pd.DataFrame(out)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print(T.to_string(index=False))
T.to_csv(C.WORK / "cong" / "jifi_vs_fac7.csv", index=False)
# confusion conglomerate/brine for the cube log in basal zone
for c in ("Facies_Ji_Fi06_IL5_XL5_Z4ms", "Facies_Ji_Fi18_18", "Facies_Ji_Fi_WellQC", "Facies_BayesianClassification3"):
    m = (D.ZONE == zb).values & np.isfinite(D[c].values) & np.isin(y, (2, 8))
    if m.sum():
        print("\n", c, "zona basal, linhas = FAC7 real, colunas = previsto")
        print(pd.crosstab(pd.Series(y[m], name="real"), pd.Series(D[c].round().values[m], name="prev")))
