"""Blind-well (LOWO) test: compaction trend of the inverted elastics removed before the KDE members (elastic_detrend).

Why: the SW strip of the Ji-Fi conglomerate map (official presentation p. 42) is ~220 m deeper than the wells in
the basal zone (TVDSS median 3334 vs 3113 m). (AI, EI30) rise with depth by compaction; the KDE clouds are learnt
at the wells' depth. Here ONE slope of log AI / log EI30 vs TVDSS shared by all classes (pooled within-class
regression on the training wells of each fold: +0.025 / +0.016 per 100 m on all wells) is removed from wells and
cube before every KDE (production Bayesian member and the depth-free lithology KDE of *_lf / *_lfs).
Caveat seen before running: the conglomerate is the stiffest sand (log AI 0.116 above brine sand), so the
correction lowers the deep AI away from the conglomerate cloud.
Baseline (no detrend) from work/lowo_litho_split.csv.

Result 03/12/2026 (all with zp0.5):
                     FAC4 acc  cong rec/prec  basal cong rec/prec  basal brine rec  RO200 HC recall
    production       0.769     0.47 / 0.36    0.52 / 0.38          0.54             0.39
    production + dt  0.768     0.46 / 0.36    0.50 / 0.38          0.57             0.08
    lfs              0.772     0.69 / 0.40    0.87 / 0.46          0.68             0.39
    lfs + dt         0.772     0.69 / 0.39    0.87 / 0.45          0.57             0.08
Map preview (s11 FACIESGAN_ELASTIC_DETREND=1, --preview 0:651:8), basal zone, SW strip: conglomerate fraction
0.6 -> 0.5 % (lfs 1.2 -> 0.9 %), mean P conglomerate lfs 0.066 -> 0.035, brine 76 -> 79 %. As expected from the
stiff conglomerate the correction moves the deep SW away from it; RO200 loses its HC. Not applied."""
import numpy as np
import pandas as pd

from faciesgan_export import config as C
from faciesgan_export import s12_experiments as X
from faciesgan_export.s11_facies_ensemble import OA_WELLS

S, F, SE = X.load()
names = list(C.FRAMEWORK)
z2, zb = names.index("Ksis") + 1, names.index("RO330sA_b") + 1
ZP = {z2: {13: 0.755, 7: 0.12, 9: 0.073, 10: 0.05}}
res, preds, _, _ = X.run(S, F, SE, "ed", fluid_gammas=(3.0,), fluid_modes=("hoa",), contacts=X.oa_contacts(OA_WELLS),
                         return_post=True, zone_prior=ZP, zp_betas=(0.5,), litho_split=True, elastic_detrend=True)
y, sw, zone = S.FAC7.values, S.SW.values, S.ZONE.values
rows = []
for v in ("fluidHOA_g3.0_zp0.5", "fluidHOA_g3.0_lf_zp0.5", "fluidHOA_g3.0_lfs_zp0.5"):
    p = preds[v]
    m = np.isfinite(p) & np.isfinite(y)
    d = res[f"ed|{v}"]
    r = {"variante": v + "+detrend", "FAC4 acc": d["acc4"], "FAC4 bal": d["bal4"], "mediana poço": d["well_median"]}
    for zn, zm in (("todas", m), ("basal", m & (zone == zb))):
        for c, nm in ((2, "cong"), (8, "brine"), (9, "óleo")):
            t, q = y[zm] == c, p[zm] == c
            r[f"{nm} {zn} real/prev"] = f"{int(t.sum())}/{int(q.sum())}"
            r[f"{nm} {zn} recall"] = round(float((t & q).sum() / max(t.sum(), 1)), 3)
            r[f"{nm} {zn} precisão"] = round(float((t & q).sum() / max(q.sum(), 1)), 3)
    k = m & (zone == zb) & np.isin(y, (2, 8, 9, 10))
    r["basal: areia certa como areia"] = round(float(np.isin(p[k], (2, 8, 9, 10)).mean()), 3)
    k2 = m & (zone == z2)
    y4, p4 = C.facies7_to_4(y[k2], sw[k2]), C.facies7_to_4(p[k2], sw[k2])
    r["RO200 HC recall"] = round(float((p4[y4 == 3] == 3).mean()), 3) if (y4 == 3).any() else None
    rows.append(r)
base = pd.read_csv(C.WORK / "lowo_litho_split.csv").set_index("variante")
tab = pd.concat([base, pd.DataFrame(rows).set_index("variante")])
tab.to_csv(C.WORK / "lowo_elastic_detrend.csv")
print("\n" + tab.T.to_string())
