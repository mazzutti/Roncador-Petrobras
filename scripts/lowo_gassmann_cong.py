"""Blind-well (LOWO) test: Gassmann copies of the conglomerate kept as conglomerate (keep_cong).

Why: in the wells 79 % of the conglomerate is oil-bearing (median Sw 0.31; only ~20 cells with Sw > 0.7), so the
models never see a water-wet conglomerate and below the O/A contact the only sand they know is brine sand. The
existing Gassmann augmentation (s12 gassmann_aug) relabelled the substituted conglomerate copies as brine / oil sand;
with keep_cong they stay conglomerate, so the elastic (AI, EI30) KDE of the conglomerate covers both fluids.
Copies (weight 1) enter the Bayesian KDE member of production (fluidHOA_g3.0_zp0.5) and, in the litho-split
variant *_lfs, the depth-free lithology KDE (conglomerate vs clean sand, both with both fluids).
Baseline (no copies) from work/lowo_litho_split.csv.

Result 02/12/2026: neutral (the wells have almost no water-wet conglomerate to test it on).
                        FAC4 acc  cong rec/prec  basal cong rec/prec  basal brine rec/prec
    production          0.769     0.47 / 0.36    0.52 / 0.38          0.54 / 0.42
    production + copies 0.768     0.48 / 0.37    0.53 / 0.40          0.61 / 0.46
    lfs                 0.772     0.69 / 0.40    0.87 / 0.46          0.68 / 0.53
    lfs + copies        0.774     0.69 / 0.39    0.87 / 0.45          0.57 / 0.52
Map preview (s11 FACIESGAN_GASSMANN_CONG=1, --preview 0:651:8): no effect in the SW strip (basal zone cong 0.6 %,
brine 75 %; with lfs 1.1 / 71 %). The brine there is not caused by the missing water-wet conglomerate. Not applied."""
import numpy as np
import pandas as pd

from faciesgan_export import config as C
from faciesgan_export import s12_experiments as X
from faciesgan_export.s11_facies_ensemble import OA_WELLS

S, F, SE = X.load()
names = list(C.FRAMEWORK)
z2, zb = names.index("Ksis") + 1, names.index("RO330sA_b") + 1
ZP = {z2: {13: 0.755, 7: 0.12, 9: 0.073, 10: 0.05}}
res, preds, _, _ = X.run(S, F, SE, "gc", gassmann_w=1.0, keep_cong=True, fluid_gammas=(3.0,), fluid_modes=("hoa",), contacts=X.oa_contacts(OA_WELLS),
                         return_post=True, zone_prior=ZP, zp_betas=(0.5,), litho_split=True)
y, sw, zone = S.FAC7.values, S.SW.values, S.ZONE.values
rows = []
for v in ("fluidHOA_g3.0_zp0.5", "fluidHOA_g3.0_lfs_zp0.5"):
    p = preds[v]
    m = np.isfinite(p) & np.isfinite(y)
    d = res[f"gc|{v}"]
    r = {"variante": v + "+gassmann_cong", "FAC4 acc": d["acc4"], "FAC4 bal": d["bal4"], "mediana poço": d["well_median"]}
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
tab.to_csv(C.WORK / "lowo_gassmann_cong.csv")
print("\n" + tab.T.to_string())
