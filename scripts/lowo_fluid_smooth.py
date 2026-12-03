"""Blind-well (LOWO) test: smooth lateral fluid model with the O/A contacts.

Why: the brine proportion maps (stochastic realisations, Ji-Fi format p. 44) show straight, axis-parallel edges
(e.g. X ~ 418.8 km / Y ~ 7568.5 km in the SW, X ~ 421.5 km in the NE): cuts of the fluid trees on X, Y, TVDSS
(HistGradientBoosting) that re-weight brine vs oil / gas. Variants (all + O/A contacts where near, gamma 3, RO200
zone prior beta 0.5):
    fluidHOA     production: bare trees
    fluidJHOA    trees averaged over 9 positions shifted up to 0.4 km
    fluidJ2HOA   the same up to 1.0 km
    fluidIHOA    Gaussian-kernel interpolation of the wells' HC fraction (1.5 km lateral, 40 m TVDSS) instead of trees

Result 03/12/2026 (zp0.5):
                FAC4 acc  well median  brine rec/prec  basal brine rec/prec
    fluidHOA    0.769     0.836        0.49 / 0.44     0.54 / 0.42
    fluidJHOA   0.769     0.836        0.49 / 0.44     0.54 / 0.42
    fluidJ2HOA  0.767     0.836        0.50 / 0.43     0.68 / 0.46
    fluidIHOA   0.763     0.805        0.43 / 0.37     0.50 / 0.35
Map preview of J2HOA (s11 FACIESGAN_FLUID_SMOOTH=jit2, --preview 0:651:8): maps unchanged, edges in place. The
edges are not tree cuts: across them the basal-zone TVDSS jumps (section 584, X 418.9 km: 3200 -> 3080 m in
~300 m, a fault / steep flank) through the O/A contact (RO_033, 3167 m), so the brine / oil boundary follows the
structure. Not applied."""
import numpy as np
import pandas as pd

from faciesgan_export import config as C
from faciesgan_export import s12_experiments as X
from faciesgan_export.s11_facies_ensemble import OA_WELLS

S, F, SE = X.load()
names = list(C.FRAMEWORK)
z2, zb = names.index("Ksis") + 1, names.index("RO330sA_b") + 1
ZP = {z2: {13: 0.755, 7: 0.12, 9: 0.073, 10: 0.05}}
MODES = ("hoa", "jhoa", "j2hoa", "ihoa")
res, preds, _, _ = X.run(S, F, SE, "fs", fluid_gammas=(3.0,), fluid_modes=MODES, contacts=X.oa_contacts(OA_WELLS),
                         return_post=True, zone_prior=ZP, zp_betas=(0.5,))
y, sw, zone, wn = S.FAC7.values, S.SW.values, S.ZONE.values, S.WELL.values
pre = {"hoa": "fluidHOA", "jhoa": "fluidJHOA", "j2hoa": "fluidJ2HOA", "ihoa": "fluidIHOA"}
rows = []
for md in MODES:
    v = f"{pre[md]}_g3.0_zp0.5"
    p = preds[v]
    m = np.isfinite(p) & np.isfinite(y)
    d = res[f"fs|{v}"]
    r = {"variante": v, "FAC4 acc": d["acc4"], "FAC4 bal": d["bal4"], "mediana poço": d["well_median"]}
    for zn, zm in (("todas", m), ("basal", m & (zone == zb))):
        for c, nm in ((2, "cong"), (8, "brine"), (9, "óleo")):
            t, q = y[zm] == c, p[zm] == c
            r[f"{nm} {zn} real/prev"] = f"{int(t.sum())}/{int(q.sum())}"
            r[f"{nm} {zn} recall"] = round(float((t & q).sum() / max(t.sum(), 1)), 3)
            r[f"{nm} {zn} precisão"] = round(float((t & q).sum() / max(q.sum(), 1)), 3)
    k2 = m & (zone == z2)
    y4, p4 = C.facies7_to_4(y[k2], sw[k2]), C.facies7_to_4(p[k2], sw[k2])
    r["RO200 HC recall"] = round(float((p4[y4 == 3] == 3).mean()), 3) if (y4 == 3).any() else None
    rows.append(r)
tab = pd.DataFrame(rows).set_index("variante")
tab.to_csv(C.WORK / "lowo_fluid_smooth.csv")
print("\n" + tab.T.to_string())
