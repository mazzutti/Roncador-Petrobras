"""Blind-well (LOWO) test: lithology / fluid split (s12 litho_split).

Why: in the SW strip of the Ji-Fi conglomerate map (official presentation p. 42) our model puts brine sand
(76 % of the basal zone) and ~no conglomerate, although the inverted AI / EI30 there are ambiguous (elastic KDE
alone: conglomerate 0.43, brine 0.30; cong / brine likelihood ratio 1.13) and the strip is 150-500 ms deeper than
the wells. In the wells brine sits deeper than conglomerate (below the O/A contact), so the members with absolute
depth (time below seabed) and the zone / lateral trends learn "deep = brine" and extrapolate it as LITHOLOGY.
Variant *_lf: lithology (conglomerate / clean sand / shaly / non-reservoir) from the three members without depth
or trends, then the clean-sand mass split into brine / oil / gas by the production posterior (fluid trees +
O/A contacts, gamma 3). Compared with production (fluidHOA_g3.0_zp0.5, RO200 zone prior beta 0.5).
Variant *_lfs: only the conglomerate share of the sand from the depth-free lithology.

Result 02/12/2026 (all with zp0.5):
                  FAC4 acc  well median  cong rec/prec  basal cong rec/prec  basal brine rec/prec  basal oil rec
    production    0.769     0.836        0.47 / 0.36    0.52 / 0.38          0.54 / 0.42           0.35
    lf            0.726     0.753        0.60 / 0.38    0.85 / 0.45          0.64 / 0.47           0.15
    lfs           0.772     0.836        0.69 / 0.40    0.87 / 0.46          0.68 / 0.53           0.15
Map preview (s11 FACIESGAN_LITHO_SPLIT=sand --preview 0:651:4): the SW strip stays brine (basal zone cong 0.6 ->
1.1 %, brine 76 -> 71 %); the extra conglomerate goes to the central body, replacing oil (basal oil outside the SW
25 -> 14 %). Not applied."""
import numpy as np
import pandas as pd

from faciesgan_export import config as C
from faciesgan_export import s12_experiments as X
from faciesgan_export.s11_facies_ensemble import OA_WELLS

S, F, SE = X.load()
names = list(C.FRAMEWORK)
z2, zb = names.index("Ksis") + 1, names.index("RO330sA_b") + 1
ZP = {z2: {13: 0.755, 7: 0.12, 9: 0.073, 10: 0.05}}
res, preds, _, _ = X.run(S, F, SE, "lf", fluid_gammas=(3.0,), fluid_modes=("hoa",), contacts=X.oa_contacts(OA_WELLS),
                         return_post=True, zone_prior=ZP, zp_betas=(0.5,), litho_split=True)
y, sw, zone = S.FAC7.values, S.SW.values, S.ZONE.values
rows = []
for v in ("fluidHOA_g3.0_zp0.5", "fluidHOA_g3.0_lf_zp0.5", "fluidHOA_g3.0_lfs_zp0.5"):
    p = preds[v]
    m = np.isfinite(p) & np.isfinite(y)
    d = res[f"lf|{v}"]
    r = {"variante": v, "FAC4 acc": d["acc4"], "FAC4 bal": d["bal4"], "mediana poço": d["well_median"]}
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
tab = pd.DataFrame(rows).set_index("variante")
tab.to_csv(C.WORK / "lowo_litho_split.csv")
print("\n" + tab.T.to_string())
