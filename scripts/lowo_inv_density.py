"""Blind-well (LOWO) test: inverted density in the facies ensemble.

Why: at the wells the measured density is the best single separator of conglomerate vs clean sand (AUC 0.92;
the conglomerate is denser, lower porosity) and the inverted (AI, VpVs, RHO) together reach 0.82 blind, but the
KDE members use only (AI, EI30) and the seismic GBC only amplitudes. Variants (all on production fluidHOA_g3.0_zp0.5
and the litho split *_lf / *_lfs):
    rho3   3-D KDE likelihood (log AI, log EI30, log RHO of the inversion) in the Bayesian members (kde_rho)
    ginv   inverted log AI / VpVs / RHO added to the features of the seismic GBC members (gbc_inv)
    both   rho3 + ginv
Expected limit: in the basal zone conglomerate and brine sand have the same measured density (AUC 0.53) and in the
SW strip the inversion is the low-frequency model (no seismic signal), so the SW cannot change.
Baseline from work/lowo_litho_split.csv.

Result 03/12/2026 (all with zp0.5; 85 conglomerate cells, so 0.01-0.02 = 1-2 cells):
                     FAC4 acc  cong rec/prec  basal cong rec/prec  basal brine rec/prec  RO200 HC recall
    production       0.769     0.47 / 0.36    0.52 / 0.38          0.54 / 0.42           0.39
    production+rho3  0.771     0.47 / 0.36    0.52 / 0.39          0.61 / 0.45           0.31
    production+ginv  0.774     0.48 / 0.38    0.53 / 0.41          0.57 / 0.42           0.39
    lfs              0.772     0.69 / 0.40    0.87 / 0.46          0.68 / 0.53           0.39
    lfs+rho3         0.773     0.68 / 0.42    0.85 / 0.50          0.82 / 0.54           0.31
    lfs+ginv         0.777     0.65 / 0.41    0.77 / 0.43          0.75 / 0.58           0.39
Map preview (s11 FACIESGAN_GBC_INV=1 / FACIESGAN_KDE_RHO=1 + LITHO_SPLIT=sand, --preview 0:651:8), basal zone:
                     cong SW / outside SW   brine SW   oil outside SW
    production       0.6 / 24.7 %           76 %       25 %
    production+ginv  0.8 / 23.5 %           74 %       26 %
    lfs              1.2 / 36.8 %           71 %       13 %
    lfs+rho3         0.7 / 31.3 %           71 %       16 %
Small blind-well gains, SW strip unchanged (no seismic signal there). Not applied."""
import numpy as np
import pandas as pd

from faciesgan_export import config as C
from faciesgan_export import s12_experiments as X
from faciesgan_export.s11_facies_ensemble import OA_WELLS

S, F, SE = X.load()
names = list(C.FRAMEWORK)
z2, zb = names.index("Ksis") + 1, names.index("RO330sA_b") + 1
ZP = {z2: {13: 0.755, 7: 0.12, 9: 0.073, 10: 0.05}}
y, sw, zone = S.FAC7.values, S.SW.values, S.ZONE.values
rows = []
for tag, kw in (("rho3", dict(kde_rho=True)), ("ginv", dict(gbc_inv=True)), ("both", dict(kde_rho=True, gbc_inv=True))):
    res, preds, _, _ = X.run(S, F, SE, tag, fluid_gammas=(3.0,), fluid_modes=("hoa",), contacts=X.oa_contacts(OA_WELLS),
                             return_post=True, zone_prior=ZP, zp_betas=(0.5,), litho_split=True, **kw)
    for v in ("fluidHOA_g3.0_zp0.5", "fluidHOA_g3.0_lf_zp0.5", "fluidHOA_g3.0_lfs_zp0.5"):
        p = preds[v]
        m = np.isfinite(p) & np.isfinite(y)
        d = res[f"{tag}|{v}"]
        r = {"variante": f"{v}+{tag}", "FAC4 acc": d["acc4"], "FAC4 bal": d["bal4"], "mediana poço": d["well_median"]}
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
    tab.to_csv(C.WORK / "lowo_inv_density.csv")
print("\n" + tab.T.to_string())
