"""Blind-well (LOWO) test: weak-seismic fallback (sig1, ramp 0.20 -> 0.45) combined with an imposed conglomerate
prior in the Ji-Fi SW band (apresentacao_roncador_oficial.pdf p. 42), on the current production
(fluidHOA_g3.0_zp0.5 + gbc_inv).

Why: sig1 alone (scripts/lowo_signal_prior.py) sends the SW strip back to the basal-zone well proportions, where
brine > conglomerate, so the SW stays brine. Here the basal-zone proportion used by that fallback is raised to a
target conglomerate fraction inside the band (others rescaled; linear taper over 500 m outside it). The prior enters
only through (1 - w), so cells with good seismic keep their answer; the only well in the taper is RO_033 (weight 0.74).
    sigc50   conglomerate 0.50
    sigc65   conglomerate 0.65
Baseline: fluidHOA_g3.0_zp0.5+ginv (lowo_inv_density.csv) and +sig1 (lowo_signal_prior.csv).
Result 04/12/2026: at the wells sigc50 and sigc65 are identical to sig1 (FAC4 0.774, well median 0.836, basal
conglomerate 0.53 / 0.39, brine 0.50 / 0.39, RO200 HC 0.39). RO_033 basal (15 cells: 11 brine, 4 LNR) is predicted
100 % conglomerate already by sig1, i.e. by its own seismic (w ~ 1), not by the imposed prior.
Map preview (FACIESGAN_SIGNAL_W=0.20,0.45 FACIESGAN_SW_CONG=0.50 / 0.65, --preview 0:651:8), basal zone:
                     FAC7 cong SW / outside   FAC7 brine SW / outside
    production+ginv  0.8 / 23.5 %             74 / 33 %
    sig1             7.0 / 24.4 %             91 / 35 %
    sigc50           71 / 26.2 %              27 / 33 %
    sigc65           85 / 26.9 %              14 / 32 %
The Ji-Fi SW band is reproduced - but by construction: the conglomerate there is the imposed prior, not an
observation (w ~ 0.2 in the band), and the blind wells cannot validate it. Not applied."""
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
V = "fluidHOA_g3.0_zp0.5"
rows = []
for tag, tc in (("sigc50", 0.50), ("sigc65", 0.65)):
    res, preds, _, _ = X.run(S, F, SE, tag, fluid_gammas=(3.0,), fluid_modes=("hoa",), contacts=X.oa_contacts(OA_WELLS),
                             return_post=True, zone_prior=ZP, zp_betas=(0.5,), gbc_inv=True, signal_w=(0.20, 0.45), sw_cong=tc)
    p = preds[V]
    m = np.isfinite(p) & np.isfinite(y)
    d = res[f"{tag}|{V}"]
    r = {"variante": f"{V}+ginv+{tag}", "FAC4 acc": d["acc4"], "FAC4 bal": d["bal4"], "mediana poço": d["well_median"]}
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
    k3 = m & (zone == zb) & (S.WELL.values == "RO_033")
    r["RO_033 basal real cong/brine"] = f"{(y[k3] == 2).mean():.2f}/{(y[k3] == 8).mean():.2f}"
    r["RO_033 basal prev cong/brine"] = f"{(p[k3] == 2).mean():.2f}/{(p[k3] == 8).mean():.2f}"
    r["RO_033 basal acerto FAC7"] = round(float((p[k3] == y[k3]).mean()), 3)
    rows.append(r)
    base = pd.read_csv(C.WORK / "lowo_inv_density.csv").set_index("variante")
    base = base.loc[[i for i in base.index if i in (V, f"{V}+ginv")]]
    s1 = pd.read_csv(C.WORK / "lowo_signal_prior.csv").set_index("variante")
    base = pd.concat([base, s1.loc[[f"{V}+ginv+sig1"]]])
    tab = pd.concat([base, pd.DataFrame(rows).set_index("variante")])
    tab.to_csv(C.WORK / "lowo_sw_cong.csv")
print("\n" + tab.T.to_string())
