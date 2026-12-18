"""Blind-well (LOWO) test: Ji-Fi-like fallback to the prior where the seismic is weak, on the current production
(fluidHOA_g3.0_zp0.5 + inverted log AI / VpVs / RHO in the seismic GBC, gbc_inv).

Why: in the Ji-Fi joint inversion each facies has its own low-frequency model and the seismic only constrains the
band-limited part, so where the seismic is weak every facies fits the data and the facies probability returns to
the fixed zone proportions (CENPES 2018 p. 14 / 17 / 38) - probably the origin of its SW conglomerate band. Our
ensemble instead reads the absolute inverted impedance, which in the SW strip is the well-built low-frequency
model, and is confidently brine there (conglomerate 0.8 %). s12 signal_w: w = ramp of the local seismic RMS
(near / mid / far, +-16 ms lag windows, cube-std units, smoothed over +-10 samples); GBC and context members mixed
with the zone's well proportions, w * p + (1 - w) * p_zone, KDE tempered to L ** (0.5 * w).
Smoothed RMS (5/25/50/75/95 %): wells basal zone 0.30 0.60 0.86 1.21 1.94; SW strip basal 0.11 0.17 0.22 0.28 0.37;
rest of the basal zone 0.30 0.57 0.78 1.04 1.74.
    sig1   ramp 0.20 -> 0.45
    sig2   ramp 0.25 -> 0.60
Baseline: fluidHOA_g3.0_zp0.5+ginv from work/lowo_inv_density.csv.
Well cells with facies: w mean 0.97, 3 % below 0.5 (sig1) - the wells are almost untouched by construction.
Result 04/12/2026:
                     FAC4 acc  well median  basal cong rec/prec  basal brine rec/prec  RO200 HC recall
    production+ginv  0.774     0.836        0.53 / 0.41          0.57 / 0.42           0.39
    +sig1            0.774     0.836        0.53 / 0.39          0.50 / 0.39           0.39
    +sig2            0.772     0.799        0.53 / 0.39          0.50 / 0.39           0.39
Map preview (s11 FACIESGAN_SIGNAL_W, --preview 0:651:8), basal zone:
                     mean w SW / outside   FAC7 cong SW / outside   P(cong) SW   FAC7 brine SW
    production+ginv  -                     0.8 / 23.5 %             0.02         74 %
    sig1             0.20 / 0.91           7.0 / 24.4 %             0.22         91 %
    sig2             0.07 / 0.83           11.1 / 27.0 %            0.28         89 %
The weak-signal mask matches the Ji-Fi SW band, and there P(conglomerate) returns to the zone proportion (~0.25),
but the most probable facies stays brine (zone prior brine > conglomerate, oil removed below the O/A contacts):
the fallback alone gives an uncertain SW strip, not a conglomerate band. Not applied."""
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
for tag, ab in (("sig1", (0.20, 0.45)), ("sig2", (0.25, 0.60))):
    res, preds, _, _ = X.run(S, F, SE, tag, fluid_gammas=(3.0,), fluid_modes=("hoa",), contacts=X.oa_contacts(OA_WELLS),
                             return_post=True, zone_prior=ZP, zp_betas=(0.5,), gbc_inv=True, signal_w=ab)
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
    rows.append(r)
    base = pd.read_csv(C.WORK / "lowo_inv_density.csv").set_index("variante")
    base = base.loc[[i for i in base.index if i in (V, f"{V}+ginv")]]
    tab = pd.concat([base, pd.DataFrame(rows).set_index("variante")])
    tab.to_csv(C.WORK / "lowo_signal_prior.csv")
print("\n" + tab.T.to_string())
