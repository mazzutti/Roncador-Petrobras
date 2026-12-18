"""Blind-well (LOWO) test: per-facies compaction trends in the Bayesian KDE member, on the current production
(fluidHOA_g3.0_zp0.5 + inverted log AI / VpVs / RHO in the seismic GBC, gbc_inv).

Why: the Ji-Fi inversion (CENPES 2018, apresentacao_roncador_oficial.pdf p. 31 / 38 / 42) used FIXED facies
proportions per zone (no spatial prior) but one depth trend of Vp, Vs, rho per facies, and its conglomerate
probability map has a strong band in the SW strip, which is ~300 ms deeper than the wells (p. 43). Hypothesis:
that band comes from extrapolating the per-facies trends below the wells' depth range. The same trends were
neutral at the wells on 26/11 and 02/12 (lowo_jifi_insights, FAC4 0.772 -> 0.772) but were never looked at on
the maps. Variants (s12 facies_trend, linear trend of (log AI, log EI30) per facies removed before the KDE):
    tvd    vs TVDSS, per facies
    tvdz   vs TVDSS, per facies and zone
    ksis   vs time below Ksis (Ji-Fi trend datum), per facies
Baseline: fluidHOA_g3.0_zp0.5+ginv from work/lowo_inv_density.csv.

Slopes per facies (log AI per 100 m TVDSS / per 100 ms TWT): conglomerate 0.083 / 0.044, brine 0.038 / 0.044,
oil 0.029 / 0.016 - in TWT the conglomerate is not steeper than the brine sand.
Result 03-04/12/2026 (all with ginv + zp0.5; 85 conglomerate cells):
                     FAC4 acc  basal cong rec/prec  basal brine rec/prec  RO200 HC recall
    production+ginv  0.774     0.53 / 0.41          0.57 / 0.42           0.39
    +ftrend tvd      0.773     0.62 / 0.41          0.46 / 0.46           0.15
    +ftrend tvdz     0.764     0.62 / 0.42          0.46 / 0.43           0.08
    +ftrend ksis     0.770     0.53 / 0.41          0.57 / 0.42           0.08
Map preview (s11 FACIESGAN_FACIES_TREND=tvd / twt, --preview 0:651:8), basal zone:
                     cong SW / outside SW   brine SW
    production+ginv  0.8 / 23.5 %           74 %
    ftrend TVDSS     0.8 / 24.4 %           83 %
    ftrend TWT       0.8 / 24.5 %           76 %
More conglomerate found at the wells for as much brine lost, RO200 HC lost; no conglomerate in the SW strip (the
steep conglomerate trend predicts a stiffer rock than the LFM-like impedance there). Not applied."""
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
fw = np.load(C.WORK / "framework.npz")
hn = [str(n) for n in fw["names"]]
ts = np.asarray(np.load(C.WORK / "axes.npy", allow_pickle=True).item()["t"], float)
tks = ts[np.clip(S.KT.values, 0, len(ts) - 1)] - fw["horizons"][hn.index("Ksis"), S.I.values, S.J.values]
V = "fluidHOA_g3.0_zp0.5"
rows = []
for tag, kw in (("tvd", dict(facies_trend="tvd")), ("tvdz", dict(facies_trend="tvdz")),
                ("ksis", dict(facies_trend="tvd", trend_dvar=tks))):
    res, preds, _, _ = X.run(S, F, SE, tag, fluid_gammas=(3.0,), fluid_modes=("hoa",), contacts=X.oa_contacts(OA_WELLS),
                             return_post=True, zone_prior=ZP, zp_betas=(0.5,), gbc_inv=True, **kw)
    p = preds[V]
    m = np.isfinite(p) & np.isfinite(y)
    d = res[f"{tag}|{V}"]
    r = {"variante": f"{V}+ginv+ftrend_{tag}", "FAC4 acc": d["acc4"], "FAC4 bal": d["bal4"], "mediana poço": d["well_median"]}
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
    tab.to_csv(C.WORK / "lowo_facies_trend.csv")
print("\n" + tab.T.to_string())
