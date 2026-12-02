"""Blind-well (LOWO) tests of three ideas from the Ji-Fi presentation (CENPES 2018), production configuration
(fluid trees + O/A contacts, gamma 3):
  1 ksis / ksisz  per-facies linear trend of (AI, EI30) in the time below Ksis (Ji-Fi trend datum; UNR/LNR split
                  by depth, p. 32) removed before the Bayesian KDE; ksisz = per facies and zone
  2 gassmann      brine / oil copies of the training sands by fluid substitution added to the KDE (p. 33-37)
  3 zp            fixed facies proportions in the zone Ksis -> RO300_t (Ji-Fi Zone_2, p. 38: UNR 0.75, shaly 0.12,
                  oil 0.07, gas 0.05, brine / conglomerate / LNR 0), evidence x (target / training) ** beta

Result 02/12/2026 (production variant fluidHOA_g3.0):
                 FAC4 acc  bal    UNR rec  RO200 acc  RO200 sand true/pred  RO200 HC recall
    current      0.772     0.591  0.773    0.958      0.04 / 0.00           0.00
    zp 0.5       0.769     0.590  0.758    0.942      0.04 / 0.03           0.39
    zp 1.0       0.754     0.590  0.714    0.884      0.04 / 0.12           0.69
    ksis         0.772     0.589  0.778    0.958      0.04 / 0.01           0.00
    ksisz        0.772     0.591  0.771    0.958      0.04 / 0.01           0.00
    gassmann0.5  0.772     0.592  0.773    0.958      0.04 / 0.00           0.00
    gassmann1.0  0.772     0.591  0.773    0.958      0.04 / 0.00           0.00
Trends vs Ksis and Gassmann copies: neutral (not applied). Zone proportions beta 0.5: first variant that finds
HC in RO200 with the predicted sand fraction equal to the wells' (3 vs 4 %), for -0.4 points overall."""
import json

import numpy as np
import pandas as pd

from faciesgan_export import config as C
from faciesgan_export import s12_experiments as X
from faciesgan_export.s11_facies_ensemble import OA_WELLS

S, F, SE = X.load()
fw = np.load(C.WORK / "framework.npz")
names = [str(n) for n in fw["names"]]
hs = fw["horizons"]
ts = np.asarray(np.load(C.WORK / "axes.npy", allow_pickle=True).item()["t"], float)
t = ts[np.clip(S.KT.values, 0, len(ts) - 1)]
tks = t - hs[names.index("Ksis"), S.I.values, S.J.values]
z2 = names.index("Ksis") + 1                       # zone Ksis -> RO300_t
ZP = {z2: {13: 0.755, 7: 0.12, 9: 0.073, 10: 0.05}}
ct = X.oa_contacts(OA_WELLS)
kw = dict(fluid_gammas=(3.0,), fluid_modes=("hoa",), contacts=ct, return_post=False)
y, sw, zone = S.FAC7.values, S.SW.values, S.ZONE.values
y4 = C.facies7_to_4(np.nan_to_num(y, nan=13), sw)
ZN = {"RO200": zone == z2, "RO300": (zone > z2) & (zone <= names.index("RO300_b")), "RO400": zone == names.index("RO300_b") + 1}
rows = []


def summarise(tag, res_preds):
    res, preds = res_preds
    for v, p in preds.items():
        if not v.startswith("fluidHOA"):
            continue
        m = np.isfinite(p) & np.isfinite(y)
        p4 = C.facies7_to_4(np.nan_to_num(p, nan=13), sw)
        d = res[f"{tag}|{v}"]
        r = {"teste": f"{tag}|{v}", "FAC4 acc": d["acc4"], "FAC4 bal": d["bal4"], "mediana poço": d["well_median"]}
        for c, nm in ((0, "não-res"), (1, "shaly"), (2, "brine"), (3, "HC")):
            r[f"recall {nm}"] = d["recall4"].get(c)
        for c, nm in ((12, "LNR"), (13, "UNR"), (8, "brine7")):
            k = m & (y == c)
            r[f"recall {nm} (FAC7)"] = round(float((p[k] == c).mean()), 3) if k.any() else None
        for zn, zm in ZN.items():
            k = m & zm
            if not k.any():
                continue
            sd = y4[k] >= 1
            r[f"{zn} acc"] = round(float((p4[k] == y4[k]).mean()), 3)
            r[f"{zn} areia real/prev"] = f"{sd.mean():.2f}/{(p4[k] >= 1).mean():.2f}"
            hc = y4[k] == 3
            r[f"{zn} recall HC"] = round(float((p4[k][hc] == 3).mean()), 3) if hc.any() else None
        rows.append(r)
        print(r, flush=True)


def go(tag, **extra):
    res, preds, _, _ = X.run(S, F, SE, tag, **{**kw, "return_post": True}, **extra)
    summarise(tag, (res, preds))


go("base", zone_prior=ZP, zp_betas=(0.5, 1.0))
go("ksis", facies_trend="tbs", trend_dvar=tks)
go("ksisz", facies_trend="tvdz", trend_dvar=tks)
for gw in (0.5, 1.0):
    go(f"gassmann{gw}", gassmann_w=gw)
tab = pd.DataFrame(rows).set_index("teste")
tab.to_csv(C.WORK / "lowo_jifi_insights.csv")
print("\n" + tab.T.to_string())
print("saved", C.WORK / "lowo_jifi_insights.csv")
