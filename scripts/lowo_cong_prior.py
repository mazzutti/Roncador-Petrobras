"""Blind-well (LOWO) test of a conglomerate prior in the basal zone (RO330sA_b -> RO300_b) driven by the zone
thickness (proxy for the channel axis): evidence of class 2 x (p(cong | thickness) / mean)^beta before the
vertical Markov chain, p calibrated on the training wells of each fold. Production configuration otherwise.

Result 02/12/2026 (12 Ji-Fi wells with basal-zone cells, 63 conglomerate cells): NOT APPLIED.
    beta        0      0.5    1      2
    FAC4 acc    0.772  0.772  0.772  0.772
    basal cong  pred 0.49 / 0.50 / 0.51 / 0.53 (true 0.36); recall 0.52 / 0.52 / 0.50 / 0.55;
                precision 0.38 / 0.37 / 0.36 / 0.38
The model already over-predicts conglomerate in the basal zone at the wells; the prior adds more without
better precision. RO_033 (thick basal zone, no conglomerate, nearest well to the SW strip) is predicted
0.73 conglomerate blind and 0.93 with beta = 1."""
import json

import numpy as np
import pandas as pd

from faciesgan_export import config as C
from faciesgan_export import s12_experiments as X
from faciesgan_export.s11_facies_ensemble import OA_WELLS

BETAS = (0.5, 1.0, 2.0)
S, F, SE = X.load()
fw = np.load(C.WORK / "framework.npz")
names = [str(n) for n in fw["names"]] if "names" in fw else list(C.FRAMEWORK)
hs = fw["horizons"]
I, J = S.I.values, S.J.values
th = (hs[names.index("RO300_b"), I, J] - hs[names.index("RO330sA_b"), I, J]).astype(float)
cz = C.FRAMEWORK.index("RO330sA_b") + 1
y = S.FAC7.values
print("basal zone index", cz, "| conglomerate cells by zone:", pd.Series(S.ZONE.values[y == 2]).value_counts().to_dict())
ct = X.oa_contacts(OA_WELLS)
res, preds, posts, classes = X.run(S, F, SE, "cong", fluid_gammas=(3.0,), fluid_modes=("hoa",), contacts=ct,
                                   return_post=True, cong_betas=BETAS, cong_th=th, cong_zone=cz)
wn = S.WELL.values
base = "fluidHOA_g3.0"
rows = []
for v in [base] + [f"{base}_cb{b}" for b in BETAS]:
    p = preds[v]
    m = np.isfinite(p) & np.isfinite(y)
    out = {"variant": v, "FAC4 acc": res[f"cong|{v}"]["acc4"], "FAC4 bal": res[f"cong|{v}"]["bal4"]}
    for nm, k in (("basal", m & (S.ZONE.values == cz)), ("all", m)):
        t2, p2 = y[k] == 2, p[k] == 2
        out[f"{nm} cong true"] = round(float(t2.mean()), 3)
        out[f"{nm} cong pred"] = round(float(p2.mean()), 3)
        out[f"{nm} recall"] = round(float(p2[t2].mean()), 3) if t2.any() else np.nan
        out[f"{nm} precision"] = round(float(t2[p2].mean()), 3) if p2.any() else np.nan
    k7 = m
    out["FAC7 acc"] = round(float((p[k7] == y[k7]).mean()), 3)
    rows.append(out)
    kb = m & (S.ZONE.values == cz)
    pw = pd.DataFrame({"w": wn[kb], "t": y[kb] == 2, "p": p[kb] == 2}).groupby("w").mean().round(2)
    pw.columns = [f"true", f"pred"]
    print(f"\n== {v}: conglomerate fraction in the basal zone per well (blind)\n" + pw.T.to_string())
tab = pd.DataFrame(rows).set_index("variant")
print("\n" + tab.T.to_string())
tab.to_csv(C.WORK / "lowo_cong_prior.csv")
print("saved", C.WORK / "lowo_cong_prior.csv")
