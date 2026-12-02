"""Precision of the sand / HC predicted in RO200 (Ksis -> RO300_t) by the Ji-Fi zone-proportion prior (beta 0.5)
vs the current model, blind wells (LOWO), production configuration."""
import numpy as np
import pandas as pd

from faciesgan_export import config as C
from faciesgan_export import s12_experiments as X
from faciesgan_export.s11_facies_ensemble import OA_WELLS

S, F, SE = X.load()
names = list(C.FRAMEWORK)
z2 = names.index("Ksis") + 1
ZP = {z2: {13: 0.755, 7: 0.12, 9: 0.073, 10: 0.05}}
res, preds, _, _ = X.run(S, F, SE, "zp", fluid_gammas=(3.0,), fluid_modes=("hoa",), contacts=X.oa_contacts(OA_WELLS),
                         return_post=True, zone_prior=ZP, zp_betas=(0.5,))
y, sw, zone, wn = S.FAC7.values, S.SW.values, S.ZONE.values, S.WELL.values
for v in ("fluidHOA_g3.0", "fluidHOA_g3.0_zp0.5"):
    p = preds[v]
    m = np.isfinite(p) & np.isfinite(y) & (zone == z2)
    y4, p4 = C.facies7_to_4(y[m], sw[m]), C.facies7_to_4(p[m], sw[m])
    print(f"\n== {v}: RO200, {m.sum()} blind well cells")
    for nm, ty, tp in (("areia (FAC4>=1)", y4 >= 1, p4 >= 1), ("areia limpa (FAC4 2-3)", y4 >= 2, p4 >= 2),
                       ("HC (FAC4 3)", y4 == 3, p4 == 3)):
        tp_ = int((ty & tp).sum())
        print(f"   {nm:24s} real {int(ty.sum()):4d}  previstas {int(tp.sum()):4d}  certas {tp_:4d}  "
              f"recall {tp_ / max(ty.sum(), 1):.2f}  precisão {tp_ / max(tp.sum(), 1):.2f}")
    d = pd.DataFrame({"w": wn[m], "real": y4 >= 1, "prev": p4 >= 1, "certa": (y4 >= 1) & (p4 >= 1)}).groupby("w").sum()
    print("   por poço (células de areia):\n" + d[(d.real > 0) | (d.prev > 0)].T.to_string())
