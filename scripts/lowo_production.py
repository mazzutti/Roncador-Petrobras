"""Blind-well (LOWO) run of the current ksis-macae production configuration, saved for the documentation figures
(s15 fig_lowo: per-well accuracy, recall per class, confusion matrix) as WORK/experiments.json keys 's11cfg|...':
fluid trees + O/A contacts (gamma 3), RO200 Ji-Fi zone prior beta 0.5, inverted AI / VpVs / RHO in the seismic
GBC, weak-seismic fallback (ramp 0.20 -> 0.45) with conglomerate prior 0.50 in the Ji-Fi SW band."""
import json

from faciesgan_export import config as C
from faciesgan_export import s12_experiments as X
from faciesgan_export.s11_facies_ensemble import OA_WELLS

S, F, SE = X.load()
names = list(C.FRAMEWORK)
ZP = {names.index("Ksis") + 1: {13: 0.755, 7: 0.12, 9: 0.073, 10: 0.05}}
res = X.run(S, F, SE, "s11cfg", fluid_gammas=(3.0,), fluid_modes=("hoa",), contacts=X.oa_contacts(OA_WELLS),
             zone_prior=ZP, zp_betas=(0.5,), gbc_inv=True, signal_w=(0.20, 0.45), sw_cong=0.50)
p = C.WORK / "experiments.json"
d = json.loads(p.read_text()) if p.exists() else {}
d.update(res)
p.write_text(json.dumps(d, indent=1))
print("saved", sorted(k for k in res))
