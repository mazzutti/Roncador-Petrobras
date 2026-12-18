"""Blind-well (LOWO) effect of the per-zone sand calibration (s11b factors) on the production configuration."""
import numpy as np
from faciesgan_export import config as C
from faciesgan_export import s12_experiments as X
from faciesgan_export.s11_facies_ensemble import OA_WELLS

S, F, SE = X.load()
ct = X.oa_contacts(OA_WELLS)
res, preds, posts, classes = X.run(S, F, SE, "cal", fluid_gammas=(3.0,), fluid_modes=("hoa",), contacts=ct, return_post=True)
po = posts["fluidHOA_g3.0"]
classes = np.asarray(classes)
sand = ~np.isin(classes, (12, 13))
fw = np.load(C.WORK / "framework.npz"); names = [str(n) for n in fw["names"]]; hs = fw["horizons"]
ts = np.asarray(np.load(C.WORK / "axes.npy", allow_pickle=True).item()["t"], float)
t = ts[np.clip(S.KT.values, 0, len(ts) - 1)]; I, J = S.I.values, S.J.values
H = lambda n: hs[names.index(n), I, J]
zone = np.where((t >= H("Ksis")) & (t < H("RO300_t")), 2, np.where((t >= H("RO300_b")) & (t < H("Macae")), 6,
               np.where((t >= H("RO300_t")) & (t < H("RO300_b")), 4, 0)))
m = np.isfinite(po).all(1) & np.isfinite(S.FAC7.values) & S.JIFI.values.astype(bool)
y4 = C.facies7_to_4(S.FAC7.values[m], S.SW.values[m])
Q = np.rint(po[m] * 255)                       # same quantisation as time_FACP
def score(fac):
    w = np.ones((m.sum(), len(classes)))
    for z, f in fac.items():
        w[np.ix_(zone[m] == z, sand)] = f
    p7 = classes[(Q * w).argmax(1)]
    p4 = C.facies7_to_4(p7, S.SW.values[m])
    out = {}
    for nm, k in (("RO200", zone[m] == 2), ("RO300", zone[m] == 4), ("RO400", zone[m] == 6), ("all", np.ones(m.sum(), bool))):
        yy, pp = y4[k], p4[k]; sd = yy >= 1
        prec = float((yy[pp >= 1] >= 1).mean()) if (pp >= 1).any() else float("nan")
        out[nm] = f"n={k.sum():5d} acc {np.mean(pp == yy):.3f} sand: true {sd.mean():.3f} pred {np.mean(pp >= 1):.3f} recall {np.mean(pp[sd] >= 1):.3f} precision {prec:.3f}"
    return out
for tag, fac in (("s11 (no calibration)", {}), ("RO200 x254 only", {2: 254.0}), ("RO200 x254 + RO400 x1.6e5", {2: 254.0, 6: 1.63e5}),
                 ("RO200 x254 + RO400 x30", {2: 254.0, 6: 30.0}), ("RO200 x254 + RO400 x255", {2: 254.0, 6: 255.0})):
    print("==", tag)
    for k, v in score(fac).items():
        print(f"   {k:6s} {v}")
