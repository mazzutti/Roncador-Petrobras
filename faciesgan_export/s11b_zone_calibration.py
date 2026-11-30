"""Per-zone sand-proportion calibration of the s11 facies (branch ksis-macae).

Outside the RO300 the sands are thin and rare: the most-probable class of the s11 posterior almost never is a
sand there (0.6 % of the cells of RO200 against ~4 % in the wells, 5.7 % of RO400 against ~26 %). For each zone
in CAL_ZONES the posterior of the sand classes is multiplied by one factor lambda_z, found by bisection on a
subsample of the cube so that the sand share (FAC4 >= 1) of the argmax matches the share in the petrophysical-
facies wells (Facies_petrofisica9) of that zone. The zones of the RO300 are not changed, nor the well cells
(hard data). time_FACP (posterior) is kept as it is; time_FAC7 / time_FAC4 are rewritten after a one-time
backup to time_FAC7_s11.npy / time_FAC4_s11.npy (rerunning starts again from the backup).

    python -m faciesgan_export.s11b_zone_calibration [--zones Ksis-RO300_t,RO300_b-Macae] [--dry]

NOT APPLIED to the delivered cubes (test 30/11/2026). The s11 posterior is almost binary after the vertical
Markov (RO400: only 18.8 % of the cells have any sand probability), so the factors needed are extreme (RO200
x254, RO400 x1.6e5, ceiling 18.8 %). Blind-well test (LOWO, same factors on the quantised posterior):
  RO200  sand predicted at the wells 0 % -> 23 % (true 4 %), precision 0.14, accuracy 0.958 -> 0.780
  RO400  sand predicted at the wells 27 % (true 26 %, already right) -> 47 %, accuracy 0.744 -> 0.687
  all    accuracy 0.772 -> 0.722
At the wells the uncalibrated model already reproduces the RO400 sand share; the low cube average comes from
the wells being where the sands are, so the well share is not a field-wide target. RO200 thin sands are not
resolved: forcing the proportion makes ~6 false sands per true one.
"""
import json
import shutil
import sys

import numpy as np
import pandas as pd

from faciesgan_export import config as C
from faciesgan_export.s03_model import upscale_wells, zone_coords_cube

DEFAULT_ZONES = ("Ksis-RO300_t", "RO300_b-Macae")
NONRES = (12, 13)


def zone_index(spec):
    """'Top-Base' (consecutive framework horizons) -> zone number (horizons above the sample)."""
    a, b = spec.split("-", 1)
    ia, ib = C.FRAMEWORK.index(a), C.FRAMEWORK.index(b)
    if ib != ia + 1:
        raise SystemExit(f"{spec}: {a} and {b} are not consecutive in the framework {C.FRAMEWORK}")
    return ib


def sand_share(post, sand, lam):
    """Share of cells whose argmax is a sand class after multiplying the sand posteriors by lam."""
    w = np.where(sand, lam, 1.0)
    return float(sand[(post * w).argmax(1)].mean())


def main():
    specs = sys.argv[sys.argv.index("--zones") + 1].split(",") if "--zones" in sys.argv else list(DEFAULT_ZONES)
    dry = "--dry" in sys.argv
    zones = {zone_index(s): s for s in specs}
    W = C.WORK
    ax = np.load(W / "axes.npy", allow_pickle=True).item()
    ils, xls, ts = ax["il"], ax["xl"], np.asarray(ax["t"], float)
    nil, nxl, nt = len(ils), len(xls), len(ts)
    hs = np.load(W / "framework.npz")["horizons"]
    classes = np.load(W / "facp_classes.npy")
    sand = ~np.isin(classes, NONRES)                       # FAC4 >= 1 (shaly sand, conglomerate, brine, HC)

    # targets: sand share of the petrophysical-facies wells in each zone (same label filter as s11)
    wells = pd.read_parquet(W / "wells.parquet")
    heads = pd.read_csv(W / "well_heads.csv")
    S = upscale_wells(wells, heads, ils, xls, ts, hs)
    jz = set(np.unique(S.ZONE[S.FAC7.notna() & S.JIFI]))
    S.loc[S.FAC7.notna() & ~S.JIFI & ~S.ZONE.isin(jz), "FAC7"] = np.nan
    lab = S[S.FAC7.notna()]
    petro = lab[lab.JIFI.astype(bool)]
    target = {}
    for z, s in zones.items():
        g = petro[petro.ZONE == z]
        target[z] = float((~g.FAC7.isin(NONRES)).mean()) if len(g) else np.nan
        print(f"zone {z} {s}: {len(g)} labelled cells in {g.WELL.nunique()} petrophysical wells, "
              f"sand share {target[z]:.3f}", flush=True)
    hard = {i: g for i, g in lab.groupby("I")}

    # posterior subsample per zone (every 6th inline, every 3rd crossline)
    facp = np.load(W / "time_FACP.npy", mmap_mode="r")
    sub = {z: [] for z in zones}
    for i in range(0, nil, 6):
        zs, _ = zone_coords_cube(ts, hs[:, i, ::3])
        p = np.asarray(facp[i, ::3], np.float32)
        for z in zones:
            m = zs == z
            if m.any():
                sub[z].append(p[m])
    lam, before, after, reach_z = {}, {}, {}, {}
    for z, s in zones.items():
        P = np.concatenate(sub[z])                         # uint8 posterior (x255); a zero sand probability never flips
        before[z] = sand_share(P, sand, 1.0)
        reach = float(P[:, sand].sum(1).astype(bool).mean())   # cells with any sand probability: the ceiling
        lo, hi = 0.0, 12.0                                 # log(lambda); e^12 > 255^2 flips every such cell
        if not np.isfinite(target[z]) or target[z] <= before[z]:
            lam[z] = 1.0
        else:
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                if sand_share(P, sand, np.exp(mid)) < target[z]:
                    lo = mid
                else:
                    hi = mid
            lam[z] = float(np.exp(0.5 * (lo + hi)))
        after[z] = sand_share(P, sand, lam[z])
        reach_z[z] = reach
        print(f"zone {z} {s}: {len(P)} cube cells sampled, sand share {before[z]:.3f} -> {after[z]:.3f} "
              f"(target {target[z]:.3f}, reachable {reach:.3f}), factor {lam[z]:.3g}", flush=True)
    out = dict(zones={s: dict(zone=z, target=target[z], reachable=reach_z[z], before=before[z], after=after[z], factor=lam[z])
                      for z, s in zones.items()},
               classes=classes.tolist(), sand_classes=classes[sand].tolist(),
               note="sand posteriors multiplied by factor in the zone before the argmax; wells kept")
    if dry:
        print(json.dumps(out, indent=1))
        return

    # apply: start from the s11 cubes (one-time backup) and rewrite the calibrated zones
    for f in ("FAC7", "FAC4"):
        bk = W / f"time_{f}_s11.npy"
        if not bk.exists():
            shutil.copy2(W / f"time_{f}.npy", bk)
    b7 = np.load(W / "time_FAC7_s11.npy", mmap_mode="r")
    b4 = np.load(W / "time_FAC4_s11.npy", mmap_mode="r")
    o7 = np.load(W / "time_FAC7.npy", mmap_mode="r+")
    o4 = np.load(W / "time_FAC4.npy", mmap_mode="r+")
    swc = np.load(W / "time_SW.npy", mmap_mode="r")
    lamv = np.ones((len(zones) + 1, len(classes)), np.float32)
    zl = {z: n + 1 for n, z in enumerate(zones)}
    for z, n in zl.items():
        lamv[n, sand] = lam[z]
    changed = 0
    for i in range(nil):
        zs, _ = zone_coords_cube(ts, hs[:, i, :])
        f7, f4 = np.array(b7[i]), np.array(b4[i])
        mod = np.isin(zs, list(zones))
        if i in hard:
            g = hard[i]
            mod[g.J.values, g.K.values] = False
        if mod.any():
            zi = np.zeros(zs.shape, np.int64)
            for z, n in zl.items():
                zi[zs == z] = n
            p = np.asarray(facp[i], np.float32)[mod]
            new7 = classes[(p * lamv[zi[mod]]).argmax(1)].astype(np.int8)
            changed += int((new7 != f7[mod]).sum())
            f7[mod] = new7
            f4[mod] = C.facies7_to_4(new7, np.asarray(swc[i], float)[mod])
        o7[i], o4[i] = f7, f4
        if i % 50 == 0:
            print(f"inline {i}/{nil}", flush=True)
    o7.flush()
    o4.flush()
    out["cells_changed"] = changed
    for z, s in zones.items():                             # sand share of the written cube, same subsample
        v = []
        for i in range(0, nil, 6):
            zs, _ = zone_coords_cube(ts, hs[:, i, ::3])
            v.append(np.asarray(o4[i, ::3])[zs == z])
        out["zones"][s]["written"] = float((np.concatenate(v) >= 1).mean())
        print(f"zone {s}: sand share in the written FAC4 {out['zones'][s]['written']:.3f}", flush=True)
    json.dump(out, open(W / "zone_calibration.json", "w"), indent=1)
    print(f"cells changed {changed}; saved {W / 'zone_calibration.json'}")


if __name__ == "__main__":
    main()
