"""Step 5 - inputs for Petrel Object modelling (run through the Ocean bridge).

Builds a stratigraphically *flattened* box for the reservoir interval
    zone 3: Ksis -> RO330sA_b   (OBJ_NK[0] proportional layers)
    zone 4: RO330sA_b -> Macae  (OBJ_NK[1] proportional layers)
so channels are modelled in depositional (horizontal) space; s06 maps results back.

Depositional model (Paiva 2021, UFF dissertation, after Guardado et al. 2000 / Lopes 2004):
Maastrichtian Carapebus turbidites of Roncador = sand- and gravel-rich lobes confined in troughs,
tabular bodies 10-140 m thick, 1-12 km wide, 3-20 km long, NTG > 70 %; conglomerates at the base
of the lower/middle sequences, unconfined lobes interbedded with shales in the upper sequence.

Object facies codes (geometry only; fluid is applied later from the Sw model):
    0 = background / non-reservoir        (LNR, UNR)
    1 = lobe fringe / heterolith          (shaly sand)
    2 = lobe sand                         (brine, oil and gas sand)
    3 = conglomeratic lobe base           (areia conglomeratica)

Writes WORK/objects/{wells.i32, trend.f32, strat.json, job_prepare.json} and the project copy
ProjetoPetrel/RoncadorPetrobras_FaciesGAN_Objects.pet. Then run:
    .venv/Scripts/python.exe petrel_bridge/run_petrel_qc.py --job faciesgan_work/objects/job_prepare.json
"""

from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd
from scipy import ndimage

from faciesgan_export import config as C
from faciesgan_export import readers as R

OBJ_NK = (60, 40)
OBJ_HORIZONS = ("Ksis", "RO330sA_b", "Macae")      # top, middle, base of the flattened box
OBJ_PROJECT = "RoncadorPetrobras_FaciesGAN_Objects"
FAC7_TO_OBJ = {12: 0, 13: 0, 7: 1, 8: 2, 9: 2, 10: 2, 2: 3}
OBJ_NAMES = {0: "background_nonreservoir", 1: "lobe_fringe_heterolith", 2: "lobe_sand", 3: "conglomeratic_lobe_base"}


def obj_horizons(hs):
    """(top, mid, base) TWT arrays from the framework stack, by name."""
    return tuple(hs[C.FRAMEWORK.index(n)] for n in OBJ_HORIZONS)


def strat_k_time(t, top, mid, base):
    """Flattened-box layer index for TWT t (broadcastable); -1 outside Ksis..Macae."""
    n3, n4 = OBJ_NK
    ra = (t - top) / np.maximum(mid - top, 1e-3)
    rb = (t - mid) / np.maximum(base - mid, 1e-3)
    k = np.where(t < mid, np.minimum((ra * n3).astype(int), n3 - 1),
                 n3 + np.minimum((rb * n4).astype(int), n4 - 1))
    return np.where((t >= top) & (t < base), k, -1)


def main():
    out = C.WORK / "objects"
    out.mkdir(parents=True, exist_ok=True)
    ax = np.load(C.WORK / "axes.npy", allow_pickle=True).item()
    ils, xls, ts = ax["il"], ax["xl"], ax["t"]
    hs = np.load(C.WORK / "framework.npz")["horizons"]
    htop, hmid, hbase = obj_horizons(hs)
    S = pd.read_parquet(C.WORK / "well_samples.parquet")
    n3, n4 = OBJ_NK
    nk = n3 + n4
    tw = ts[S.K.values]
    S["KS"] = strat_k_time(tw, htop[S.I, S.J], hmid[S.I, S.J], hbase[S.I, S.J])

    # interval thickness in metres: TWT thickness x median interval velocity at the wells
    thick = []
    for sel, (a_, b_) in ((S.KS.between(0, n3 - 1), (htop, hmid)), (S.KS >= n3, (hmid, hbase))):
        dt = np.median(b_ - a_)
        vint = float(S.loc[sel, "VP"].median())
        thick.append(dt / 2.0 * vint)
    ztop = 2900.0                                              # nominal (flattened) top depth, m
    total = sum(thick)
    print(f"zone thickness (m): {thick[0]:.0f} + {thick[1]:.0f}; layers {n3}+{n4}; "
          f"dz ~ {thick[0]/n3:.1f} / {thick[1]/n4:.1f} m")

    # --- well conditioning cells -------------------------------------------------------------
    w = S[(S.KS >= 0) & S.FAC7.notna()].copy()
    w["CODE"] = w.FAC7.round().map(FAC7_TO_OBJ)
    w = w.dropna(subset=["CODE"])
    cells = (w.groupby(["I", "J", "KS"]).CODE.agg(lambda s: int(s.mode().iloc[0])).reset_index())
    rec = cells[["I", "J", "KS", "CODE"]].to_numpy(np.int32)          # il, xl, k, code
    rec.tofile(out / "wells.i32")
    props = cells.CODE.value_counts(normalize=True).sort_index()
    print("well cells:", len(cells), "proportions:", props.round(3).to_dict())

    # --- probability trends from the seismic-guided facies model (resampled to strat layers) ---
    fac4 = np.load(C.WORK / "time_FAC4.npy", mmap_mode="r")
    fac7 = np.load(C.WORK / "time_FAC7.npy", mmap_mode="r")
    nil, nxl = len(ils), len(xls)
    sand_tr = np.zeros((nil, nxl, nk), np.float32)
    cong_tr = np.zeros((nil, nxl, nk), np.float32)
    frac = (np.arange(n3) + 0.5) / n3, (np.arange(n4) + 0.5) / n4
    for i in range(nil):
        s4, s7 = np.asarray(fac4[i]), np.asarray(fac7[i])           # (nxl, nt)
        for zi, (top, base) in enumerate([(htop, hmid), (hmid, hbase)]):
            tq = top[i][:, None] + frac[zi][None, :] * (base[i] - top[i])[:, None]
            kq = np.clip(np.rint((tq - ts[0]) / C.DT).astype(int), 0, len(ts) - 1)
            sl = slice(0, n3) if zi == 0 else slice(n3, nk)
            # lobe sand (brine + HC, incl. conglomeratic) and conglomeratic base (Ji-Fi code 2)
            sand_tr[i, :, sl] = np.isin(np.take_along_axis(s4, kq, 1), (2, 3))
            cong_tr[i, :, sl] = np.take_along_axis(s7, kq, 1) == 2
    trends = []
    for name, arr in (("LobeSand_probability", sand_tr), ("Conglomerate_probability", cong_tr)):
        arr = np.clip(ndimage.gaussian_filter(arr, sigma=(4, 4, 2)), 0.01, 0.99).astype(np.float32)
        f = out / f"{name}.f32"
        arr.tofile(f)
        trends.append(dict(name=name, file=str(f)))
        print(f"trend {name}: mean {float(arr.mean()):.3f}")

    # --- geometry (box in XY = survey grid, Z = flattened thickness) -------------------------
    x = R.ilxl_to_xy(0, xls)[0]
    y = R.ilxl_to_xy(ils, 0)[1]
    dx, dy = R.DX * C.XL_STEP, abs(R.DY) * C.IL_STEP
    box = [float(x.min() - dx / 2), float(y.min() - dy / 2), float(-(ztop + total)),
           float(x.max() + dx / 2), float(y.max() + dy / 2), float(-ztop)]
    strat = dict(nk=OBJ_NK, horizons=OBJ_HORIZONS, thickness_m=thick, ztop=ztop, box=box,
                 shape=[nil, nxl, nk], codes=OBJ_NAMES,
                 well_proportions={int(k): float(v) for k, v in props.items()})
    (out / "strat.json").write_text(json.dumps(strat, indent=2))

    # --- project copy + bridge job -----------------------------------------------------------
    src = R.ROOT / "ProjetoPetrel" / "RoncadorPetrobras"
    dst = R.ROOT / "ProjetoPetrel" / OBJ_PROJECT
    if dst.with_suffix(".ptd").exists():
        shutil.rmtree(dst.with_suffix(".ptd"))
    shutil.copy2(src.with_suffix(".pet"), dst.with_suffix(".pet"))
    shutil.copytree(src.with_suffix(".ptd"), dst.with_suffix(".ptd"))
    job = dict(action="prepare_objects", project=str(dst.with_suffix(".pet")), log=str(out / "bridge_prepare.log"),
               model_collection="FaciesGAN", grid="FaciesGAN_StratBox", box=box, cells=[nxl, nil, nk],
               facies_property="FAC_objects", wells_file=str(out / "wells.i32"), trends=trends)
    (out / "job_prepare.json").write_text(json.dumps(job, indent=1))
    print("project copy:", dst.with_suffix(".pet"))
    print("job:", out / "job_prepare.json")


if __name__ == "__main__":
    main()
