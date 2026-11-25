"""Step 9 - inputs for the Petrel simultaneous (pre-stack, angle-stack) seismic inversion.

Petrel 2023 here has the WesternGeco Simultaneous Seismic Inversion (Extensions/Schlumberger/
QIInversion, licence OCEAN_SLB_SEISINV + Petrel_FQI on the server). Its configuration (wavelets, angles,
constraints) is an inversion *case* edited in the Petrel UI; the workstep "Run simultaneous inversion
case" then runs it from a workflow, which the Ocean bridge can execute (see WORKFLOW_INVERSAO.md).

This step writes, on an inversion grid of IL/XL step INV_STEP and the native sampling, in a reservoir window:
    the angle stacks of config.INVERSION_STACKS   (from the SEG-Y, dead traces filled by the nearest live trace)
    low-frequency model         LFM_AI (km/s*g/cc), LFM_VPVS, LFM_RHO (g/cc) from the FaciesGAN
                                time cubes (time_VP/VS/RHO), low-passed (~8 Hz, ~300 m laterally)
and a bridge job loading them (time domain) into a copy of the project:
    ProjetoPetrel/RoncadorPetrobras_FaciesGAN_Inversion.pet, collection FaciesGAN_Inversion.
Run:  .venv/Scripts/python.exe petrel_bridge/run_petrel_qc.py --job faciesgan_work/inversion/job_load.json
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
from scipy import ndimage

from faciesgan_export import config as C
from faciesgan_export import readers as R
from faciesgan_export.s02_seismic import load_stack

INV = C.WORK / "inversion"
INV_STEP = 2                      # IL / XL decimation of the inversion grid (survey bins x2)
# Petrel grid profile: invert directly on the modelling grid (IL step 1, XL step 2) - no resampling
IL_STEP_INV, XL_STEP_INV = (C.IL_STEP, C.XL_STEP) if C.PETREL_GRID else (INV_STEP, INV_STEP)
INV_DT = C.SEISMIC["dt"]          # ms, native sampling of the seismic source (AVA 2005: 4 ms)
WIN_PAD = 100.0                   # ms above min(top) and below max(base) of config.RESERVOIR_INTERVAL
LFM_SIGMA_MS = 30.0               # Gaussian sigma in time: half-power ~6 Hz, the low cut of the
                                  # seismic band (0-6-75-125 Hz, Paiva 2021, sec. 6.5)
LFM_SIGMA_M = 300.0               # Gaussian sigma laterally
PROJECT = "RoncadorPetrobras_FaciesGAN_Inversion"
ANGLES = C.INVERSION_ANGLES       # nominal mean incidence angles of the inversion stacks (AVA 2005: 4)


def inv_axes():
    fw = np.load(C.WORK / "framework.npz")
    names = [str(n) for n in fw["names"]]
    hs = fw["horizons"]
    top, base = C.RESERVOIR_INTERVAL
    t0 = np.floor((np.nanmin(hs[names.index(top)]) - WIN_PAD) / 50.0) * 50.0
    t1 = np.ceil((np.nanmax(hs[names.index(base)]) + WIN_PAD) / 50.0) * 50.0
    ils = np.arange(C.IL_MIN, C.IL_MAX + 1, IL_STEP_INV)
    xls = np.arange(C.XL_MIN, C.XL_MAX + 1, XL_STEP_INV)
    ts = np.arange(t0, t1 + 1e-6, INV_DT)
    return ils, xls, ts


def stack_cube(path, ils, xls, ts):
    """Angle stack of the configured seismic source on the inversion grid (native sampling, internal TWT)."""
    return load_stack(path, ils, xls, ts, Path(path).name)[0]


def lfm_cubes(ils, xls, ts):
    """Low-frequency AI, Vp/Vs, RHO resampled from the modelling grid (IL/XL step 4, DT 4 ms)."""
    ax = np.load(C.WORK / "axes.npy", allow_pickle=True).item()
    il4, xl4, t4 = ax["il"], ax["xl"], ax["t"]
    vp = np.load(C.WORK / "time_VP.npy")
    vs = np.load(C.WORK / "time_VS.npy")
    rho = np.load(C.WORK / "time_RHO.npy")
    vs = np.where(vs > 0.05, vs, np.nan)
    raw = {"AI": vp * rho, "VPVS": vp / vs, "RHO": rho}
    del vp, vs, rho
    sig = (LFM_SIGMA_M / (abs(R.DY) * C.IL_STEP), LFM_SIGMA_M / (R.DX * C.XL_STEP), LFM_SIGMA_MS / C.DT)
    fi = (ils - il4[0]) / (il4[1] - il4[0])
    fj = (xls - xl4[0]) / (xl4[1] - xl4[0])
    fk = (ts - t4[0]) / (t4[1] - t4[0])
    for name in list(raw):
        a = raw.pop(name)
        a = a.astype(np.float32)
        bad = ~np.isfinite(a)
        if bad.any():                      # water column (VS = 0): nearest valid value below
            idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
            a = a[tuple(idx)]
        a = ndimage.gaussian_filter(a, sig, mode="nearest")
        res = np.empty((len(ils), len(xls), len(ts)), np.float32)
        J, K = np.meshgrid(fj, fk, indexing="ij")
        for i, f in enumerate(fi):
            res[i] = ndimage.map_coordinates(a, [np.full(J.shape, f), J, K], order=1, mode="nearest")
        print(f"  LFM {name}: {np.nanmin(res):.3f} .. {np.nanmax(res):.3f}", flush=True)
        yield name, res


def main():
    INV.mkdir(parents=True, exist_ok=True)
    ils, xls, ts = inv_axes()
    shape = [len(ils), len(xls), len(ts)]
    print(f"inversion grid {shape} (IL/XL step {IL_STEP_INV}/{XL_STEP_INV}, {INV_DT} ms, {ts[0]:.0f}-{ts[-1]:.0f} ms)")
    cubes = []

    def put(name, arr, template=""):
        f = INV / f"{name}.f32"
        np.ascontiguousarray(arr, dtype="<f4").tofile(f)
        cubes.append(dict(name=name, file=str(f), template=template,
                          range=[float(np.nanmin(arr)), float(np.nanmax(arr))]))

    stack_files = {}
    for s, path in C.INVERSION_STACKS.items():
        print("stack", s)
        stack_files[s] = f"FaciesGAN_{s.upper()}_{ANGLES[s]:g}deg".replace(".", "p")
        put(stack_files[s], stack_cube(path, ils, xls, ts))
    for name, arr in lfm_cubes(ils, xls, ts):
        put(f"FaciesGAN_LFM_{name}", arr, "RockDensity" if name == "RHO" else "")

    (INV / "grid.json").write_text(json.dumps(dict(il=ils.tolist(), xl=xls.tolist(), t=ts.tolist(),
                                                   angles=ANGLES, stack_files=stack_files,
                                                   seismic_source=C.SEISMIC_SOURCE), indent=0))
    if C.PETREL_GRID:                     # the inversion is the Python s10; no Petrel project copy
        print("grid:", INV / "grid.json")
        return
    src = R.ROOT / "ProjetoPetrel" / "RoncadorPetrobras"
    dst = R.ROOT / "ProjetoPetrel" / PROJECT
    if dst.with_suffix(".ptd").exists():
        shutil.rmtree(dst.with_suffix(".ptd"))
    shutil.copy2(src.with_suffix(".pet"), dst.with_suffix(".pet"))
    shutil.copytree(src.with_suffix(".ptd"), dst.with_suffix(".ptd"))
    x0, y0 = R.ilxl_to_xy(ils[0], xls[0])
    job = dict(
        project=str(dst.with_suffix(".pet")), collection="FaciesGAN_Inversion", log=str(INV / "bridge_load.log"),
        size=shape, origin=[float(x0), float(y0), -float(ts[0])],
        iv=[0.0, R.DY * IL_STEP_INV, 0.0], jv=[R.DX * XL_STEP_INV, 0.0, 0.0], kv=[0.0, 0.0, -INV_DT],
        annot_origin=[int(ils[0]), int(xls[0])], annot_step=[IL_STEP_INV, XL_STEP_INV],
        domain="time", cubes=cubes)
    (INV / "job_load.json").write_text(json.dumps(job, indent=1))
    print("job:", INV / "job_load.json")


if __name__ == "__main__":
    main()
