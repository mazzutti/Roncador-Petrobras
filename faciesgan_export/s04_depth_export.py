"""Step 4 - depth conversion and export in the FaciesGAN-Pytorch `data/` format.

Depth model: dz = VP_model * DT / 2, scaled per zone so that each zone thickness honours the
checkshots (zone scale factor interpolated laterally by IDW, 1.0 far from wells).

FaciesGAN layout (one 2D section per key, rows = depth top->bottom, cols = X west->east,
one key per inline, i.e. the X-Z plane iterated along Y):
    OUT/vp.npz, vs.npz, rho.npz, seismic.npz, wells.npz     keys xz_crossline_NNN
    OUT/facies/facies_images.npz                             key 'images' (N, H, W, 3) uint8
    OUT/stats.json                                           SEISMIC, VP, VS, RHO, Ip, Is, VP_VS
Extras (ignored by FaciesGAN): phi/sw/vsh.npz, facies4/facies7.npz, seismic_near/mid/far.npz,
    geometry.json, validation.json, cubes/*.npy (3D, il x xl x z), vtk/roncador_model.vtu (OGS)
"""

from __future__ import annotations

import argparse
import json
import shutil

import numpy as np
import pandas as pd

from faciesgan_export import config as C
from faciesgan_export import readers as R
from faciesgan_export.s03_model import PROPS, STACKS, zone_coords_cube


def idw(xw, yw, vw, xg, yg, power=2.0, smooth=500.0, default=1.0, radius=6000.0):
    if len(vw) == 0:
        return np.full(np.broadcast(xg, yg).shape, default)
    d2 = (xg[..., None] - xw) ** 2 + (yg[..., None] - yw) ** 2 + smooth ** 2
    w = d2 ** (-power / 2)
    est = (w * vw).sum(-1) / w.sum(-1)
    # blend to default far from wells
    dmin = np.sqrt(d2.min(-1))
    a = np.clip(1 - dmin / radius, 0, 1)
    return a * est + (1 - a) * default


def depth_model(ts, hs, vp, heads, ils, xls, names=None):
    """hs: (nh, nil, nxl) TWT of the horizons `names` (default: full-coverage framework)."""
    names = list(names or C.FRAMEWORK_FULL)
    nil, nxl, nt = vp.shape
    xg, yg = np.meshgrid(R.ilxl_to_xy(0, xls)[0], R.ilxl_to_xy(ils, 0)[1])
    nz_ = hs.shape[0] + 1
    # model depth at T_MIN: water velocity above seafloor
    vw = C.WATER["VP"]
    # z(T_MIN): checkshots at T_MIN interpolated (water above)
    z0w = [np.interp(ts[0], cs.Time.values, cs.TVDss.values)
           for cs in (R.read_checkshot(w.replace("_teste", "")) for w in heads.well) if cs is not None]
    z_top = float(np.median(z0w)) if z0w else vw * ts[0] / 2

    # Zone-wise scale factors s = true zone thickness / model (VP-integrated) zone thickness.
    # Zones down to config.DEPTH_MARKER_BASE are calibrated with the well markers (config.MARKER_ALIASES
    # gives the marker columns of each horizon), so horizon depths tie the wells; deeper zones without
    # markers use checkshots. Boundaries: [T_MIN, *names, T_MAX] (e.g. T_MIN, FDM, RO300_t, RO300_b, T_MAX).
    tcum = np.concatenate([[ts[0]], ts + C.DT / 2.0])
    markers = R.read_markers()
    mkeys = {R.well_key(n): n for n in markers.index}
    wells_db = pd.read_parquet(C.WORK / "wells.parquet")
    rows = []
    for _, h in heads.iterrows():
        if "inside" in heads and not h.inside:
            continue
        # column at the well's reservoir position (deviated wells drift up to ~1 km from the head)
        hil, hxl = (h.il_res, h.xl_res) if "il_res" in heads else (h.il, h.xl)
        i = int(np.clip(np.rint((hil - ils[0]) / C.IL_STEP), 0, nil - 1))
        j = int(np.clip(np.rint((hxl - xls[0]) / C.XL_STEP), 0, nxl - 1))
        if "x_res" in heads:
            h = h.copy()
            h["x"], h["y"] = h.x_res, h.y_res
        tb = np.concatenate([[ts[0]], np.clip(hs[:, i, j], ts[0], ts[-1]), [ts[-1]]])
        cum = np.concatenate([[0], np.cumsum(vp[i, j] * C.DT / 2.0)])
        zm = z_top + np.interp(tb, tcum, cum)                      # model depth of each boundary
        ztrue = np.full(len(tb), np.nan)
        ztrue[0] = z_top
        m = mkeys.get(R.well_key(h.well))
        if m is not None:
            ww = wells_db[wells_db.WELL == h.well]
            for k, name in enumerate(names):
                col = next((c for c in C.MARKER_ALIASES.get(name, [name])
                            if c in markers.columns and np.isfinite(markers.loc[m, c])), None)
                if col is not None:
                    md = float(markers.loc[m, col])
                    inside = len(ww) and ww.MD.min() <= md <= ww.MD.max()
                    ztrue[k + 1] = float(np.interp(md, ww.MD, ww.TVDSS)) if inside else md - h.kb
        src = "marker"
        cs = R.read_checkshot(h.well.replace("_teste", "")) if isinstance(h.checkshot, str) and h.checkshot else None
        for z in range(nz_):
            a, b = ztrue[z], ztrue[z + 1]
            kind = src
            if not (np.isfinite(a) and np.isfinite(b)):
                if cs is None or z <= names.index(C.DEPTH_MARKER_BASE) or tb[z + 1] > cs.Time.max():
                    continue
                a, b = np.interp([tb[z], tb[z + 1]], cs.Time.values, cs.TVDss.values)
                kind = "checkshot"
            if tb[z + 1] - tb[z] < 8:
                continue
            rows.append(dict(zone=z, x=h.x, y=h.y, src=kind, well=h.well,
                             s=(b - a) / max(zm[z + 1] - zm[z], 1e-3)))
    sf = pd.DataFrame(rows)
    sf = sf[sf.s.between(0.6, 1.6)]
    print("depth scale factors per zone:\n",
          sf.groupby(["zone", "src"]).s.describe()[["count", "mean", "std", "min", "max"]])
    Z = np.empty((nil, nxl, nt), np.float32)
    for i in range(nil):
        zsec, _ = zone_coords_cube(ts, hs[:, i, :])
        scale = np.ones((nxl, nt), np.float32)
        for z in range(nz_):
            d = sf[sf.zone == z]
            default = float(d.s.median()) if len(d) else 1.0
            s_line = idw(d.x.values, d.y.values, d.s.values, xg[i], yg[i], default=default)
            scale = np.where(zsec == z, s_line[:, None], scale)
        dz = vp[i] * C.DT / 2.0 * scale
        Z[i] = z_top + np.cumsum(dz, -1) - dz / 2
    return Z, sf


WELL_TIE_RANGE = 1500.0      # m, Gaussian range of the lateral spreading of the well depth residuals


def well_tie_correction(Z, ts, ils, xls, heads, a=WELL_TIE_RANGE):
    """Residual depth correction so the depth model honours each well's own time-depth relation.

    The zone scale factors only tie the horizon depths at the markers. Logs, however, are placed in
    time with the well's time-depth curve (KPSDM-14 tie table / checkshot + horizon tie), so between
    and below the markers the model depth of a log sample can differ from its TVDss (measured
    3-4 m on average, up to ~20 m at single wells). For every well the residual e(t) = TVDss - Z(t) is
    computed along the real well path, smoothed, held constant below the deepest log sample and
    tapered to 0 at the seafloor; it is spread laterally with a Gaussian kernel (range a) and added
    to Z, which therefore matches the wells exactly at their columns.
    """
    nil, nxl, nt = Z.shape
    wells_db = pd.read_parquet(C.WORK / "wells.parquet")
    if "TDX" not in wells_db:
        wells_db["TDX"] = False
    prof = []
    for _, h in heads.iterrows():
        if "inside" in heads and not h.inside:
            continue
        # only where the well time-depth is measured (not extrapolated beyond the table/checkshot)
        w = wells_db[(wells_db.WELL == h.well) & wells_db.TWT.notna() & wells_db.TVDSS.notna() & ~wells_db.TDX]
        i = np.rint((w.IL.values - ils[0]) / C.IL_STEP).astype(int)
        j = np.rint((w.XL.values - xls[0]) / C.XL_STEP).astype(int)
        k = np.rint((w.TWT.values - ts[0]) / C.DT).astype(int)
        ok = (i >= 0) & (i < nil) & (j >= 0) & (j < nxl) & (k >= 1) & (k < nt - 1)
        if ok.sum() < 50:
            continue
        i, j, k, w = i[ok], j[ok], k[ok], w[ok]
        # model depth at the exact sample time (linear inside the time cell)
        zk = Z[i, j, k]
        dzdt = (Z[i, j, k + 1] - Z[i, j, k - 1]) / (2 * C.DT)
        e = w.TVDSS.values - (zk + (w.TWT.values - ts[k]) * dzdt)
        d = pd.DataFrame({"k": k, "e": e, "x": w.X.values, "y": w.Y.values}).groupby("k").median()
        kk = np.arange(d.index.min(), d.index.max() + 1)
        ek = pd.Series(np.interp(kk, d.index, d.e)).rolling(5, center=True, min_periods=1).median().values
        prof.append(dict(well=h.well, k0=int(kk[0]), k1=int(kk[-1]), e=ek,
                         x=np.interp(kk, d.index, d.x), y=np.interp(kk, d.index, d.y),
                         med_abs=float(np.median(np.abs(e)))))
    if not prof:
        return Z
    print("well depth residuals before correction (median |TVDss - Z|, m):",
          {p["well"]: round(p["med_abs"], 1) for p in prof})
    xg = R.ilxl_to_xy(0, xls)[0]
    kidx = np.arange(nt)
    # full-length residual and position per well
    full = []
    for p in prof:
        e = np.empty(nt)
        e[p["k0"]:p["k1"] + 1] = p["e"]
        e[p["k1"] + 1:] = p["e"][-1]
        e[:p["k0"]] = p["e"][0] * np.clip(kidx[:p["k0"]] / max(p["k0"], 1), 0, 1) ** 2   # taper to 0 at top
        x = np.concatenate([np.full(p["k0"], p["x"][0]), p["x"], np.full(nt - p["k1"] - 1, p["x"][-1])])
        y = np.concatenate([np.full(p["k0"], p["y"][0]), p["y"], np.full(nt - p["k1"] - 1, p["y"][-1])])
        full.append((e, x, y))
    # exact interpolator: inverse-distance (power 2, 50 m smoothing) honours every well at its own
    # column; the correction fades to 0 away from the wells (Gaussian taper of the nearest distance)
    for i in range(nil):
        yl = R.ilxl_to_xy(ils[i], 0)[1]
        num = np.zeros((nxl, nt))
        den = np.zeros((nxl, nt))
        dmin2 = np.full((nxl, nt), np.inf)
        for e, x, y in full:
            if np.min((yl - y) ** 2) > (3 * a) ** 2:
                continue
            d2 = (xg[:, None] - x[None, :]) ** 2 + (yl - y[None, :]) ** 2
            wk = 1.0 / (d2 + 50.0 ** 2)
            num += wk * e[None, :]
            den += wk
            dmin2 = np.minimum(dmin2, d2)
        corr = np.where(den > 0, num / np.maximum(den, 1e-30), 0.0) * np.exp(-dmin2 / a ** 2)
        zi = Z[i] + corr.astype(np.float32)
        # keep depth strictly increasing with time
        Z[i] = np.maximum.accumulate(zi + 1e-3 * kidx[None, :], axis=-1) - 1e-3 * kidx[None, :]
    return Z


def to_depth(cube_t, Z, zg, nearest=False):
    nil, nxl, _ = cube_t.shape
    out = np.empty((nil, nxl, len(zg)), cube_t.dtype)
    for i in range(nil):
        for j in range(nxl):
            z = Z[i, j]
            if nearest:
                k = np.clip(np.searchsorted(z, zg), 1, len(z) - 1)
                k = np.where(np.abs(z[k - 1] - zg) <= np.abs(z[k] - zg), k - 1, k)     # true nearest sample
                out[i, j] = cube_t[i, j, k]
            else:
                out[i, j] = np.interp(zg, z, cube_t[i, j])
    return out


def stats(a):
    a = a[np.isfinite(a)]
    return dict(min=float(a.min()), max=float(a.max()), mean=float(a.mean()), std=float(a.std()))


def save_sections(path, cube, dtype):
    n = cube.shape[0]
    w = max(3, len(str(n - 1)))
    np.savez_compressed(path, **{f"xz_crossline_{i:0{w}d}": cube[i].T.astype(dtype) for i in range(n)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--z-top", default="seafloor",
                    help="'seafloor' = start at shallowest seafloor (default), 'full' = from 1500 ms")
    ap.add_argument("--vtu-stride", default="2,2,4", help="decimation il,xl,z for the OGS VTU")
    ap.add_argument("--depth-only", action="store_true", help="only write WORK/depth_of_time*.npy")
    args = ap.parse_args()

    ax = np.load(C.WORK / "axes.npy", allow_pickle=True).item()
    ils, xls, ts = ax["il"], ax["xl"], ax["t"]
    fw = np.load(C.WORK / "framework.npz")
    hs_all, fw_names = fw["horizons"], [str(n) for n in fw["names"]]
    # depth conversion uses only the full-coverage horizons (robust marker calibration);
    # the partial horizons are used for the time-domain modelling only
    hs = hs_all[[fw_names.index(n) for n in C.FRAMEWORK_FULL]]
    heads = pd.read_csv(C.WORK / "well_heads.csv")
    vp_t = np.load(C.WORK / "time_VP.npy")
    Z, sf = depth_model(ts, hs, vp_t, heads, ils, xls, C.FRAMEWORK_FULL)
    np.save(C.WORK / "depth_of_time_model.npy", Z)     # before the well correction (used by s01)
    Z = well_tie_correction(Z, ts, ils, xls, heads)
    np.save(C.WORK / "depth_of_time.npy", Z)
    if args.depth_only:                                 # s11 needs only the time -> depth conversion
        print("depth_of_time saved (--depth-only)")
        return

    # depth axis
    if args.z_top == "seafloor":
        tsf = hs[0]
        zsf = np.array([[np.interp(tsf[i, j], ts, Z[i, j]) for j in range(Z.shape[1])]
                        for i in range(Z.shape[0])])
        z0 = np.floor(max(zsf.min(), Z[:, :, 0].max()) / C.DZ) * C.DZ
    else:
        z0 = np.ceil(Z[:, :, 0].max() / C.DZ) * C.DZ
    z1 = np.floor(Z[:, :, -1].min() / C.DZ) * C.DZ
    zg = np.arange(z0, z1 + 1e-6, C.DZ)
    print(f"depth axis {z0:.0f}-{z1:.0f} m, nz={len(zg)}")

    out = C.OUT
    if out.exists():
        shutil.rmtree(out)
    (out / "facies").mkdir(parents=True)
    (out / "cubes").mkdir()

    cubes = {}
    for p in PROPS:
        cubes[p] = to_depth(np.load(C.WORK / f"time_{p}.npy", mmap_mode="r"), Z, zg)
        print("depth-converted", p, flush=True)
    for f in ("FAC7", "FAC4"):
        cubes[f] = to_depth(np.load(C.WORK / f"time_{f}{C.FAC_SUFFIX}.npy", mmap_mode="r"), Z, zg, nearest=True)
    seis = {}
    for s in STACKS:
        seis[s] = to_depth(np.load(C.WORK / f"seis_{s}.npy", mmap_mode="r"), Z, zg)
    full = (seis["near"] + seis["mid"] + seis["far"]) / 3.0
    norm = float(np.percentile(np.abs(full), 99.99))
    full = np.clip(full / norm, -1, 1).astype(np.float32)
    for s in STACKS:
        seis[s] = np.clip(seis[s] / norm, -1, 1).astype(np.float32)
    print("seismic normalised by", norm)

    # --- FaciesGAN core files -----------------------------------------------------------
    save_sections(out / "vp.npz", cubes["VP"], np.float64)
    save_sections(out / "vs.npz", cubes["VS"], np.float64)
    save_sections(out / "rho.npz", cubes["RHO"], np.float64)
    save_sections(out / "seismic.npz", full, np.float32)
    # extras
    save_sections(out / "phi.npz", cubes["PHI"], np.float32)
    save_sections(out / "sw.npz", cubes["SW"], np.float32)
    save_sections(out / "vsh.npz", cubes["VSH"], np.float32)
    save_sections(out / "facies4.npz", cubes["FAC4"], np.int64)
    save_sections(out / "facies7.npz", cubes["FAC7"], np.int64)
    for s in STACKS:
        save_sections(out / f"seismic_{s}.npz", seis[s], np.float32)

    # facies images (N, H, W, 3) uint8, FaciesGAN palette
    pal = np.zeros((256, 3), np.uint8)
    for k, rgb in C.FACIES4_RGB.items():
        pal[k] = rgb
    images = pal[cubes["FAC4"].astype(np.uint8)].transpose(0, 2, 1, 3)      # (nil, nz, nxl, 3)
    np.savez_compressed(out / "facies" / "facies_images.npz", images=images)

    # wells.npz: FAC4 label along each well column on its nearest section, 0 elsewhere
    S = pd.read_parquet(C.WORK / "well_samples.parquet")
    wells = np.zeros((len(ils), len(xls), len(zg)), np.int64)
    for (i, j), g in S.groupby(["I", "J"]):
        g = g[g.FAC7.notna()]
        if g.empty:
            continue
        f4 = C.facies7_to_4(g.FAC7.values, g.SW.values)
        if C.RESERVOIR_INTERVAL:      # labels outside the modelled interval -> non-reservoir, like the cubes
            top, base = (C.FRAMEWORK.index(n) for n in C.RESERVOIR_INTERVAL)
            f4[(f4 >= 0) & ((g.ZONE.values <= top) | (g.ZONE.values > base))] = 0
        zk = np.interp(ts[g.K.values], ts, Z[i, j])
        kk = np.rint((zk - zg[0]) / C.DZ).astype(int)
        ok = (kk >= 0) & (kk < len(zg)) & (f4 >= 0)
        # fill whole sample interval (one 4 ms sample spans ~1-2 depth cells)
        for k, f in zip(kk[ok], f4[ok]):
            wells[i, j, max(k - 1, 0) : k + 2] = f
    save_sections(out / "wells.npz", wells, np.int64)

    # stats.json (same keys/derivations as FaciesGAN get_global_stats)
    vp, vs, rho = cubes["VP"], cubes["VS"], cubes["RHO"]
    ip = vp * 1000.0 * rho
    is_ = vs * 1000.0 * rho
    vpvs = np.where(vs > 0, vp / np.where(vs > 0, vs, 1), 0.0)
    st = {"SEISMIC": stats(full), "VP": stats(vp), "VS": stats(vs), "RHO": stats(rho),
          "Ip": stats(ip), "Is": stats(is_), "VP_VS": stats(vpvs),
          "PHI": stats(cubes["PHI"]), "SW": stats(cubes["SW"]), "VSH": stats(cubes["VSH"])}
    (out / "stats.json").write_text(json.dumps(st, indent=2))

    # 3D cubes (il, xl, z)
    for k, v in {**cubes, "SEISMIC": full}.items():
        np.save(out / "cubes" / f"{k.lower()}.npy", v)

    # geometry / provenance
    x_axis = R.ilxl_to_xy(0, xls)[0]
    y_axis = R.ilxl_to_xy(ils, 0)[1]
    geom = dict(
        description="Roncador field model built from the Petrel project RoncadorPetrobras.pet "
                    "(wells, markers, checkshots, horizons, PSDM angle stacks).",
        section_keys="xz_crossline_NNN = X-Z section at inline il[NNN] (constant Y); "
                     "array rows = depth (top->bottom), cols = X (west->east)",
        crs="SIRGAS2000 / UTM zone 24S (MC 39W), EPSG:31984",
        il=ils.tolist(), xl=xls.tolist(), x=x_axis.tolist(), y=y_axis.tolist(),
        z_tvdss_m=dict(start=float(zg[0]), step=C.DZ, n=len(zg)),
        units=dict(VP="km/s", VS="km/s", RHO="g/cm3", PHI="frac", SW="frac", VSH="frac",
                   SEISMIC="normalised amplitude (full stack / p99.99)"),
        seismic_norm=norm,
        facies4=C.FACIES4_NAMES, facies4_rgb=C.FACIES4_RGB, facies7=C.FACIES7,
        framework_horizons=C.FRAMEWORK,
        shape_sections=[len(zg), len(xls)], n_sections=len(ils),
    )
    (out / "geometry.json").write_text(json.dumps(geom, indent=2, default=str))
    shutil.copy(C.WORK / "validation.json", out / "validation.json")

    # --- OGS / VTU via OGSTools -----------------------------------------------------------
    import ogstools as ot
    import pyvista as pv

    si, sj, sk = (int(v) for v in args.vtu_stride.split(","))
    sub = lambda a: a[::si, ::sj, ::sk]  # noqa: E731
    nx_, ny_, nz_ = sub(cubes["VP"]).shape
    grid = pv.ImageData(dimensions=(nx_ + 1, ny_ + 1, nz_ + 1),
                        spacing=(abs(R.DY) * C.IL_STEP * si, R.DX * C.XL_STEP * sj, C.DZ * sk),
                        origin=(0.0, 0.0, 0.0))
    ug = grid.cast_to_unstructured_grid()
    # map ImageData (i->il, j->xl, k->z) to real coordinates: X from xl, Y from il, Z = -depth
    pts = ug.points.copy()
    il_c = ils[0] + pts[:, 0] / abs(R.DY)
    xl_c = xls[0] + pts[:, 1] / R.DX
    X, Y = R.ilxl_to_xy(il_c, xl_c)
    ug.points = np.c_[X, Y, -(zg[0] + pts[:, 2])]
    order = lambda a: np.ascontiguousarray(sub(a).transpose(2, 1, 0)).ravel()  # noqa: E731
    for k in PROPS:
        ug.cell_data[k] = order(cubes[k]).astype(np.float64)
    ug.cell_data["SEISMIC"] = order(full).astype(np.float64)
    ug.cell_data["MaterialIDs"] = order(cubes["FAC4"]).astype(np.int32)
    ug.cell_data["FAC7"] = order(cubes["FAC7"]).astype(np.int32)
    (out / "vtk").mkdir()
    ot.mesh.save(ug, out / "vtk" / "roncador_model.vtu")
    print("VTU", ug.n_cells, "cells; OGS validate:", ot.mesh.validate(out / "vtk" / "roncador_model.vtu"))
    print("export done:", out)


if __name__ == "__main__":
    main()
