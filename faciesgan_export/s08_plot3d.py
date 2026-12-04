"""Step 8 - interactive 3D viewer of the model (self-contained HTML, plotly.js + a small control panel).

One HTML holds the model in depth (OUT/cubes, TVDss) and in time (WORK/time_*.npy, TWT); a selector switches
the vertical domain in the page. The decimated cubes are embedded once (uint8, vertical differences, gzip,
base64), the well cylinders as compact interval lists, and the slices / meshes are built in the browser:
    property on the planes   FAC4, FAC7 (25 x 25 m x 1 sample), VP, VS, RHO, PHI, SW, VSH, seismic (coarser)
    planes                   inline / crossline / depth-or-time slice, sliders on the full model grid,
                             display smoothing, water column on/off, non-reservoir transparent/white/grey
    horizons                 LTrace horizons as lines on the planes or surfaces, fixed colour or coloured by
                             the plane property, shifted up/down
    wells                    petrophysical / derived facies groups, FAC4 or FAC7 cylinders (follows the planes), names,
                             per-well comparison panel (section through the well + log tracks)
    view                     colours (click a swatch), vertical exaggeration, north arrow, camera reset

Usage:
    .venv/Scripts/python.exe -m faciesgan_export.s08_plot3d [--domains depth,twt] [--di 2 --dj 4 --dk 4]
Output: faciesgan_data/plots/facies_3d.html
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

from faciesgan_export import config as C
from faciesgan_export import readers as R

# Facies colours of the Ji-Fi / Petrel facies template (apresentacao_roncador_oficial.pdf, CENPES 2018: well tracks
# Facies_petrofisica9 / Facies_Ji_Fi22 of RO_033 and RJS_513 p. 48 / 55, section p. 41); FAC4 uses the same colours
# (non-reservoir = UNR grey, shaly = brown, brine = yellow, HC = oil green)
F7_CODES = [2, 7, 8, 9, 10, 12, 13]
F7_DISPLAY = {2: ("Areia conglomerática", "#c0309c"), 7: ("Arenito argiloso", "#9c6b1e"),
              8: ("Arenito com água (brine)", "#f8f860"), 9: ("Arenito com óleo", "#388838"),
              10: ("Arenito com gás", "#f80000"), 12: ("Não-reservatório inferior (LNR)", "#404040"),
              13: ("Não-reservatório superior (UNR)", "#8c8c8c")}
# Ji-Fi template colours (CENPES 2018) for brine / oil / gas; conglomerate, shaly sand, LNR and UNR moved apart
# (the template's red-pink vs gas red and its three olive / grey shades were hard to tell apart)
F4 = {**C.FACIES4_DISPLAY, **{k: (C.FACIES4_DISPLAY[k][0], col) for k, col in
                              ((0, "#8c8c8c"), (1, "#9c6b1e"), (2, "#f8f860"), (3, "#388838"), (4, "#8fd3f5"))}}
WATER_COL = F4[4][1]
# (file, label, kind, colorscale)
PROPS = [("fac4", "FAC4 – fácies FaciesGAN", "cat4", None),
         ("fac7", "FAC7 – fácies petrofísicas (7 classes)", "cat7", None),
         ("vp", "VP (km/s)", "num", "Viridis"),
         ("vs", "VS (km/s)", "num", "Viridis"),
         ("rho", "Densidade (g/cm³)", "num", "Viridis"),
         ("phi", "Porosidade (fração)", "num", "Viridis"),
         ("sw", "Saturação de água (fração)", "num", "Blues"),
         ("vsh", "Volume de argila (fração)", "num", "YlOrBr"),
         ("seismic", "Sísmica (amplitude normalizada)", "num", "RdBu")]
HZ_COLORS = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02", "#a6761d", "#17becf",
             "#bcbd22", "#9467bd"]


def pack(a: np.ndarray) -> str:
    return base64.b64encode(gzip.compress(np.ascontiguousarray(a).tobytes(), 6)).decode("ascii")


def facies_intervals(z, f, max_gap=2.0):
    """Run-length encode a facies log: [(ztop, zbot, code), ...] (gaps > max_gap split intervals)."""
    out = []
    if len(z) == 0:
        return out
    s = 0
    for k in range(1, len(z) + 1):
        if k == len(z) or f[k] != f[s] or z[k] - z[k - 1] > max_gap:
            zb = z[k - 1] if k == len(z) or z[k] - z[k - 1] > max_gap else z[k]
            out.append((float(z[s]), float(max(zb, z[s] + 0.5)), int(f[s])))
            s = k
    return out


def read_decimated(path, sl):
    """cube[sl] read inline by inline (contiguous blocks; strided memmap reads are very slow on disk)."""
    m = np.load(path, mmap_mode="r")
    rows = range(*sl[0].indices(m.shape[0]))
    out = np.empty((len(rows),) + m[0][sl[1:]].shape, m.dtype)
    for n, i in enumerate(rows):
        out[n] = np.asarray(m[i])[sl[1:]]
    return out


def property_blobs(sl, water, slf=None, water_f=None):
    """Each output cube decimated -> uint8 codes (+ metadata). Facies: palette index; continuous:
    0..254 linear between the 0.5 / 99.5 percentiles, 255 = water / undefined."""
    meta, blobs = [], {}
    for key, label, kind, cs in PROPS:
        cat = kind.startswith("cat")
        s_, wm = (slf, water_f) if (cat and slf is not None) else (sl, water)
        a = read_cube(key, s_)
        if a is None:
            print("  skip", key)
            continue
        if kind == "cat4":
            q = np.clip(a, 0, 3).astype(np.uint8)
            q[wm] = 4
            m = dict(classes=[F4[k][0] for k in range(5)], colors=[F4[k][1] for k in range(5)], nonres=[0])
        elif kind == "cat7":
            q = np.full(a.shape, len(F7_CODES), np.uint8)
            for n, c in enumerate(F7_CODES):
                q[a == c] = n
            q[wm] = len(F7_CODES)
            m = dict(classes=[F7_DISPLAY[c][0] for c in F7_CODES] + [F4[4][0]],
                     colors=[F7_DISPLAY[c][1] for c in F7_CODES] + [WATER_COL],
                     nonres=[F7_CODES.index(12), F7_CODES.index(13)])
        else:
            a = a.astype(np.float32)
            bad = wm | ~np.isfinite(a)
            lo, hi = (float(v) for v in np.percentile(a[~bad], [0.5, 99.5]))
            if key == "seismic":
                lo, hi = -max(abs(lo), abs(hi)), max(abs(lo), abs(hi))
            q = np.clip(np.rint((a - lo) / max(hi - lo, 1e-9) * 254), 0, 254).astype(np.uint8)
            q[bad] = 255
            m = dict(lo=lo, hi=hi, colorscale=cs, reverse=key == "seismic")
        # vertical first difference (mod 256) compresses smooth properties far better; undone in the browser
        d = q.copy()
        d[..., 1:] = (q[..., 1:].astype(np.int16) - q[..., :-1]) % 256
        blobs[key] = pack(d)
        meta.append(dict(key=key, label=label, kind=kind, d=[s.step for s in s_], n=list(q.shape), **m))
        print(f"  {key}: {len(blobs[key]) / 1e6:.1f} MB", flush=True)
    return meta, blobs


def horizon_blobs(il_d, xl_d, ils_full, xls_full):
    """LTrace horizons (internal TWT) at the decimated nodes -> TVDSS with the model's depth_of_time;
    uint16 decimetres (0 = undefined)."""
    ax = np.load(C.WORK / "axes.npy", allow_pickle=True).item()
    ts = ax["t"]
    dep = np.load(C.WORK / "depth_of_time.npy", mmap_mode="r")
    ii = np.searchsorted(ils_full, il_d)
    jj = np.searchsorted(xls_full, xl_d)
    meta, blobs = [], {}
    for n, name in enumerate(R.horizon_names()):
        try:
            t = R.load_horizon(name)[np.ix_(il_d - C.NHZ_IL0, xl_d - C.NHZ_XL0)]
        except Exception as e:                       # noqa: BLE001
            print("  skip horizon", name, e)
            continue
        kf = (t - ts[0]) / (ts[1] - ts[0])
        ok = np.isfinite(kf) & (kf >= 0) & (kf <= len(ts) - 1)
        if DOM["name"] == "twt":
            z = np.where(ok, t, np.nan).astype(np.float32)
        else:
            k0 = np.clip(np.floor(np.nan_to_num(kf)).astype(int), 0, len(ts) - 2)
            fr = np.nan_to_num(kf) - k0
            z = np.full(t.shape, np.nan, np.float32)
            for a, i in enumerate(ii):
                col = np.asarray(dep[i][jj])                   # (nj, nt)
                r = np.arange(len(jj))
                z[a] = col[r, k0[a]] * (1 - fr[a]) + col[r, k0[a] + 1] * fr[a]
            z[~ok] = np.nan
        # half-metre units (0 = undefined), difference along each row (mod 65536): compresses ~5x better
        q = np.where(np.isfinite(z), np.clip(np.rint(z * 2), 1, 65535), 0).astype(np.int64)
        d = q.copy()
        d[:, 1:] = (q[:, 1:] - q[:, :-1]) % 65536
        blobs[name] = pack(d.astype("<u2"))
        meta.append(dict(name=name, color=HZ_COLORS[n % len(HZ_COLORS)],
                         framework=name in C.FRAMEWORK, zmin=float(np.nanmin(z)), zmax=float(np.nanmax(z))))
        print(f"  horizon {name}: {DOM['zlabel']} {np.nanmin(z):.0f}-{np.nanmax(z):.0f} {DOM['zunit']}", flush=True)
    return meta, blobs


def well_data(zg):
    """Per well inside the grid, in the current domain: trajectory and facies intervals (FAC4 class index,
    FAC7 index in F7_CODES) as compact lists; the cylinders are built in the browser."""
    wells = pd.read_parquet(C.WORK / "wells.parquet")
    heads = pd.read_csv(C.WORK / "well_heads.csv")
    zc = DOM["zcol"]
    if zc == "TWT":
        wells = wells[np.isfinite(wells.TWT)].assign(TWT=wells.TWT + wells.WELL.map(tie_shifts()).fillna(0.0))
    out = {}
    r1, r4 = (lambda v: round(float(v), 1)), (lambda v: round(float(v), 4))
    for _, h in heads.sort_values("well").iterrows():
        w = wells[wells.WELL == h.well].sort_values(zc)
        if w.empty or ("inside" in heads and not h.inside):
            continue
        x, y = h.x / 1000.0, h.y / 1000.0
        pth = w.iloc[:: max(1, len(w) // 200)]
        if h.get("trajectory", False):
            px = [x, pth.X.values[0] / 1000.0] + list(pth.X.values / 1000.0) + [pth.X.values[-1] / 1000.0]
            py = [y, pth.Y.values[0] / 1000.0] + list(pth.Y.values / 1000.0) + [pth.Y.values[-1] / 1000.0]
            pz = [zg[0] - 120, zg[0]] + list(pth[zc].values) + [zg[-1]]
        else:
            px, py, pz = [x, x], [y, y], [zg[0] - 120, zg[-1]]
        d = dict(src="petrofísica" if h.get("facies", "") == "jifi" else "derivada dos perfis",
                 x=r4(x), y=r4(y), traj=[[r4(v) for v in px], [r4(v) for v in py], [r1(v) for v in pz]])
        f4 = C.facies7_to_4(w.FAC7.fillna(-1).values, w.SW.values)
        f7 = np.array([F7_CODES.index(int(c)) if c in F7_CODES else -1 for c in np.nan_to_num(w.FAC7.values, nan=-1)])
        for key, f in (("iv4", f4), ("iv7", f7)):
            ok = f >= 0
            zw, xw, yw = w[zc].values[ok], w.X.values[ok] / 1000.0, w.Y.values[ok] / 1000.0
            iv = []
            for z0, z1, code in facies_intervals(zw, f[ok]):
                m_ = (zw >= z0) & (zw <= z1)
                iv += [r4(xw[m_].mean()), r4(yw[m_].mean()), r1(z0), r1(z1), int(code)]
            d[key] = iv
        out[h.well] = d
    return out


# vertical domain of the viewer: depth (OUT/cubes, TVDss m) or time (WORK/time_*.npy, TWT ms); set in main()
DOM = dict(name="depth", zcol="TVDSS", zlabel="TVDss", zunit="m")
TWT_CUBES = {"fac4": "time_FAC4", "fac7": "time_FAC7", "vp": "time_VP", "vs": "time_VS", "rho": "time_RHO",
             "phi": "time_PHI", "sw": "time_SW", "vsh": "time_VSH"}


def cube_path(key):
    if DOM["name"] == "twt":
        return C.WORK / f"{TWT_CUBES[key]}.npy" if key in TWT_CUBES else None
    return C.OUT / "cubes" / f"{key}.npy"


def read_cube(key, sl):
    """Decimated cube of the current domain (None if missing). TWT seismic = mean of the near/mid/far stacks."""
    if DOM["name"] == "twt" and key == "seismic":
        fs = [C.WORK / f"seis_{s}.npy" for s in ("near", "mid", "far")]
        if not all(f.exists() for f in fs):
            return None
        return sum(read_decimated(f, sl).astype(np.float32) for f in fs) / 3.0
    f = cube_path(key)
    return read_decimated(f, sl) if f is not None and f.exists() else None


def water_mask(sl):
    if DOM["name"] == "twt":
        v = read_decimated(C.WORK / "time_VS.npy", sl)
        return ~np.isfinite(v) | (v <= 0.05)
    return read_decimated(C.OUT / "cubes" / "vs.npy", sl) <= 0.0


def tie_shifts():
    """Accepted synthetic-tie shifts (ms) per well, as in s15 (TWT of the wells as used by the model)."""
    f = C.WORK / "well_ties.csv"
    if not f.exists():
        return {}
    d = pd.read_csv(f)
    return dict(zip(d.well, np.where(d.accepted, d.shift_ms, 0.0))) if "accepted" in d else {}


LOGS = [("VP", "vp", "VP (km/s)"), ("VS", "vs", "VS (km/s)"), ("RHO", "rho", "ρ (g/cm³)"),
        ("PHI", "phi", "φ"), ("SW", "sw", "Sw"), ("VSH", "vsh", "Vsh")]


def well_compare(zg):
    """Per well inside the grid: the FAC4 section through the well (same as docs/figs/pocos_fac4_mosaico.png,
    s15._well_section) and log tracks along the path, well log vs the cube cell of each sample."""
    from faciesgan_export import s15_doc_figures as D
    c = D.load_common()
    w, inside, _ = D._wells_for_framework(c)
    extra = [k for k, _, _ in LOGS if k not in w.columns]
    logs = pd.read_parquet(C.WORK / "wells.parquet", columns=["WELL", "MD"] + extra)
    w = w.merge(logs.drop_duplicates(["WELL", "MD"]), on=["WELL", "MD"], how="left")
    fac = np.load(cube_path("fac4"), mmap_mode="r")
    fac7 = np.load(cube_path("fac7"), mmap_mode="r")
    if DOM["name"] == "twt":
        # vertical coordinate = TWT: the well 'TVDSS' column carries the (tie-shifted) TWT and the
        # time->depth map of the horizons is the identity
        w = w.assign(TVDSS=w.TWT)

        class _TimeZ:
            def __getitem__(self, idx):
                return np.broadcast_to(np.asarray(c["ts"], float), (len(idx[0]), len(c["ts"])))
        Z = _TimeZ()
    else:
        Z = np.load(C.WORK / "depth_of_time.npy", mmap_mode="r")
    i7 = np.full(256, 255, np.uint8)                              # Ji-Fi code -> index in F7_CODES
    for n, c7 in enumerate(F7_CODES):
        i7[c7] = n
    cubes = {f: np.load(cube_path(f), mmap_mode="r") for _, f, _ in LOGS}
    ils, xls = c["ils"], c["xls"]
    out = {}
    r3 = lambda a, n=3: [None if not np.isfinite(v) else round(float(v), n) for v in a]
    for name in sorted(n for n in w.WELL.unique() if bool(inside.get(n, False))):
        g = w[w.WELL == name]
        d = D._well_section(c, g, fac, Z, zg)
        if d is None:
            continue
        sec = np.where(np.isfinite(d["sec"]), d["sec"], 255).astype(np.uint8)       # (ns, nz)
        st = max(1, len(d["sw"]) // 600)
        d7 = D._well_section(c, g, fac7, Z, zg)                    # same geometry, FAC7 cube
        s7 = d7["sec"]
        sec7 = np.where(np.isfinite(s7), i7[np.clip(np.nan_to_num(s7), 0, 255).astype(int)], 255).astype(np.uint8)
        # FAC7 of the well along the drawn path (same samples as s15._well_section)
        gp = g[np.isfinite(g.TVDSS)].sort_values("MD")
        lab_ = gp[gp.F4 >= 0]
        ref_ = lab_ if len(lab_) > 5 else gp
        gp = gp[(gp.TVDSS >= ref_.TVDSS.min() - 120) & (gp.TVDSS <= ref_.TVDSS.max() + 120)]
        f7path = [int(i7[int(v)]) if np.isfinite(v) and int(v) in F7_CODES else -1 for v in gp.FAC7.values[::st]]
        # log tracks: samples of the section window, every ~1 m
        gw = g[np.isfinite(g.TVDSS) & (g.TVDSS >= d["z"][0]) & (g.TVDSS <= d["z"][-1])].sort_values("TVDSS")
        gw = gw.iloc[:: max(1, len(gw) // 700)]
        wi, wj = R.xy_to_ilxl(gw.X.values, gw.Y.values)
        wi = np.rint((wi - ils[0]) / C.IL_STEP).astype(int)
        wj = np.rint((wj - xls[0]) / C.XL_STEP).astype(int)
        wk = np.rint((gw.TVDSS.values - zg[0]) / (zg[1] - zg[0])).astype(int)
        v = (wi >= 0) & (wi < len(ils)) & (wj >= 0) & (wj < len(xls)) & (wk >= 0) & (wk < len(zg))
        cell = lambda cube: np.array([float(cube[a, b, k]) if ok else np.nan for a, b, k, ok in zip(wi, wj, wk, v)])
        tr = dict(z=r3(gw.TVDSS.values, 1), f4w=[int(x) for x in gw.F4.values],
                  f4c=[int(x) if np.isfinite(x) else -1 for x in cell(fac)],
                  f7w=[int(i7[int(x)]) if np.isfinite(x) and int(x) in F7_CODES else -1 for x in gw.FAC7.values],
                  f7c=[int(i7[int(x)]) if np.isfinite(x) and int(x) in F7_CODES else -1 for x in cell(fac7)])
        for k, f, _ in LOGS:
            tr[k + "_w"] = r3(gw[k].values)
            tr[k + "_c"] = r3(cell(cubes[f]))
        out[name] = dict(s=r3(d["s"], 1), z=r3(d["z"], 1), sec=pack(sec), ns=int(sec.shape[0]), nz=int(sec.shape[1]),
                         hz={n: r3(v_, 1) for n, v_ in d["hz"].items()}, sw=r3(d["sw"][::st], 1), tz=r3(d["tz"][::st], 1),
                         f4=[int(x) for x in d["f4"][::st]], sec7=pack(sec7), f7=f7path, acc=None if not np.isfinite(d["acc"]) else round(d["acc"], 3),
                         n_lab=d["n_lab"], az=round(float(d["az"])), perp=round(d["perp"]), tracks=tr,
                         x=float(np.nanmean(gw.X)) / 1000.0, y=float(np.nanmean(gw.Y)) / 1000.0)
        print(f"  well {name}: FAC4 match {d['acc']:.2f}", flush=True)
    return out


def prob_blobs(sl, water, zg):
    """Posterior probability of each FAC7 class (s11, WORK/time_FACP.npy, uint8 x 255) on the decimated grid of
    the current domain, only inside the modelled interval (config.RESERVOIR_INTERVAL); 0..254 = 0..1, 255 =
    outside / water. Depth: each class interpolated along depth_of_time, trace by trace."""
    f = C.WORK / "time_FACP.npy"
    if not f.exists():
        print("  skip facies probabilities (no time_FACP.npy)")
        return [], {}
    classes = [int(c) for c in np.load(C.WORK / "facp_classes.npy")]
    fp = np.load(f, mmap_mode="r")
    tax = np.load(C.WORK / "axes.npy", allow_pickle=True).item()
    ts, ils, xls = np.asarray(tax["t"], float), np.asarray(tax["il"]), np.asarray(tax["xl"])
    rows = list(range(*sl[0].indices(fp.shape[0])))
    cols = np.arange(fp.shape[1])[sl[1]]
    zd = np.asarray(zg, float)[sl[2]]
    ht, hb = (R.load_horizon(n)[np.ix_(ils[rows] - C.NHZ_IL0, xls[cols] - C.NHZ_XL0)] for n in C.RESERVOIR_INTERVAL)
    twt = DOM["name"] == "twt"
    dep = None if twt else np.load(C.WORK / "depth_of_time.npy", mmap_mode="r")
    nc = len(classes)
    q = np.full((len(rows), len(cols), len(zd), nc), 255, np.uint8)
    for a, i in enumerate(rows):
        P = np.asarray(fp[i])[cols].astype(np.float32) / 255.0          # (nj, nt, nc)
        if twt:
            v = P[:, sl[2], :]
            T = np.broadcast_to(zd, v.shape[:2])
        else:
            Z = np.asarray(dep[i])[cols]
            v = np.empty((len(cols), len(zd), nc), np.float32)
            T = np.empty((len(cols), len(zd)))
            for j in range(len(cols)):
                T[j] = np.interp(zd, Z[j], ts, left=np.nan, right=np.nan)
                for c in range(nc):
                    v[j, :, c] = np.interp(zd, Z[j], P[j, :, c])
        with np.errstate(invalid="ignore"):
            inside = (T >= ht[a][:, None]) & (T <= hb[a][:, None])
        qa = np.clip(np.rint(v * 254), 0, 254).astype(np.uint8)
        qa[~inside] = 255
        q[a] = qa
    q[water] = 255
    meta, blobs = [], {}
    for c, code in enumerate(classes):
        if code not in F7_DISPLAY:
            continue
        key = f"p{code}"
        a = np.ascontiguousarray(q[..., c])
        d = a.copy()
        d[..., 1:] = (a[..., 1:].astype(np.int16) - a[..., :-1]) % 256
        blobs[key] = pack(d)
        meta.append(dict(key=key, label=f"P({F7_DISPLAY[code][0]}) – probabilidade s11", kind="num", prob=True,
                         f7=F7_CODES.index(code) if code in F7_CODES else -1, cname=F7_DISPLAY[code][0],
                         d=[s.step for s in sl], n=list(a.shape), lo=0.0, hi=1.0, colorscale="Jet", reverse=False))
        print(f"  {key}: {len(blobs[key]) / 1e6:.1f} MB", flush=True)
    return meta, blobs


def build_domain(name, a, geom, il, xl, xs, ys, il_h, xl_h):
    """Everything of one vertical domain: cubes, horizons, wells, well comparison and axis metadata."""
    twt = name == "twt"
    DOM.update(name=name, zcol="TWT" if twt else "TVDSS", zlabel="TWT" if twt else "TVDss", zunit="ms" if twt else "m")
    if twt:
        tax = np.load(C.WORK / "axes.npy", allow_pickle=True).item()
        assert list(tax["il"]) == list(il) and list(tax["xl"]) == list(xl), "time and depth grids differ"
        zg = np.asarray(tax["t"], float)
    else:
        zax = geom["z_tvdss_m"]
        zg = zax["start"] + zax["step"] * np.arange(zax["n"])
    step = float(zg[1] - zg[0])
    print(f"== domain {name}: {DOM['zlabel']} {zg[0]:.0f}-{zg[-1]:.0f} {DOM['zunit']}", flush=True)
    sl = (slice(None, None, a.di), slice(None, None, a.dj), slice(None, None, a.dk))
    slf = (slice(None, None, a.fdi), slice(None, None, a.fdj), slice(None, None, a.fdk))
    wm = water_mask(sl)
    pmeta, pblobs = property_blobs(sl, wm, slf, water_mask(slf))
    m2, b2 = prob_blobs(sl, wm, zg)
    pmeta += m2
    pblobs.update(b2)
    hmeta, hblobs = horizon_blobs(il_h, xl_h, il, xl)
    wells = well_data(zg)
    wcomp = well_compare(zg)
    zrange = float(zg[-1] - zg[0]) / 1000.0
    zt = np.arange(np.ceil(zg[0] / 500.0) * 500.0, zg[-1] + 1e-6, 500.0)
    U = DOM["zunit"]
    meta = dict(name=name, zlabel=DOM["zlabel"], zunit=U, zdefault=3500.0 if twt else 3000.0, gz=zg.tolist(),
                props=pmeta, hz=[h["name"] for h in hmeta], aspectz=zrange / float(np.ptp(ys)),
                zrange=[-float(zg[-1]), -float(zg[0]) + 260.0], ztick=[float(v) for v in zt],
                note=f"Fácies a cada {a.fdi} inlines, {a.fdj} crosslines e {a.fdk * step:.0f} {U}; demais "
                     f"propriedades a cada {a.di} inlines, {a.dj} crosslines e {a.dk * step:.0f} {U}. "
                     f"Eixos e planos em inline/crossline do Petrel (padrão) ou X/Y UTM.")
    return meta, pblobs, hblobs, wells, wcomp, hmeta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.OUT / "plots" / "facies_3d.html"))
    ap.add_argument("--domains", default="twt,depth", help="vertical domains in the page; the first is shown at start (twt, depth)")
    ap.add_argument("--title", default="Roncador – modelo FaciesGAN")
    ap.add_argument("--well-radius", type=float, default=50.0, help="well cylinder radius in metres")
    ap.add_argument("--zoom", type=float, default=0.62, help="camera distance factor (smaller = closer)")
    ap.add_argument("--di", type=int, default=2, help="inline decimation (continuous properties)")
    ap.add_argument("--dj", type=int, default=4, help="crossline decimation")
    ap.add_argument("--dk", type=int, default=4, help="vertical decimation (samples)")
    ap.add_argument("--fdi", type=int, default=2, help="inline decimation of the facies cubes and horizons")
    ap.add_argument("--fdj", type=int, default=2, help="crossline decimation of the facies cubes and horizons")
    ap.add_argument("--fdk", type=int, default=1, help="vertical decimation of the facies cubes")
    a = ap.parse_args()
    domains = [d.strip() for d in a.domains.split(",") if d.strip()]

    geom = json.loads((C.OUT / "geometry.json").read_text())
    il, xl = np.array(geom["il"]), np.array(geom["xl"])
    xs, ys = np.asarray(geom["x"]) / 1000.0, np.asarray(geom["y"]) / 1000.0
    il_h, xl_h = il[::a.fdi], xl[::a.fdj]                 # horizons on the facies grid
    x_h, y_h = xs[::a.fdj], ys[::a.fdi]

    dmeta, PB, HB, WD, WC, hz_all, wsrc = {}, {}, {}, {}, {}, {}, {}
    for d in domains:
        m, pb, hb, wd, wc, hm = build_domain(d, a, geom, il, xl, xs, ys, il_h, xl_h)
        dmeta[d], PB[d], HB[d], WD[d], WC[d] = m, pb, hb, wd, wc
        for h in hm:
            hz_all.setdefault(h["name"], h)
        for n, w in wd.items():
            wsrc.setdefault(n, w["src"])

    # traces: 0-2 planes, one surface per horizon, 3 for the north arrow (all filled in the browser);
    # the wells and the horizon lines are added by the page
    xr, yr = float(np.ptp(xs)), float(np.ptp(ys))
    p0 = dict(x=[[float(xs[0])]], y=[[float(ys[0])]], z=[[-1000.0]])
    plane = dict(**p0, surfacecolor=[[0]], showscale=False, hoverinfo="skip",
                 lighting=dict(ambient=1.0, diffuse=0.0, specular=0.0))
    traces = [go.Surface(name=n, **plane) for n in ("inline", "crossline", "fatia")]
    hmeta = []
    for n, (name, h) in enumerate(hz_all.items()):
        hmeta.append(dict(name=name, color=h["color"], framework=h["framework"], trace=len(traces)))
        traces.append(go.Surface(**p0, surfacecolor=[[0]], visible=False, colorscale=[[0, h["color"]], [1, h["color"]]],
                                 showscale=False, opacity=0.7, name=name,
                                 lighting=dict(ambient=0.8, diffuse=0.4, specular=0.05)))
    xa = float(xs.min()) + 0.07 * xr
    y0, y1 = float(ys.max()) - 0.26 * yr, float(ys.max()) - 0.06 * yr
    hw, hl = 0.035 * xr, 0.06 * yr
    north = [len(traces), len(traces) + 1, len(traces) + 2]
    traces.append(go.Scatter3d(x=[xa, xa], y=[y0, y1 - hl], z=[0, 0], mode="lines",
                               line=dict(color="#c0392b", width=9), hoverinfo="skip", showlegend=False))
    traces.append(go.Mesh3d(x=[xa - hw, xa + hw, xa], y=[y1 - hl, y1 - hl, y1], z=[0, 0, 0], i=[0], j=[1], k=[2],
                            color="#c0392b", opacity=1.0, flatshading=True, hoverinfo="skip", showlegend=False,
                            lighting=dict(ambient=1.0, diffuse=0.0, specular=0.0)))
    traces.append(go.Scatter3d(x=[xa], y=[y1 + 0.04 * yr], z=[0], mode="text", text=["<b>N</b>"],
                               textfont=dict(size=20, color="#c0392b"), hoverinfo="skip", showlegend=False))

    ar = dict(x=xr / yr, y=1.0)
    d0 = dmeta[domains[0]]
    fig = go.Figure(traces)
    fig.update_layout(
        uirevision="keep", margin=dict(l=0, r=0, t=0, b=0), showlegend=False,
        # fixed box = grid extent: the scene must not re-fit to whatever is visible (hidden wells, horizons)
        scene=dict(xaxis=dict(title="X UTM (km)", range=[float(xs.min()), float(xs.max())], autorange=False),
                   yaxis=dict(title="Y UTM (km)", range=[float(ys.min()), float(ys.max())], autorange=False),
                   zaxis=dict(title="", range=d0["zrange"], autorange=False),
                   aspectmode="manual", aspectratio=dict(**ar, z=2.0 * d0["aspectz"]),
                   camera=dict(eye=dict(x=a.zoom * 1.6, y=a.zoom * -1.6, z=a.zoom * 0.55),
                               center=dict(x=0, y=0, z=-0.07)), uirevision="keep"))
    meta = dict(title=a.title, ni=len(il_h), nj=len(xl_h), x=x_h.round(5).tolist(), y=y_h.round(5).tolist(),
                horizons=hmeta, wells=[dict(name=n, src=s) for n, s in sorted(wsrc.items())],
                nonres_color=F4[0][1], interval=list(C.RESERVOIR_INTERVAL),
                logs=[dict(key=k, label=l) for k, _, l in LOGS], aspect=ar, north=north,
                d0=[a.fdi, a.fdj], gx=xs.round(5).tolist(), gy=ys.round(5).tolist(), gil=il.tolist(), gxl=xl.tolist(),
                petrel=[C.PETREL_IL0, C.PETREL_IL_REF, C.PETREL_XL0, C.PETREL_XL_REF], well_r=a.well_radius / 1000.0,
                domains=domains, dom=dmeta, framework=list(C.FRAMEWORK))
    html = (TEMPLATE.replace("%%TITLE%%", a.title)
            .replace("%%PLOTLY%%", get_plotlyjs())
            .replace("%%FIG%%", fig.to_json())
            .replace("%%META%%", json.dumps(meta, ensure_ascii=False))
            .replace("%%PBLOBS%%", json.dumps(PB))
            .replace("%%HBLOBS%%", json.dumps(HB))
            .replace("%%WELLS%%", json.dumps(WD, ensure_ascii=False))
            .replace("%%WCOMP%%", json.dumps(WC, ensure_ascii=False)))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print("saved", out, f"{out.stat().st_size / 1e6:.1f} MB")


TEMPLATE = r"""<!doctype html>
<html lang="pt-BR"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>%%TITLE%%</title>
<style>
:root { --bg:#e9edf1; --panel:#ffffff; --soft:#f5f7f9; --fg:#1c252c; --muted:#66737c; --line:#dde3e8;
  --accent:#0f6378; --accent-soft:#e3f0f3; --shadow:0 1px 2px #0000000d, 0 2px 10px #0000000a; --pw:340px; }
* { box-sizing:border-box; }
html, body { margin:0; height:100%; background:var(--bg); color:var(--fg); font:13.5px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
#app { display:flex; height:100vh; overflow:hidden; }
#panel { width:var(--pw); flex:none; overflow-y:auto; background:var(--soft); border-right:1px solid var(--line);
  padding:0 12px 28px; scrollbar-width:thin; transition:margin-left .2s ease; }
#app.collapsed #panel { margin-left:calc(-1 * var(--pw)); }
#phead { position:sticky; top:0; z-index:4; background:var(--soft); margin:0 -12px 4px; padding:12px 14px 10px;
  border-bottom:1px solid var(--line); box-shadow:0 2px 6px #0000000a; }
#phead .glob { display:grid; grid-template-columns:1fr 1fr; gap:8px; margin-top:8px; }
#phead .glob .row { margin:0; }
#phead .tools { display:flex; justify-content:space-between; margin-top:8px; font-size:12px; color:var(--muted); }
#phead .tools a { color:var(--accent); text-decoration:none; cursor:pointer; }
#phead .tools a:hover { text-decoration:underline; }
h1 { font-size:15px; margin:0; letter-spacing:.1px; }
.note { color:var(--muted); font-size:12px; margin:0 0 8px; }
details { background:var(--panel); border:1px solid var(--line); border-radius:9px; margin:8px 0; padding:0 12px; box-shadow:var(--shadow); }
details[open] { padding-bottom:8px; }
summary { list-style:none; font-weight:600; cursor:pointer; padding:9px 0; display:flex; align-items:center; gap:8px; user-select:none; }
summary::-webkit-details-marker { display:none; }
summary::after { content:''; margin-left:auto; width:7px; height:7px; border-right:2px solid var(--muted); border-bottom:2px solid var(--muted);
  transform:rotate(-45deg); transition:transform .15s; }
details[open] > summary { border-bottom:1px solid var(--line); margin-bottom:6px; }
details[open] > summary::after { transform:rotate(45deg); }
summary:hover { color:var(--accent); }
summary .ico { width:20px; height:20px; border-radius:5px; background:var(--accent-soft); color:var(--accent); display:inline-flex;
  align-items:center; justify-content:center; font-size:12px; flex:none; }
label { display:flex; align-items:center; gap:7px; margin:5px 0; cursor:pointer; }
select { width:100%; padding:5px 8px; font:inherit; font-size:13px; color:var(--fg); background:#fff; border:1px solid var(--line); border-radius:6px; cursor:pointer; }
select:hover { border-color:#b9c4cc; }
select:focus-visible, input:focus-visible, button:focus-visible { outline:2px solid var(--accent); outline-offset:1px; }
input[type=checkbox], input[type=range] { accent-color:var(--accent); }
input[type=range] { width:100%; margin:4px 0 0; cursor:pointer; }
.row { margin:8px 0; }
.row .lab { display:flex; justify-content:space-between; gap:8px; font-size:12.5px; color:#3a464e; }
.row .val, label .val { color:var(--muted); font-variant-numeric:tabular-nums; font-size:12px; }
.plane { padding:6px 0 8px; border-bottom:1px dashed var(--line); }
.plane:last-of-type { border-bottom:none; }
.plane label { margin:0 0 4px; } .plane label .val { margin-left:auto; }
.stepper { display:grid; grid-template-columns:24px 1fr 24px 78px; gap:5px; align-items:center; }
.stepper input[type=range] { margin:0; }
.stepper button { height:24px; padding:0; font-size:10px; border:1px solid var(--line); background:#fff; border-radius:5px; cursor:pointer; color:var(--muted); }
.stepper button:hover { border-color:var(--accent); color:var(--accent); }
.num { width:100%; padding:3px 5px; font:inherit; font-size:12.5px; font-variant-numeric:tabular-nums; border:1px solid var(--line); border-radius:5px; }
.unit { font-size:11px; color:var(--muted); }
.legend { display:grid; grid-template-columns:14px 1fr; gap:4px 8px; align-items:center; font-size:12.5px; margin:6px 0; }
.sw { width:14px; height:14px; border:1px solid #0003; border-radius:3px; }
.btns { display:flex; gap:6px; margin:6px 0; }
.btns button { flex:1; font:inherit; font-size:12.5px; padding:6px; border:1px solid var(--line); background:#fff; border-radius:6px; cursor:pointer; color:var(--fg); }
.btns button:hover { border-color:var(--accent); color:var(--accent); }
.btns button.primary { background:var(--accent); border-color:var(--accent); color:#fff; font-weight:600; }
.btns button.primary:hover { filter:brightness(1.12); color:#fff; }
.chips { display:flex; flex-wrap:wrap; gap:4px; margin:6px 0; }
.chip { border:1px solid var(--line); border-radius:10px; padding:1px 8px; font-size:12px; cursor:pointer; background:var(--soft); }
.chip:hover { border-color:#c0392b; text-decoration:line-through; }
#wells { max-height:300px; overflow-y:auto; font-size:12.5px; scrollbar-width:thin; }
#wells .wgrp { margin:6px 0 2px; font-weight:600; font-size:12.5px; }
#wells .wlist { columns:2; column-gap:10px; }
#wells .wlist label { margin:2px 0; break-inside:avoid; }
.hz-sw { width:12px; height:12px; border-radius:3px; flex:none; }
.pick { cursor:pointer; } .pick:hover { outline:2px solid var(--accent); outline-offset:1px; }
#plot { flex:1; min-width:0; position:relative; display:flex; flex-direction:column; background:#fff; }
#ovl { position:absolute; top:10px; left:10px; z-index:6; display:flex; gap:6px; }
#ovl button { height:30px; min-width:30px; padding:0 9px; font:inherit; font-size:12.5px; border:1px solid var(--line); border-radius:7px;
  background:#ffffffe6; box-shadow:var(--shadow); cursor:pointer; color:var(--fg); }
#ovl button:hover { border-color:var(--accent); color:var(--accent); }
#ovl .grp { display:flex; } #ovl .grp button { border-radius:0; margin-left:-1px; } #ovl .grp button:first-child { border-radius:7px 0 0 7px; margin-left:0; }
#ovl .grp button:last-child { border-radius:0 7px 7px 0; }
.bpanel { display:none; flex:none; border-top:1px solid var(--line); background:var(--panel); flex-direction:column; position:relative; box-shadow:0 -2px 8px #0000000d; }
#wpanel { height:48vh; } #fpanel { height:46vh; } #npanel { height:50vh; }
.grip { height:7px; cursor:ns-resize; flex:none; display:flex; justify-content:center; align-items:center; }
.grip::before { content:''; width:44px; height:3px; border-radius:2px; background:#c5ced5; }
.grip:hover::before { background:var(--accent); }
.bhead { display:flex; justify-content:space-between; align-items:center; gap:10px; padding:2px 12px 4px; font-size:13px; }
.bhead button { border:none; background:none; font-size:20px; line-height:1; cursor:pointer; color:var(--muted); border-radius:5px; padding:0 6px; }
.bhead button:hover { background:var(--soft); color:#c0392b; }
#wbody { flex:1; display:flex; min-height:0; }
#wsec { flex:1.3; min-width:0; } #wtracks { flex:1; min-width:0; }
#fsec, #nmap { flex:1; min-height:0; }
#busy { position:absolute; top:12px; left:50%; transform:translateX(-50%); background:#1c252ce6; color:#fff; padding:6px 14px 6px 34px;
  border-radius:16px; font-size:12.5px; display:none; z-index:7; box-shadow:var(--shadow); }
#busy::before { content:''; position:absolute; left:12px; top:50%; width:12px; height:12px; margin-top:-7px; border:2px solid #fff6;
  border-top-color:#fff; border-radius:50%; animation:spin .8s linear infinite; }
@keyframes spin { to { transform:rotate(360deg); } }
#cpop { display:none; position:fixed; z-index:20; background:var(--panel); border:1px solid var(--line); border-radius:8px;
  box-shadow:0 6px 24px #0003; padding:10px; width:212px; }
.cp-grid { display:grid; grid-template-columns:repeat(8, 1fr); gap:4px; }
.cp-sw { width:20px; height:20px; border:1px solid #0003; border-radius:3px; cursor:pointer; padding:0; }
.cp-sw:hover { outline:2px solid var(--accent); outline-offset:1px; }
.cp-row { display:flex; gap:6px; margin-top:8px; align-items:center; }
#cp-native { width:34px; height:26px; padding:0; border:1px solid var(--line); border-radius:4px; background:none; cursor:pointer; }
#cp-hex { flex:1; min-width:0; font:12px ui-monospace, monospace; padding:4px; border:1px solid var(--line); border-radius:4px; }
#cp-ok { font:inherit; font-size:12px; font-weight:600; padding:4px 12px; border:1px solid var(--accent); background:var(--accent); color:#fff; border-radius:6px; cursor:pointer; }
#cp-hex, #cp-native { border-radius:6px !important; }
.links { display:flex; flex-wrap:wrap; gap:4px; margin:5px 0; }
.links a { font-size:11.5px; padding:2px 9px; border:1px solid var(--line); border-radius:10px; color:var(--accent); text-decoration:none; background:#fff; }
.links a:hover { border-color:var(--accent); background:var(--accent-soft); }
#fhz { border:1px solid var(--line); border-radius:6px; padding:2px 8px; background:var(--soft); scrollbar-width:thin; }
#fhz label { margin:3px 0; }
#readout { position:absolute; top:48px; left:10px; z-index:6; display:none; pointer-events:none; background:#ffffffeb;
  border:1px solid var(--line); border-radius:8px; box-shadow:var(--shadow); padding:6px 10px; font-size:12.5px; line-height:1.5;
  font-variant-numeric:tabular-nums; max-width:330px; }
#readout .sw { display:inline-block; width:11px; height:11px; vertical-align:-1px; margin-right:5px; }
#flegend { position:absolute; bottom:12px; left:10px; z-index:5; display:none; background:#ffffffe6; border:1px solid var(--line);
  border-radius:8px; box-shadow:var(--shadow); padding:6px 10px; font-size:12px; max-width:260px; }
#flegend .legend { margin:4px 0 0; font-size:12px; }
#app.collapsed #flegend.has { display:block; }
@media (max-width:760px) { #app { flex-direction:column; height:auto; overflow:visible; } #panel { width:100%; border-right:none; border-bottom:1px solid var(--line); }
  #app.collapsed #panel { display:none; } #plot { height:80vh; } }
</style>
<script>%%PLOTLY%%</script>
</head><body>
<div id="app">
<div id="panel">
  <div id="phead"><h1>%%TITLE%%</h1>
    <div class="glob">
  <div class="row"><div class="lab"><span>Vertical</span></div>
    <select id="domain"></select></div>
  <div class="row"><div class="lab"><span>Horizontal</span></div>
    <select id="axmode"><option value="ilxl">IL / XL (Petrel)</option><option value="utm">X / Y UTM</option></select></div>
    </div>
    <div class="tools"><span><a id="xall">expandir tudo</a> · <a id="xnone">recolher tudo</a></span><span title="atalhos de teclado">P painel · R câmera</span></div></div>
  <details open><summary><span class="ico">◧</span>Propriedade</summary>
    <div class="row"><select id="prop"></select></div>
    <div class="row" id="nrrow"><div class="lab"><span>Não-reservatório</span></div>
      <select id="nr"><option value="none">transparente (só reservatório)</option><option value="white">branco</option><option value="gray" selected>cinza</option></select></div>
    <div class="row" id="nmrow"><div class="lab"><span>Fora do intervalo modelado</span></div>
      <select id="nm"><option value="color">cor própria (não modelado)</option><option value="none">transparente</option></select></div>
    <div id="legend" class="legend"></div>
  </details>
  <details open><summary><span class="ico">▦</span>Planos</summary>
    <div class="plane"><label><input type="checkbox" id="on0" checked> <b>Inline</b><span class="val" id="v0"></span></label>
      <div class="stepper"><button data-a="0" data-d="-1" title="anterior (Shift: 10)">◀</button><input type="range" id="s0"><button data-a="0" data-d="1" title="próximo (Shift: 10)">▶</button><input type="number" class="num" id="n0" title="digite o número e tecle Enter"></div></div>
    <div class="plane"><label><input type="checkbox" id="on1" checked> <b>Crossline</b><span class="val" id="v1"></span></label>
      <div class="stepper"><button data-a="1" data-d="-1" title="anterior (Shift: 10)">◀</button><input type="range" id="s1"><button data-a="1" data-d="1" title="próximo (Shift: 10)">▶</button><input type="number" class="num" id="n1" title="digite o número e tecle Enter"></div></div>
    <div class="plane"><label><input type="checkbox" id="on2" checked> <b><span id="on2lab">Fatia em profundidade</span> <span class="unit" id="zlab">TVDss</span></b><span class="val" id="v2"></span></label>
      <div class="stepper"><button data-a="2" data-d="-1" title="anterior (Shift: 10)">◀</button><input type="range" id="s2"><button data-a="2" data-d="1" title="próximo (Shift: 10)">▶</button><input type="number" class="num" id="n2" title="digite o número e tecle Enter"></div></div>
    <div class="row"><div class="lab"><span>Suavizar planos (só a exibição)</span></div>
      <select id="smooth"><option value="0">nenhuma</option><option value="1" selected>leve (3×3 células)</option><option value="2">forte (5×5 células)</option></select></div>
    <label><input type="checkbox" id="water" checked> Mostrar coluna d'água <span class="note" style="margin:0">(fácies)</span></label>
    <div class="row"><div class="lab"><span>Opacidade dos planos</span><span class="val" id="vop"></span></div><input type="range" id="op" min="10" max="100" step="5" value="80"></div>
  </details>
  <details><summary><span class="ico">≋</span>Horizontes</summary>
    <div class="row"><div class="lab"><span>Mostrar como</span></div>
      <select id="hzmode"><option value="lines">linhas nos planos inline / crossline</option><option value="surf">superfícies</option></select></div>
    <div class="row"><div class="lab"><span>Colorir por</span></div>
      <select id="hzcolor"><option value="fixed">cor fixa de cada horizonte</option><option value="prop">propriedade dos planos (fácies, VP, …) no horizonte</option></select></div>
    <div class="row" id="hzoffrow"><div class="lab"><span>Deslocar horizontes (↑ sobe · ↓ desce)</span><span class="val" id="vhzoff">0 m</span></div>
      <input type="range" id="hzoff" min="-300" max="300" step="5" value="0">
      <div class="btns"><button id="hzup">▲ 5</button><button id="hz0">zerar</button><button id="hzdn">▼ 5</button></div></div>
    <div id="hz"></div>
    <div class="row"><div class="lab"><span>Opacidade dos horizontes</span><span class="val" id="vhop"></span></div><input type="range" id="hop" min="10" max="100" step="5" value="70"></div>
  </details>
  <details><summary><span class="ico">⊙</span>Poços</summary>
    <div class="btns"><button id="wall">Todos</button><button id="wnone">Nenhum</button></div>
    <div class="btns"><button id="wjifi">Só petrofísicas</button><button id="wder">Só derivados</button></div>
    <label><input type="checkbox" id="wlab" checked> Mostrar nomes</label>
    <div id="wells"></div>
    <div class="legend" id="wlegend"></div>
  </details>
  <details><summary><span class="ico">⇄</span>Comparar poço</summary>
    <div class="row"><select id="wsel"><option value="">— escolha um poço —</option></select></div>
    <label><input type="checkbox" id="wiso" checked> Mostrar só este poço no 3D</label>
    <label><input type="checkbox" id="wgo" checked> Levar os planos até o poço</label>
    <p class="note" id="wacc"></p>
  </details>
  <details><summary><span class="ico">⟋</span>Seção pelos poços</summary>
    <p class="note" style="margin:4px 0">Poços na ordem do caminho (zig-zag); clique num poço da lista para tirá-lo.</p>
    <div class="row"><select id="fadd"><option value="">+ adicionar poço ao fim…</option></select></div>
    <div id="flist" class="chips"></div>
    <div class="row"><div class="lab"><span>Poços da seção</span></div>
      <select id="fset"><option value="checked">marcados na lista de poços</option>
        <option value="petrofísica">só com fácies petrofísicas (Facies_petrofisica9)</option>
        <option value="derivada dos perfis">só com fácies derivadas dos perfis</option>
        <option value="all">todos</option></select></div>
    <div class="row"><div class="lab"><span>Ordenar</span></div>
      <select id="forder"><option value="">— escolha uma ordem —</option>
        <option value="nn">vizinho mais próximo (zig-zag)</option>
        <option value="ns">Norte → Sul</option><option value="sn">Sul → Norte</option>
        <option value="we">Oeste → Leste</option><option value="ew">Leste → Oeste</option>
        <option value="nwse">Noroeste → Sudeste</option><option value="senw">Sudeste → Noroeste</option>
        <option value="swne">Sudoeste → Nordeste</option><option value="nesw">Nordeste → Sudoeste</option></select></div>
    <div class="row"><div class="lab"><span>Horizontes na seção</span></div>
      <div class="links"><a href="#" id="fhzall">todos</a><a href="#" id="fhznone">nenhum</a><a href="#" id="fhzfw">arcabouço</a><a href="#" id="fhz3d">como no 3D</a></div>
      <div id="fhz" style="max-height:140px;overflow:auto"></div></div>
    <div class="btns"><button id="fclear">Limpar</button></div>
    <div class="btns"><button id="fshow" class="primary">Mostrar seção</button></div>
  </details>
  <details><summary><span class="ico">▤</span>Net-to-gross (NTG)</summary>
    <p class="note" style="margin:4px 0">Fração de células de areia (cubo FAC4) entre dois horizontes, em cada coluna; só dentro do intervalo modelado.</p>
    <div class="row"><div class="lab"><span>Topo</span></div><select id="ntgtop"></select></div>
    <div class="row"><div class="lab"><span>Base</span></div><select id="ntgbase"></select></div>
    <div class="row"><div class="lab"><span>Areia</span></div>
      <select id="ntgsand"><option value="1">areia argilosa + areias (FAC4 ≥ 1)</option><option value="2">só areias limpas (água + HC)</option>
        <option value="hc">só areia com HC (FAC4)</option><option value="oil">só areia com óleo (FAC7)</option>
        <option value="gas">só areia com gás (FAC7)</option><option value="brine">só areia com brine (FAC7)</option><option value="cong">só areia conglomerática (FAC7)</option></select></div>
    <div class="row"><div class="lab"><span>Mostrar</span></div>
      <select id="ntgmode"><option value="ntg" selected>NTG (fração 0–1)</option><option value="net">espessura líquida (NTG × espessura total)</option></select></div>
    <div class="row"><div class="lab"><span>Mapa de cores</span></div>
      <select id="ntgcs"><option value="Jet" selected>Jet</option><option value="Rainbow">Rainbow</option><option value="Portland">Portland</option><option value="Viridis">Viridis</option><option value="Cividis">Cividis</option><option value="Hot">Hot</option><option value="YlOrRd">YlOrRd</option><option value="Blues">Blues</option><option value="Greys">Greys</option><option value="RdBu">RdBu</option><option value="Earth">Earth</option><option value="Electric">Electric</option><option value="Picnic">Picnic</option></select>
      <label><input type="checkbox" id="ntgrev"> Inverter cores</label></div>
    <label><input type="checkbox" id="ntgsmooth" checked> Interpolar (mapa suavizado)</label>
    <label><input type="checkbox" id="ntg3d" checked> Mostrar no 3D sobre o horizonte do topo</label>
    <label><input type="checkbox" id="ntgwells" checked> NTG dos poços no mapa</label>
    <div class="btns"><button id="ntgshow" class="primary">Mostrar mapa NTG</button></div>
    <p class="note" id="ntgstat"></p>
  </details>
  <details><summary><span class="ico">%</span>Probabilidade de fácies</summary>
    <p class="note" style="margin:4px 0">Probabilidade posterior de cada fácies FAC7 (s11), como nos mapas Ji-Fi: média ou máximo na coluna entre dois horizontes, só dentro do intervalo modelado.</p>
    <div class="row"><div class="lab"><span>Fácies</span></div><select id="pbcls"></select></div>
    <div class="row"><div class="lab"><span>Zona</span></div><select id="pbzone"></select></div>
    <div class="row"><div class="lab"><span>Topo</span></div><select id="pbtop"></select></div>
    <div class="row"><div class="lab"><span>Base</span></div><select id="pbbase"></select></div>
    <div class="row"><div class="lab"><span>Estatística</span></div>
      <select id="pbstat"><option value="mean" selected>média na coluna</option><option value="max">máximo na coluna</option><option value="frac">fração na fácies final (FAC7) – como o "Proportion" do Ji-Fi</option></select></div>
    <div class="row"><div class="lab"><span>Mapa de cores</span></div>
      <select id="pbcs"><option value="Jet" selected>Jet</option><option value="Rainbow">Rainbow</option><option value="Portland">Portland</option><option value="Viridis">Viridis</option><option value="Cividis">Cividis</option><option value="Hot">Hot</option><option value="YlOrRd">YlOrRd</option><option value="Blues">Blues</option><option value="Greys">Greys</option><option value="RdBu">RdBu</option><option value="Earth">Earth</option><option value="Electric">Electric</option><option value="Picnic">Picnic</option></select>
      <label><input type="checkbox" id="pbrev"> Inverter cores</label>
      <label><input type="checkbox" id="pbfix"> Escala fixa 0–1 (senão mínimo–máximo do mapa)</label></div>
    <label><input type="checkbox" id="pbsmooth" checked> Interpolar (trilinear no cubo + mapa suavizado)</label>
    <label><input type="checkbox" id="pb3d" checked> Mostrar no 3D sobre o horizonte do topo</label>
    <label><input type="checkbox" id="pbwells" checked> Fração da fácies nos poços (perfil FAC7)</label>
    <div class="btns"><button id="pbshow" class="primary">Mostrar mapa</button><button id="pbplanes">Mostrar nos planos 3D</button></div>
    <p class="note" id="pbstatus"></p>
  </details>
  <details><summary><span class="ico">◎</span>Visualização</summary>
    <div class="row"><div class="lab"><span>Exagero vertical</span><span class="val" id="vex"></span></div><input type="range" id="ex" min="1" max="6" step="0.5" value="2"></div>
    <label><input type="checkbox" id="northon" checked> Mostrar seta do norte</label>
    <div class="btns"><button id="reset">Restaurar câmera</button></div>
  </details>
  <details><summary><span class="ico">i</span>Sobre os dados</summary><p class="note" id="note"></p></details>
</div>
<div id="plot"><div id="busy">carregando…</div>
  <div id="ovl"><button id="ptoggle" title="mostrar / ocultar o painel (P)">☰</button>
    <div class="grp"><button data-v="persp" title="vista inicial (R)">3D</button><button data-v="top" title="vista de topo (mapa)">Topo</button><button data-v="s" title="olhando para o norte">S→N</button><button data-v="w" title="olhando para o leste">O→L</button></div></div>
  <div id="readout"></div><div id="flegend"></div>
  <div id="gd" style="width:100%;flex:1;min-height:0"></div>
  <div id="wpanel" class="bpanel"><div class="grip" data-p="wpanel" title="arraste para redimensionar"></div><div id="whead" class="bhead"><b id="wtitle"></b><button id="wclose" title="fechar">×</button></div>
    <div id="wbody"><div id="wsec"></div><div id="wtracks"></div></div></div>
  <div id="fpanel" class="bpanel"><div class="grip" data-p="fpanel" title="arraste para redimensionar"></div><div id="fhead" class="bhead"><b id="ftitle"></b><button id="fclose" title="fechar">×</button></div><div id="fsec"></div></div>
  <div id="npanel" class="bpanel"><div class="grip" data-p="npanel" title="arraste para redimensionar"></div><div id="nhead" class="bhead"><b id="ntitle"></b><button id="nclose" title="fechar">×</button></div><div id="nmap"></div></div>
</div>
</div>
<script>
const FIG = %%FIG%%;
const META = %%META%%;
const PBLOBS = %%PBLOBS%%;
const HBLOBS = %%HBLOBS%%;
const WELLS = %%WELLS%%;
const WCOMP = %%WCOMP%%;
const gd = document.getElementById('gd');
const $ = id => document.getElementById(id);
const busy = on => { $('busy').style.display = on ? 'block' : 'none'; };
const cache = {};
async function inflate(b64) {
  const bin = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
  const stream = new Blob([bin]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

// ---------------------------------------------------------------- domain state (depth / twt)
let DOMN, D, PROPS, GZ, GK, DZ, ZL, ZU;
function useDomain(name) {
  DOMN = name; D = META.dom[name]; PROPS = D.props; GZ = D.gz; GK = GZ.length; DZ = GZ[1] - GZ[0];
  ZL = D.zlabel; ZU = D.zunit;
}
// the facies colours are shared by the domains (one array per property key)
(function shareColours() {
  const first = META.dom[META.domains[0]].props;
  META.domains.forEach(d => META.dom[d].props.forEach(p => {
    const q = first.find(r => r.key === p.key);
    if (q && q.colors && p.colors && q.colors.length === p.colors.length) p.colors = q.colors;
  }));
})();
async function propData(key) {
  const ck = DOMN + ':p:' + key;
  if (!cache[ck]) {
    busy(true);
    const d = await inflate(PBLOBS[DOMN][key]);    // vertical differences mod 256 -> codes
    const nk = PROPS.find(p => p.key === key).n[2];
    for (let c = 0; c < d.length; c += nk) for (let k = 1; k < nk; k++) d[c + k] = (d[c + k] + d[c + k - 1]) & 255;
    cache[ck] = d;
    busy(false);
  }
  return cache[ck];
}
async function hzData(name) {
  const ck = DOMN + ':h:' + name;
  if (!(name in HBLOBS[DOMN])) return null;
  if (!cache[ck]) {
    const u8 = await inflate(HBLOBS[DOMN][name]), d = new Uint16Array(u8.buffer), q = new Uint32Array(d.length);
    for (let r = 0; r < d.length; r += NJ) {        // undo the row differences; half units -> tenths
      let acc = 0;
      for (let c = 0; c < NJ; c++) { acc = (acc + d[r + c]) & 65535; q[r + c] = acc * 5; }
    }
    cache[ck] = q;
  }
  return cache[ck];
}
const NI = META.ni, NJ = META.nj;                       // grid of the horizons (= facies grid)
const GI = META.gy.length, GJ = META.gx.length;          // full model grid (lateral)
const D0 = META.d0;
const petrelIL = il => META.petrel[0] + (META.petrel[1] - il), petrelXL = xl => META.petrel[2] + (xl - META.petrel[3]);
// horizontal axes: Petrel inline / crossline (default) or UTM km. The grid is not rotated (crossline along X,
// inline along Y), so the scene keeps its UTM km coordinates and only the ticks / titles change
const AXP = (() => {
  const n = META.gx.length - 1, m = META.gy.length - 1;
  const ax = (META.gx[n] - META.gx[0]) / (META.gxl[n] - META.gxl[0]), ay = (META.gy[m] - META.gy[0]) / (META.gil[m] - META.gil[0]);
  return { x2p: x => petrelXL(META.gxl[0] + (x - META.gx[0]) / ax), y2p: y => petrelIL(META.gil[0] + (y - META.gy[0]) / ay),
           p2x: p => META.gx[0] + ax * (p - petrelXL(META.gxl[0])), p2y: p => META.gy[0] + ay * (petrelIL(META.gil[0]) - p) };
})();
const ilxlMode = () => $('axmode').value === 'ilxl';
function niceTicks(a, b, n) {
  const lo = Math.min(a, b), hi = Math.max(a, b), raw = (hi - lo) / n;
  const st = [1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000].find(s => s >= raw) || 5000;
  const out = [];
  for (let v = Math.ceil(lo / st) * st; v <= hi + 1e-9; v += st) out.push(v);
  return out;
}
function axSpec(c, nt) {      // c = 'x' | 'y': title and ticks of that horizontal axis in the current mode
  const g = c === 'x' ? META.gx : META.gy;
  if (!ilxlMode()) return { title: c === 'x' ? 'X UTM (km)' : 'Y UTM (km)', tickmode: 'auto', tickvals: null, ticktext: null };
  const f = c === 'x' ? AXP.x2p : AXP.y2p, h = c === 'x' ? AXP.p2x : AXP.p2y;
  const pv = niceTicks(f(g[0]), f(g[g.length - 1]), nt || 7);
  return { title: c === 'x' ? 'Crossline (Petrel)' : 'Inline (Petrel)', tickmode: 'array', tickvals: pv.map(h), ticktext: pv.map(String) };
}
function mapAxes() {          // layout axes of the 2-D maps (NTG / probability)
  const sx = axSpec('x', 8), sy = axSpec('y', 8);
  return { xaxis: { title: { text: sx.title }, tickmode: sx.tickmode, tickvals: sx.tickvals, ticktext: sx.ticktext, constrain: 'domain' },
           yaxis: { title: { text: sy.title }, tickmode: sy.tickmode, tickvals: sy.tickvals, ticktext: sy.ticktext, scaleanchor: 'x' } };
}
let AXTXT = null;
function mapHoverText() {     // IL / XL (Petrel) and UTM of every map cell, for the hover
  if (!AXTXT) AXTXT = META.y.map(y => META.x.map(x =>
    `IL ${Math.round(AXP.y2p(y))} · XL ${Math.round(AXP.x2p(x))}<br>X ${x.toFixed(3)} · Y ${y.toFixed(3)} km`));
  return AXTXT;
}
function planeLabel(axis) {
  const il = META.gil[pos[0]], xl = META.gxl[pos[1]];
  return axis === 0 ? (ilxlMode() ? `${petrelIL(il)} (interna ${il})` : `${il} (Petrel ${petrelIL(il)})`)
       : axis === 1 ? (ilxlMode() ? `${petrelXL(xl)} (interna ${xl})` : `${xl} (Petrel ${petrelXL(xl)})`) : `${GZ[pos[2]].toFixed(0)} ${ZU}`;
}
function planeNum(a) {         // value of the numeric box of plane a (Petrel or internal number, or z)
  if (a === 0) return ilxlMode() ? petrelIL(META.gil[pos[0]]) : META.gil[pos[0]];
  if (a === 1) return ilxlMode() ? petrelXL(META.gxl[pos[1]]) : META.gxl[pos[1]];
  return Math.round(GZ[pos[2]]);
}
// slider value <-> plane index: the inline slider is mirrored in Petrel mode (Petrel IL grows as the internal
// inline decreases), so moving right always increases the number shown
const flipS = a => a === 0 && ilxlMode();
const s2i = (a, v) => flipS(a) ? +$('s' + a).max - v : v;
const i2s = (a, i) => flipS(a) ? +$('s' + a).max - i : i;
function setPlane(a, i) {
  const s = $('s' + a); pos[a] = Math.max(0, Math.min(+s.max, i)); s.value = i2s(a, pos[a]); drawPlane(a);
}
function gotoPlane(a, v) {     // nearest plane to the typed number
  if (!isFinite(v)) return;
  const arr = a === 0 ? META.gil.map(il => ilxlMode() ? petrelIL(il) : il)
            : a === 1 ? META.gxl.map(xl => ilxlMode() ? petrelXL(xl) : xl) : GZ;
  let bi = 0, bd = Infinity;
  arr.forEach((x, i) => { const d = Math.abs(x - v); if (d < bd) { bd = d; bi = i; } });
  setPlane(a, bi);
}
async function probToPlanes() {   // probability of the chosen facies on the 3D planes, made visible
  const k = $('pbcls').value, p = pfind(k);
  if (!p) { $('pbstatus').textContent = 'Sem probabilidades de fácies neste domínio.'; return; }
  $('prop').value = k;
  await setProp(k);
  savePrefs();
  [0, 1, 2].forEach(a => { if (!$('on' + a).checked) { $('on' + a).checked = true; Plotly.restyle(gd, { visible: true }, [a]); } });
  // horizontal slice: the level with most modelled cells (the probability exists only inside the interval)
  const [ni, nj, nk] = p.n, cnt = new Int32Array(nk);
  for (let c = 0; c < ni * nj; c++) { const o = c * nk; for (let q = 0; q < nk; q++) if (data[o + q] !== 255) cnt[q]++; }
  let bk = 0; cnt.forEach((v, q) => { if (v > cnt[bk]) bk = q; });
  const moved = cnt[pidx(0, 0, pos[2])[2]] < 0.5 * cnt[bk];
  if (moved) setPlane(2, Math.min(GK - 1, bk * p.d[2]));
  drawHzLines();
  const det = $('prop').closest('details'); if (det) det.open = true;
  $('pbstatus').textContent = `Planos 3D: ${p.label}` + (moved ? ` · corte horizontal movido para ${ZL} ${GZ[pos[2]].toFixed(0)} ${ZU} (dentro do intervalo modelado)` : '');
}
function setView(v) {          // camera presets
  const c = v === 'persp' ? JSON.parse(JSON.stringify(CAM0))
          : v === 'top' ? { eye: { x: 0, y: 0, z: 3.2 }, up: { x: 0, y: 1, z: 0 }, center: { x: 0, y: 0, z: 0 } }
          : v === 's' ? { eye: { x: 0, y: -2.3, z: 0.05 }, up: { x: 0, y: 0, z: 1 }, center: { x: 0, y: 0, z: 0 } }
          : { eye: { x: -2.3, y: 0, z: 0.05 }, up: { x: 0, y: 0, z: 1 }, center: { x: 0, y: 0, z: 0 } };
  Plotly.relayout(gd, { 'scene.camera': c });
}
function resizeAll() {
  Plotly.Plots.resize(gd);
  document.querySelectorAll('.bpanel .js-plotly-plot').forEach(q => { if (q.offsetParent) Plotly.Plots.resize(q); });
}
function togglePanel() { $('app').classList.toggle('collapsed'); setTimeout(resizeAll, 230); savePrefs(); }
function applyAxes() {
  const sx = axSpec('x', 6), sy = axSpec('y', 6), u = {};
  [['xaxis', sx], ['yaxis', sy]].forEach(([k, v]) => {
    u[`scene.${k}.title.text`] = v.title; u[`scene.${k}.tickmode`] = v.tickmode;
    u[`scene.${k}.tickvals`] = v.tickvals; u[`scene.${k}.ticktext`] = v.ticktext; });
  Plotly.relayout(gd, u);
  $('s0').value = i2s(0, pos[0]);
  [0, 1].forEach(a => { $('v' + a).textContent = planeLabel(a); $('n' + a).value = planeNum(a); });
  if (probOpen) drawProb(); else if (ntgOpen) drawNTG();
}
function pidx(fi, fj, fk) {   // full-grid indices -> index of the shown property's own grid
  const [di, dj, dk] = prop.d, [ni, nj, nk] = prop.n;
  return [Math.min(ni - 1, Math.round(fi / di)), Math.min(nj - 1, Math.round(fj / dj)), Math.min(nk - 1, Math.round(fk / dk))];
}
useDomain(META.domains[0]);
let prop = PROPS[0], data = null, nrMode = 'gray', showWater = true;
const CAM0 = JSON.parse(JSON.stringify(FIG.layout.scene.camera));   // plotly mutates the layout camera
const NR_WHITE = '#ffffff', NR_WELL_LIGHT = '#d9d9d9';
// facies outside the modelled interval (META.interval) are not modelled: shown with their own code / colour
const NM = 254;               // display code of the not-modelled cells (facies properties only)
let nmMode = 'color', NM_COLOR = '#ece6d6', IVQ = null;
async function loadIv() {     // top / base of the modelled interval on the horizon grid (tenths)
  const a = await hzData(META.interval[0]), b = await hzData(META.interval[1]);
  IVQ = a && b ? [a, b] : null;
}
function outsideIv(fi, fj, z) {   // full-grid lateral indices, z in the domain unit
  if (!IVQ) return false;
  const n = Math.min(NI - 1, Math.round(fi / D0[0])) * NJ + Math.min(NJ - 1, Math.round(fj / D0[1]));
  const a = IVQ[0][n], b = IVQ[1][n];
  return !a || !b || z < a / 10 || z > b / 10;
}
function nmCode(q, fi, fj, z) {   // facies code -> NM where outside the interval (the water column is kept)
  return (prop.kind !== 'num' && q !== prop.colors.length - 1 && outsideIv(fi, fj, z)) ? NM : q;
}
const catMax = () => prop.colors.length + 0.5;           // categorical colour range: classes + not-modelled slot
const pfind = key => PROPS.find(p => p.key === key);
let wellNR = null;            // user colour of the non-reservoir well cylinders (null = automatic)
const STORE = 'roncador3d.colors.v3';   // new key with the Ji-Fi palette: colours saved before are not reapplied
function saveColors() {
  try {
    localStorage.setItem(STORE, JSON.stringify({ props: Object.fromEntries(PROPS.filter(p => p.colors).map(p => [p.key, p.colors])),
      hz: Object.fromEntries(META.horizons.map(h => [h.name, h.color])), wellNR, nm: NM_COLOR }));
  } catch (e) { /* storage unavailable */ }
}
function loadColors() {
  try {
    const s = JSON.parse(localStorage.getItem(STORE) || 'null');
    if (!s) return;
    PROPS.forEach(p => { if (p.colors && s.props && s.props[p.key] && s.props[p.key].length === p.colors.length)
      s.props[p.key].forEach((c, k) => { p.colors[k] = c; }); });       // in place: the arrays are shared
    META.horizons.forEach(h => { if (s.hz && s.hz[h.name]) h.color = s.hz[h.name]; });
    if (s.wellNR) wellNR = s.wellNR;
    if (s.nm) NM_COLOR = s.nm;
  } catch (e) { /* ignore */ }
}

// ---------------------------------------------------------------- colour popover
const PRESETS = ['#4d4d4d', '#8c8c8c', '#d9d9d9', '#ffffff', '#000000', '#e6194b', '#f58231', '#ffe119',
  '#bfef45', '#3cb44b', '#42d4f4', '#4363d8', '#911eb4', '#f032e6', '#a9a9a9', '#800000',
  '#9a6324', '#808000', '#469990', '#000075', '#fabed4', '#ffd8b1', '#fffac8', '#aaffc3'];
const pop = document.createElement('div');
pop.id = 'cpop';
pop.innerHTML = `<div class="cp-grid">${PRESETS.map(c => `<button type="button" class="cp-sw" data-c="${c}" title="${c}" style="background:${c}"></button>`).join('')}</div>
  <div class="cp-row"><input type="color" id="cp-native" title="mais cores"><input type="text" id="cp-hex" maxlength="7" spellcheck="false"><button type="button" id="cp-ok">OK</button></div>`;
document.body.appendChild(pop);
let popCb = null;
function closePop() { pop.style.display = 'none'; popCb = null; }
function applyPop(c) {
  if (!/^#[0-9a-f]{6}$/i.test(c)) return;
  $('cp-hex').value = c; $('cp-native').value = c;
  if (popCb) popCb(c.toLowerCase());
}
pop.addEventListener('click', e => { const b = e.target.closest('.cp-sw'); if (b) { applyPop(b.dataset.c); closePop(); } });
$('cp-native').addEventListener('input', e => { $('cp-hex').value = e.target.value; });
$('cp-native').addEventListener('change', e => applyPop(e.target.value));
$('cp-ok').addEventListener('click', () => { applyPop($('cp-hex').value.trim()); closePop(); });
$('cp-hex').addEventListener('keydown', e => { if (e.key === 'Enter') { applyPop(e.target.value.trim()); closePop(); } });
document.addEventListener('keydown', e => { if (e.key === 'Escape') closePop(); });
let pickAt = null;
function pickColor(initial, cb) {
  const c = /^#[0-9a-f]{6}$/i.test(initial) ? initial : '#888888';
  $('cp-hex').value = c; $('cp-native').value = c;
  popCb = cb;
  pop.style.display = 'block';
  const r = (pickAt || document.body).getBoundingClientRect(), w = pop.offsetWidth, h = pop.offsetHeight;
  let x = r.right + 8, y = r.top - 4;
  if (x + w > window.innerWidth - 8) x = Math.max(8, r.left - w - 8);
  if (y + h > window.innerHeight - 8) y = Math.max(8, window.innerHeight - h - 8);
  pop.style.left = x + 'px'; pop.style.top = y + 'px';
}
function onPick(el) {
  const kind = el.dataset.pick, k = +el.dataset.k;
  if (kind === 'prop') {
    pickColor(prop.colors[k], c => {
      prop.colors[k] = c;
      if (prop.nonres.includes(k) && nrMode !== 'gray') { nrMode = 'gray'; $('nr').value = 'gray'; }
      drawLegend(); [0, 1, 2].forEach(drawPlane);
      if (prop.key === 'fac4' || prop.key === 'fac7') { wellColors(); if ($('wsel').value) showWell($('wsel').value, true); }
      if (hzColor === 'prop') refreshHz();
      saveColors();
    });
  } else if (kind === 'well') {
    const sc = wellScheme(), p = pfind(sc === 7 ? 'fac7' : 'fac4');
    const isNR = sc === 7 ? p.nonres.includes(k) : k === 0;
    pickColor(isNR ? wellCur(sc)(k) : p.colors[k], c => {
      if (isNR) wellNR = c; else p.colors[k] = c;
      wellColors();
      if (prop.key === p.key) { drawLegend(); [0, 1, 2].forEach(drawPlane); }
      if ($('wsel').value) showWell($('wsel').value, true);
      saveColors();
    });
  } else if (kind === 'nm') {
    pickColor(NM_COLOR, c => {
      NM_COLOR = c; if (nmMode !== 'color') { nmMode = 'color'; $('nm').value = 'color'; }
      redrawFacies(); saveColors();
    });
  } else if (kind === 'hz') {
    const h = META.horizons[k];
    pickColor(h.color, c => {
      h.color = c; el.style.background = c;
      if (h.q) drawHzSurface(h); else Plotly.restyle(gd, { colorscale: [[[0, c], [1, c]]] }, [h.trace]);
      drawHzLines();
      saveColors();
    });
  }
}
document.addEventListener('click', e => {
  const el = e.target.closest('.pick');
  if (!el) { if (pop.style.display === 'block' && !pop.contains(e.target)) closePop(); return; }
  e.preventDefault(); e.stopPropagation();          // do not toggle the horizon checkbox of the label
  pickAt = el;
  onPick(el);
}, true);

// ---------------------------------------------------------------- planes
function isNonres(q) { return prop.kind !== 'num' && prop.nonres.includes(q); }
function shownColors(p) {
  if (p.kind === 'num') return null;
  return p.colors.map((c, k) => (p.nonres.includes(k) && nrMode !== 'gray') ? NR_WHITE : c);
}
const pos = [Math.floor(GI / 2), Math.floor(GJ / 2), Math.max(0, GZ.findIndex(v => v >= D.zdefault))];   // full grid
function colorscale(p) {
  if (p.kind !== 'num') {
    const cols = shownColors(p).concat([NM_COLOR]), n = cols.length, cs = [];
    cols.forEach((c, k) => { cs.push([k / n, c]); cs.push([(k + 1) / n, c]); });
    return cs;
  }
  return p.colorscale;
}
function value(q) {           // code -> value shown (null = empty)
  if (prop.kind !== 'num') {
    if (q === NM) return nmMode === 'none' ? null : prop.colors.length;   // not modelled: extra colour slot
    if (!showWater && q === prop.colors.length - 1) return null;      // last class = water column
    return (nrMode === 'none' && isNonres(q)) ? null : q;
  }
  return q === 255 ? null : prop.lo + q / 254 * (prop.hi - prop.lo);
}
let smooth = 1;                // display smoothing of the planes: 0 none, 1 = 3x3, 2 = 5x5 cells
function modeFilter(Q, R, Cn, rad, ncls, keep) {   // categorical: most frequent class in the window
  const out = new Uint8Array(Q.length), cnt = new Int32Array(ncls + 1);
  for (let r = 0; r < R; r++) for (let c = 0; c < Cn; c++) {
    const q0 = Q[r * Cn + c];
    if (q0 === keep) { out[r * Cn + c] = q0; continue; }
    cnt.fill(0);
    for (let a = Math.max(0, r - rad); a <= Math.min(R - 1, r + rad); a++)
      for (let b = Math.max(0, c - rad); b <= Math.min(Cn - 1, c + rad); b++) { const q = Q[a * Cn + b]; if (q !== keep && q <= ncls) cnt[q]++; }
    let best = q0;
    for (let k = 0; k <= ncls; k++) if (cnt[k] > cnt[best]) best = k;
    out[r * Cn + c] = best;
  }
  return out;
}
function meanFilter(Q, R, Cn, rad) {               // continuous codes 0..254 (255 = empty, kept)
  const out = new Uint8Array(Q.length);
  for (let r = 0; r < R; r++) for (let c = 0; c < Cn; c++) {
    const q0 = Q[r * Cn + c];
    if (q0 === 255) { out[r * Cn + c] = 255; continue; }
    let s = 0, n = 0;
    for (let a = Math.max(0, r - rad); a <= Math.min(R - 1, r + rad); a++)
      for (let b = Math.max(0, c - rad); b <= Math.min(Cn - 1, c + rad); b++) { const q = Q[a * Cn + b]; if (q !== 255) { s += q; n++; } }
    out[r * Cn + c] = Math.round(s / n);
  }
  return out;
}
function sliceArrays(axis, idxFull) {
  const [di, dj, dk] = prop.d, [ni, nj, nk] = prop.n;
  const [pi, pj, pk] = pidx(axis === 0 ? idxFull : 0, axis === 1 ? idxFull : 0, axis === 2 ? idxFull : 0);
  let R, Cn, get, xf, yf, zf;
  if (axis === 0) {           // inline: rows = vertical, cols = crossline
    R = nk; Cn = nj; get = (r, c) => data[(pi * nj + c) * nk + r];
    xf = (r, c) => META.gx[c * dj]; yf = () => META.gy[idxFull]; zf = r => -GZ[Math.min(GK - 1, r * dk)];
  } else if (axis === 1) {    // crossline: rows = vertical, cols = inline
    R = nk; Cn = ni; get = (r, c) => data[(c * nj + pj) * nk + r];
    xf = () => META.gx[idxFull]; yf = (r, c) => META.gy[c * di]; zf = r => -GZ[Math.min(GK - 1, r * dk)];
  } else {                    // horizontal slice: rows = inline, cols = crossline
    R = ni; Cn = nj; get = (r, c) => data[(r * nj + c) * nk + pk];
    xf = (r, c) => META.gx[c * dj]; yf = r => META.gy[r * di]; zf = () => -GZ[idxFull];
  }
  let Q = new Uint8Array(R * Cn);
  for (let r = 0; r < R; r++) for (let c = 0; c < Cn; c++) Q[r * Cn + c] = get(r, c);
  if (smooth) Q = prop.kind === 'num' ? meanFilter(Q, R, Cn, smooth)
                                      : modeFilter(Q, R, Cn, smooth, prop.colors.length - 2, prop.colors.length - 1);
  if (prop.kind !== 'num' && IVQ) {
    const [di, dj, dk] = prop.d;
    for (let r = 0; r < R; r++) for (let c = 0; c < Cn; c++) {
      const fi = axis === 0 ? idxFull : axis === 1 ? c * di : r * di, fj = axis === 0 ? c * dj : axis === 1 ? idxFull : c * dj;
      const z = axis === 2 ? GZ[idxFull] : GZ[Math.min(GK - 1, r * dk)];
      Q[r * Cn + c] = nmCode(Q[r * Cn + c], fi, fj, z);
    }
  }
  const X = [], Y = [], Z = [], S = [];
  for (let r = 0; r < R; r++) {
    const x = [], y = [], z = [], s = [], ze = zf(r);
    for (let c = 0; c < Cn; c++) {
      const v = value(Q[r * Cn + c]);
      x.push(xf(r, c)); y.push(yf(r, c)); z.push(v === null ? null : ze); s.push(v);
    }
    X.push(x); Y.push(y); Z.push(z); S.push(s);
  }
  return { X, Y, Z, S };
}
function drapeOn() { return ntgTrace !== null && !!gd.data[ntgTrace] && gd.data[ntgTrace].visible === true; }
function planeBar() {             // plane colour bar: upper half when the draped-map bar (lower half) is shown
  return drapeOn() ? { len: 0.45, y: 0.76 } : { len: 0.6, y: 0.5 };
}
function placeBars() { const b = planeBar(); Plotly.restyle(gd, { 'colorbar.len': b.len, 'colorbar.y': b.y }, [0]); }
function drawPlane(axis) {
  const a = sliceArrays(axis, pos[axis]);
  const upd = { x: [a.X], y: [a.Y], z: [a.Z], surfacecolor: [a.S], colorscale: [colorscale(prop)],
    reversescale: [!!prop.reverse], showscale: [prop.kind === 'num' && axis === 0],
    cmin: [prop.kind === 'num' ? prop.lo : -0.5], cmax: [prop.kind === 'num' ? prop.hi : catMax()],
    hoverinfo: [prop.kind === 'num' ? 'all' : 'none'],
    hovertemplate: [prop.kind === 'num' ? prop.label + ': %{surfacecolor:.3f}<extra></extra>' : null],
    colorbar: [{ title: { text: prop.label, side: 'right' }, ...planeBar(), thickness: 14 }] };
  Plotly.restyle(gd, upd, [axis]);
  $('v' + axis).textContent = axis < 2 ? planeLabel(axis) : ZU;
  $('n' + axis).value = planeNum(axis);
  if (axis < 2 && hzMode === 'lines') drawHzLines();
}
function drawLegend() { drawLegend0(); syncFloatLegend(); }
function syncFloatLegend() {  // copy of the legend over the 3-D view, shown while the side panel is collapsed
  const f = $('flegend');
  if (!f) return;
  const cat = prop.kind !== 'num';
  f.innerHTML = cat ? `<b>${prop.label}</b><div class="legend">${$('legend').innerHTML}</div>` : '';
  f.classList.toggle('has', cat);
}
function nearestIndex(arr, v) {
  let bi = 0, bd = Infinity;
  for (let n = 0; n < arr.length; n++) { const d = Math.abs(arr[n] - v); if (d < bd) { bd = d; bi = n; } }
  return bi;
}
function readoutHTML(x, y, z) {  // value of the shown property at a point of a plane + its coordinates
  const fi = nearestIndex(META.gy, y), fj = nearestIndex(META.gx, x), fk = nearestIndex(GZ, -z);
  const il = META.gil[fi], xl = META.gxl[fj];
  let val = '—', sw = '';
  if (data) {
    const [pi, pj, pk] = pidx(fi, fj, fk), q = data[(pi * prop.n[1] + pj) * prop.n[2] + pk];
    if (prop.kind === 'num') val = q === 255 ? '—' : (prop.lo + q / 254 * (prop.hi - prop.lo)).toFixed(3);
    else if (prop.classes && prop.classes[q] !== undefined) {
      val = prop.classes[q];
      sw = `<span class="sw" style="background:${prop.colors[q]}"></span>`;
    } else if (q === 254) val = 'não modelado';
  }
  return `${sw}<b>${val}</b> <span class="unit">${prop.label.split(' – ')[0]}</span><br>` +
         `IL ${petrelIL(il)} · XL ${petrelXL(xl)} <span class="unit">(interna ${il} / ${xl})</span><br>` +
         `${ZL} ${(-z).toFixed(0)} ${ZU} · X ${x.toFixed(3)} · Y ${y.toFixed(3)} km`;
}
// remembered interface preferences (this browser only)
const PREF_KEY = 'facies3d:' + META.title;
function loadPrefs() { try { return JSON.parse(localStorage.getItem(PREF_KEY) || '{}') || {}; } catch (e) { return {}; } }
function savePrefs() {
  try {
    localStorage.setItem(PREF_KEY, JSON.stringify({ axmode: $('axmode').value, collapsed: $('app').classList.contains('collapsed'),
      prop: prop && prop.key, open: [...document.querySelectorAll('#panel details')].map(d => d.open) }));
  } catch (e) { /* storage unavailable: preferences are not kept */ }
}
function drawLegend0() {
  const el = $('legend');
  el.innerHTML = '';
  if (prop.kind === 'num') { el.style.display = 'none'; return; }
  el.style.display = 'grid';
  const cols = shownColors(prop);
  prop.classes.forEach((c, k) => {
    const hidden = (nrMode === 'none' && prop.nonres.includes(k)) || (!showWater && k === prop.colors.length - 1);
    el.insertAdjacentHTML('beforeend', `<span class="sw pick" data-pick="prop" data-k="${k}" title="clique para mudar a cor" style="background:${hidden ? 'transparent' : cols[k]};${hidden ? 'border-style:dashed' : ''}"></span><span>${c}${hidden ? ' (oculto)' : ''}</span>`);
  });
  if (IVQ) {
    const hid = nmMode === 'none';
    el.insertAdjacentHTML('beforeend', `<span class="sw pick" data-pick="nm" data-k="0" title="clique para mudar a cor" style="background:${hid ? 'transparent' : NM_COLOR};${hid ? 'border-style:dashed' : ''}"></span><span>não modelado (fora de ${META.interval.join('–')})${hid ? ' (oculto)' : ''}</span>`);
  }
}
function redrawFacies() {     // after a change of the not-modelled display
  if (prop.kind === 'num') return;
  drawLegend(); [0, 1, 2].forEach(drawPlane);
  if (hzColor === 'prop') refreshHz();
  if (fenceOpen) drawFence();
  if ($('wsel').value) showWell($('wsel').value, true);
}
function setNonres(mode) {
  nrMode = mode;
  if (prop.kind !== 'num') { drawLegend(); [0, 1, 2].forEach(drawPlane); }
  wellColors();
  if ($('wsel').value) showWell($('wsel').value, true);
  if (hzColor === 'prop') refreshHz();
  if (fenceOpen) drawFence();
}
let lastScheme = 4;
async function setProp(key) {
  prop = pfind(key) || PROPS[0];
  data = await propData(prop.key);
  $('nrrow').style.display = prop.kind === 'num' ? 'none' : 'block';
  $('nmrow').style.display = prop.kind === 'num' || !IVQ ? 'none' : 'block';
  drawLegend();
  [0, 1, 2].forEach(drawPlane);
  if (hzColor === 'prop') refreshHz();
  const sc = wellScheme();
  if (sc !== lastScheme) { lastScheme = sc; wellColors(); setWells(); if ($('wsel').value) showWell($('wsel').value, true); }
  if (fenceOpen) drawFence();
}

// ---------------------------------------------------------------- horizons
let hzMode = 'lines', hzColor = 'fixed', hzOff = 0;
let HXY = null;               // x / y grid of the horizon surfaces (shared)
async function loadHz(h) {
  if (h.q) return;
  h.q = await hzData(h.name);
  drawHzSurface(h);
}
function hzSample(i, j, v) {  // value of the plane property at the horizon (+ shift), null = not shown
  const fk = Math.round((v / 10 + hzOff - GZ[0]) / DZ);
  if (fk < 0 || fk >= GK) return null;
  const fi = Math.min(GI - 1, i * D0[0]), fj = Math.min(GJ - 1, j * D0[1]);
  const [pi, pj, pk] = pidx(fi, fj, fk);
  return value(nmCode(data[(pi * prop.n[1] + pj) * prop.n[2] + pk], fi, fj, GZ[fk]));
}
function hzStyle(h) {         // colour attributes of a horizon trace (fixed colour or plane property)
  if (hzColor === 'fixed') return { colorscale: [[0, h.color], [1, h.color]], cmin: 0, cmax: 1 };
  return { colorscale: colorscale(prop), cmin: prop.kind === 'num' ? prop.lo : -0.5,
           cmax: prop.kind === 'num' ? prop.hi : catMax(), reversescale: !!prop.reverse };
}
function drawHzSurface(h) {
  if (!h.q) return;
  const byProp = hzColor === 'prop' && data, Z = [], CD = [], SC = [];
  for (let i = 0; i < NI; i++) {
    const z = [], cd = [], sc = [];
    for (let j = 0; j < NJ; j++) {
      const v = h.q[i * NJ + j];
      const s = v && byProp ? hzSample(i, j, v) : 0;
      const show = v && (!byProp || s !== null);
      z.push(show ? -(v / 10 + hzOff) : null); cd.push(v ? v / 10 + hzOff : null); sc.push(show ? s : null);
    }
    Z.push(z); CD.push(cd); SC.push(sc);
  }
  const st = hzStyle(h);
  if (!HXY) { HXY = { X: [], Y: [] }; for (let i = 0; i < NI; i++) { HXY.X.push(META.x.slice()); HXY.Y.push(new Array(NJ).fill(META.y[i])); } }
  Plotly.restyle(gd, { x: [HXY.X], y: [HXY.Y], z: [Z], customdata: [CD], surfacecolor: [SC], colorscale: [st.colorscale], cmin: [st.cmin],
    cmax: [st.cmax], reversescale: [!!st.reversescale], hovertemplate: [`${h.name}<br>${ZL} %{customdata:.0f} ${ZU}<extra></extra>`] }, [h.trace]);
}
function hzLine(h, axis) {    // intersection of the horizon with the inline (axis 0) or crossline (axis 1) plane
  const x = [], y = [], z = [], c = [], byProp = hzColor === 'prop' && data;
  const n = axis === 0 ? NJ : NI;
  const ci = Math.min(NI - 1, Math.round(pos[0] / D0[0])), cj = Math.min(NJ - 1, Math.round(pos[1] / D0[1]));
  for (let m = 0; m < n; m++) {
    const i = axis === 0 ? ci : m, j = axis === 0 ? m : cj, v = h.q[i * NJ + j];
    const s = v && byProp ? hzSample(i, j, v) : 0;
    const show = v && (!byProp || s !== null);
    x.push(axis === 1 ? META.gx[pos[1]] : META.x[j]); y.push(axis === 0 ? META.gy[pos[0]] : META.y[i]);
    z.push(show ? -(v / 10 + hzOff) : null); c.push(show ? s : 0);
  }
  return { x, y, z, c };
}
function drawHzLines() {      // refresh the line traces of every horizon (after a slider move or a toggle)
  const idx = [], X = [], Y = [], Zl = [], vis = [], LC = [], LCS = [], LMIN = [], LMAX = [], LREV = [], HT = [];
  META.horizons.forEach(h => {
    if (h.lines === undefined) return;
    const on = hzMode === 'lines' && $('h_' + h.name).checked && h.q, st = hzStyle(h);
    [0, 1].forEach(a => {
      const show = on && $('on' + a).checked;
      const l = show ? hzLine(h, a) : { x: [], y: [], z: [], c: [] };
      idx.push(h.lines[a]); X.push(l.x); Y.push(l.y); Zl.push(l.z); vis.push(!!show);
      LC.push(hzColor === 'fixed' ? h.color : l.c); LCS.push(st.colorscale); LMIN.push(st.cmin); LMAX.push(st.cmax);
      LREV.push(!!st.reversescale); HT.push(`${h.name}<br>${ZL} %{customdata:.0f} ${ZU}<extra></extra>`);
    });
  });
  if (idx.length) Plotly.restyle(gd, { x: X, y: Y, z: Zl, customdata: Zl.map(z => z.map(v => v === null ? null : -v)),
    visible: vis, hovertemplate: HT, 'line.color': LC, 'line.colorscale': LCS, 'line.cmin': LMIN, 'line.cmax': LMAX,
    'line.reversescale': LREV }, idx);
}
function refreshHz() {        // after a property / colour / shift change
  META.horizons.forEach(h => { if (h.q) drawHzSurface(h); });
  drawHzLines();
}
async function toggleHz(h, on) {
  if (on) await loadHz(h);
  Plotly.restyle(gd, { visible: on && hzMode === 'surf' && !!h.q }, [h.trace]);
  drawHzLines();
}
async function setHzMode(mode) {
  hzMode = mode;
  for (const h of META.horizons) if ($('h_' + h.name).checked) await loadHz(h);
  Plotly.restyle(gd, { visible: META.horizons.map(h => mode === 'surf' && $('h_' + h.name).checked && !!h.q) }, META.horizons.map(h => h.trace));
  drawHzLines();
}

// ---------------------------------------------------------------- wells (built here from compact intervals)
function wellScheme() { return prop.key === 'fac7' ? 7 : 4; }   // facies shown on the wells follows the planes
function wellNRColor() {
  if (wellNR) return wellNR;
  const f4 = pfind('fac4');
  return nrMode === 'gray' ? (f4 ? f4.colors[0] : META.nonres_color) : NR_WELL_LIGHT;
}
function wellCur(scheme) {    // class index -> colour of the well cylinders
  if (scheme === 7) {
    const f7 = pfind('fac7');
    return k => (f7.nonres.includes(k) && nrMode !== 'gray') ? (wellNR || NR_WELL_LIGHT) : f7.colors[k];
  }
  const f4 = pfind('fac4'), c = wellNRColor();
  return k => k === 0 ? c : f4.colors[k];
}
function cylinders(iv, names, wname, src) {   // flat [x, y, z0, z1, class, ...] -> mesh arrays + face classes
  const n = 10, r = META.well_r, m = { x: [], y: [], z: [], i: [], j: [], k: [], text: [] }, fcls = [];
  for (let s = 0; s < iv.length; s += 5) {
    const [x, y, z0, z1, c] = iv.slice(s, s + 5), b = m.x.length;
    const txt = `${wname} (${src})<br>${names[c]}<br>${ZL} ${z0.toFixed(0)}–${z1.toFixed(0)} ${ZU}`;
    for (let q = 0; q < n; q++) { const a = 2 * Math.PI * q / n; m.x.push(x + r * Math.cos(a)); m.y.push(y + r * Math.sin(a)); m.z.push(-z0); }
    for (let q = 0; q < n; q++) { const a = 2 * Math.PI * q / n; m.x.push(x + r * Math.cos(a)); m.y.push(y + r * Math.sin(a)); m.z.push(-z1); }
    m.x.push(x, x); m.y.push(y, y); m.z.push(-z0, -z1);
    for (let q = 0; q < 2 * n + 2; q++) m.text.push(txt);
    const t = b + n, cb = b + 2 * n, ct = b + 2 * n + 1;
    for (let q = 0; q < n; q++) {
      const q2 = (q + 1) % n;
      m.i.push(b + q, b + q2, cb, ct); m.j.push(b + q2, t + q2, b + q2, t + q); m.k.push(t + q, t + q, b + q, t + q2);
      fcls.push(c, c, c, c);
    }
  }
  return { m, fcls };
}
async function buildWells() {   // (re)build the well traces of the current domain
  const f4 = pfind('fac4'), f7 = pfind('fac7');
  const first = META.wells[0] && META.wells[0].line === undefined, add = [];
  let next = gd.data.length;
  for (const w of META.wells) {
    const d = WELLS[DOMN][w.name];
    const g = { line: { x: [], y: [], z: [] }, m4: { m: { x: [], y: [], z: [], i: [], j: [], k: [], text: [] }, fcls: [] },
                m7: { m: { x: [], y: [], z: [], i: [], j: [], k: [], text: [] }, fcls: [] }, lab: { x: [], y: [], z: [] } };
    if (d) {
      g.line = { x: d.traj[0], y: d.traj[1], z: d.traj[2].map(v => -v) };
      g.m4 = cylinders(d.iv4, f4.classes, w.name, d.src);
      g.m7 = cylinders(d.iv7, f7.classes, w.name, d.src);
      g.lab = { x: [d.x], y: [d.y], z: [-GZ[0] + 220] };
    }
    w.has = !!d; w.f4cls = g.m4.fcls; w.f7cls = g.m7.fcls;
    if (first) {
      w.line = next++; w.m4 = next++; w.m7 = next++; w.label = next++;
      add.push({ type: 'scatter3d', mode: 'lines', ...g.line, line: { color: '#111111', width: 3 }, hoverinfo: 'text', text: w.name, showlegend: false });
      [g.m4, g.m7].forEach(q => add.push({ type: 'mesh3d', ...q.m, facecolor: q.fcls.map(() => '#888888'), opacity: 1.0, flatshading: true,
        lighting: { ambient: 0.75, diffuse: 0.5, specular: 0.1 }, hoverinfo: 'text', showlegend: false, visible: false }));
      add.push({ type: 'scatter3d', mode: 'text', ...g.lab, text: [w.name], textfont: { size: 11, color: '#222222' }, hoverinfo: 'skip', showlegend: false });
    } else {
      Plotly.restyle(gd, { x: [g.line.x], y: [g.line.y], z: [g.line.z] }, [w.line]);
      Plotly.restyle(gd, { x: [g.m4.m.x, g.m7.m.x], y: [g.m4.m.y, g.m7.m.y], z: [g.m4.m.z, g.m7.m.z], i: [g.m4.m.i, g.m7.m.i],
        j: [g.m4.m.j, g.m7.m.j], k: [g.m4.m.k, g.m7.m.k], text: [g.m4.m.text, g.m7.m.text] }, [w.m4, w.m7]);
      Plotly.restyle(gd, { x: [g.lab.x], y: [g.lab.y], z: [g.lab.z] }, [w.label]);
    }
  }
  if (first && add.length) await Plotly.addTraces(gd, add);
  wellColors();
  setWells();
}
function wellColors() {
  const idx = [], fcs = [], c4 = wellCur(4), c7 = wellCur(7);
  META.wells.forEach(w => {
    if (w.m4 === undefined) return;
    idx.push(w.m4, w.m7); fcs.push(w.f4cls.map(c4), w.f7cls.map(c7));
  });
  if (idx.length) Plotly.restyle(gd, { facecolor: fcs }, idx);
  const sc = wellScheme(), p = pfind(sc === 7 ? 'fac7' : 'fac4'), cur = wellCur(sc);
  if (p) $('wlegend').innerHTML = `<span></span><span class="note" style="margin:0">fácies ${sc === 7 ? 'FAC7' : 'FAC4'} medidas nos poços (clique na cor para mudar):</span>` +
    p.classes.slice(0, p.classes.length - 1).map((n, k) => `<span class="sw pick" data-pick="well" data-k="${k}" title="clique para mudar a cor" style="background:${cur(k)}"></span><span>${n}</span>`).join('');
}
function setWells() {
  const lab = $('wlab').checked, vis = [], idx = [], sel = $('wsel').value, iso = sel && $('wiso').checked, sc = wellScheme();
  META.wells.forEach(w => {
    if (w.line === undefined) return;
    const on = w.has && (iso ? w.name === sel : $('w_' + w.name).checked);
    idx.push(w.line, w.m4, w.m7, w.label);
    vis.push(on, on && sc === 4, on && sc === 7, on && (lab || iso));
  });
  if (idx.length) Plotly.restyle(gd, { visible: vis }, idx);
}
function setAspect() {
  const ex = parseFloat($('ex').value);
  $('vex').textContent = ex + 'x';
  Plotly.relayout(gd, { 'scene.aspectratio': { x: META.aspect.x, y: META.aspect.y, z: ex * D.aspectz } });
}

// ---------------------------------------------------------------- well comparison
async function showWell(name, noMove) {
  const panel = $('wpanel');
  if (!name) { panel.style.display = 'none'; Plotly.Plots.resize(gd); setWells(); $('wacc').textContent = ''; return; }
  const d = WCOMP[DOMN][name];
  if (!d) { $('wacc').textContent = `${name}: sem comparação neste domínio.`; return; }
  const sc = wellScheme(), wm = META.wells.find(w => w.name === name);
  const fp = pfind(sc === 7 ? 'fac7' : 'fac4');
  const cols = shownColors(fp), ncl = fp.colors.length - 1, wc = wellCur(sc);
  panel.style.display = 'flex';
  $('wtitle').textContent = `${name} · fácies ${wm ? wm.src : ''} · seção pelo poço (azimute ${d.az}°, poço a até ${d.perp} m da seção) · ${ZL}`;
  $('wacc').textContent = d.acc === null ? 'Acerto FAC4 poço × cubo: – (poucas amostras no intervalo)'
    : `Acerto FAC4 poço × cubo no intervalo ${META.interval.join('–')} (${ZL}): ${d.acc.toFixed(2)} (${d.n_lab} amostras)`;
  // modelled interval along the section (d.hz): cells outside it are 'não modelado'
  const [hT, hB] = META.interval.map(n => d.hz[n] || null);
  const outS = (s, z) => hT && hB && (hT[s] === null || hB[s] === null || z < hT[s] || z > hB[s]);
  const nmVal = nmMode === 'none' ? null : ncl;          // extra colour slot after the classes
  const sec = await inflate(sc === 7 ? d.sec7 : d.sec), Zs = [];
  for (let k = 0; k < d.nz; k++) {
    const row = [];
    for (let s = 0; s < d.ns; s++) { const v = sec[s * d.nz + k]; row.push(v === 255 ? null : outS(s, d.z[k]) ? nmVal : v); }
    Zs.push(row);
  }
  const cs = [], csc = cols.slice(0, ncl).concat([NM_COLOR]);
  csc.forEach((c, k) => { cs.push([k / (ncl + 1), c]); cs.push([(k + 1) / (ncl + 1), c]); });
  const traces = [{ type: 'heatmap', x: d.s, y: d.z, z: Zs, colorscale: cs, zmin: -0.5, zmax: ncl + 0.5, showscale: false,
    hovertemplate: `dist %{x:.0f} m<br>${ZL} %{y:.0f} ${ZU}<extra></extra>` }];
  META.interval.forEach((n, q) => traces.push({ type: 'scatter', mode: 'lines', x: d.s, y: d.hz[n], name: n,
    line: { color: q ? '#111111' : '#f58231', dash: 'dash', width: 1.5 }, hoverinfo: 'name' }));
  traces.push({ type: 'scatter', mode: 'lines', x: d.sw, y: d.tz, line: { color: '#000', width: 12 }, hoverinfo: 'skip', showlegend: false });
  traces.push({ type: 'scatter', mode: 'markers', x: d.sw, y: d.tz, showlegend: false,
    marker: { symbol: 'square', size: 8, color: (sc === 7 ? d.f7 : d.f4).map(f => f >= 0 ? wc(f) : '#d0d0d0') },
    hovertemplate: `poço<br>${ZL} %{y:.0f} ${ZU}<extra></extra>` });
  Plotly.react('wsec', traces, { margin: { l: 55, r: 10, t: 10, b: 40 }, showlegend: true,
    legend: { x: 0.01, y: 0.01, bgcolor: 'rgba(255,255,255,0.8)', font: { size: 11 } },
    xaxis: { title: 'distância ao longo da seção (m)' }, yaxis: { title: `${ZL} (${ZU})`, autorange: 'reversed' },
    plot_bgcolor: '#f2f2f2' }, { responsive: true, displaylogo: false });
  const tr = d.tracks, nt = 2 + META.logs.length, gap = 0.012, wdt = (1 - gap * (nt - 1)) / nt, lay = {
    margin: { l: 50, r: 10, t: 28, b: 30 }, showlegend: false, yaxis: { autorange: 'reversed', title: `${ZL} (${ZU})` } };
  // cube track: section position of each track depth = nearest trajectory sample, then the interval there
  const sAt = z => { let b = 0; for (let m = 1; m < d.tz.length; m++) if (Math.abs(d.tz[m] - z) < Math.abs(d.tz[b] - z)) b = m; return d.sw[b]; };
  const sIdx = sv => { let b = 0; for (let m = 1; m < d.s.length; m++) if (Math.abs(d.s[m] - sv) < Math.abs(d.s[b] - sv)) b = m; return b; };
  const trOut = tr.z.map(z => !!outS(sIdx(sAt(z)), z));
  const T = [], colw = f => f >= 0 ? wc(f) : '#d0d0d0';
  const colc = (f, m) => trOut[m] ? (nmMode === 'none' ? 'rgba(0,0,0,0)' : NM_COLOR) : f >= 0 ? cols[f] : '#d0d0d0';
  const ann = [];
  (sc === 7 ? ['f7w', 'f7c'] : ['f4w', 'f4c']).forEach((key, q) => {
    const xa = 'x' + (q ? q + 1 : '');
    T.push({ type: 'bar', orientation: 'h', x: tr.z.map(() => 1), y: tr.z, base: 0, xaxis: xa, yaxis: 'y', width: ZU === 'ms' ? 2 : 1.2,
      marker: { color: tr[key].map((f, m) => q ? colc(f, m) : colw(f)), line: { width: 0 } }, hoverinfo: 'skip' });
    ann.push({ text: (sc === 7 ? 'FAC7' : 'FAC4') + (q ? ' cubo' : ' poço'), xref: xa + ' domain', yref: 'paper', x: 0.5, y: 1.0, yanchor: 'bottom', showarrow: false, font: { size: 11 } });
  });
  META.logs.forEach((lg, n) => {
    const q = n + 2, xa = 'x' + (q + 1);
    T.push({ type: 'scatter', mode: 'lines', x: tr[lg.key + '_w'], y: tr.z, xaxis: xa, yaxis: 'y', line: { color: '#111', width: 1 }, name: 'poço', hovertemplate: lg.label + ' poço %{x:.3f}<extra></extra>' });
    T.push({ type: 'scatter', mode: 'lines', x: tr[lg.key + '_c'], y: tr.z, xaxis: xa, yaxis: 'y', line: { color: '#e6194b', width: 1.6 }, name: 'cubo', hovertemplate: lg.label + ' cubo %{x:.3f}<extra></extra>' });
    ann.push({ text: lg.label, xref: xa + ' domain', yref: 'paper', x: 0.5, y: 1.0, yanchor: 'bottom', showarrow: false, font: { size: 11 } });
  });
  for (let q = 0; q < nt; q++) {
    const k = 'xaxis' + (q ? q + 1 : '');
    lay[k] = { domain: [q * (wdt + gap), q * (wdt + gap) + wdt], showgrid: q >= 2, tickfont: { size: 9 }, zeroline: false };
    if (q < 2) Object.assign(lay[k], { range: [0, 1], showticklabels: false });
  }
  lay.annotations = ann.concat([{ text: 'preto = poço · vermelho = cubo na célula do poço', xref: 'paper', yref: 'paper', x: 1, y: -0.07, xanchor: 'right', showarrow: false, font: { size: 10, color: '#5f6b72' } }]);
  lay.bargap = 0;
  Plotly.react('wtracks', T, lay, { responsive: true, displaylogo: false });
  Plotly.Plots.resize(gd);
  setWells();
  if ($('wgo').checked && !noMove) {
    const near = (arr, v) => arr.reduce((b, a, i) => Math.abs(a - v) < Math.abs(arr[b] - v) ? i : b, 0);
    pos[0] = near(META.gy, d.y); pos[1] = near(META.gx, d.x);
    const zmid = 0.5 * (d.z[0] + d.z[d.z.length - 1]); pos[2] = near(GZ, zmid);
    [0, 1, 2].forEach(a => { $('s' + a).value = i2s(a, pos[a]); drawPlane(a); });
  }
}


// ---------------------------------------------------------------- section through the wells (fence)
let fence = [], fenceOpen = false, fenceTrace = null;
function wellXY(name) {       // reservoir position: mean of the facies intervals (km)
  const d = WELLS[DOMN][name];
  if (!d) return null;
  const iv = d.iv4.length ? d.iv4 : d.iv7;
  if (!iv.length) return [d.x, d.y];
  let sx = 0, sy = 0, n = 0;
  for (let s = 0; s < iv.length; s += 5) { sx += iv[s]; sy += iv[s + 1]; n++; }
  return [sx / n, sy / n];
}
const ORDER_KEY = {           // geographic orders: sort key on the reservoir position (x east, y north, km)
  ns: p => -p[1], sn: p => p[1], we: p => p[0], ew: p => -p[0],
  nwse: p => p[0] - p[1], senw: p => p[1] - p[0], swne: p => p[0] + p[1], nesw: p => -(p[0] + p[1]) };
function fenceWells() {       // wells of the section: checked ones, one facies source, or all
  const set = $('fset').value, has = w => !!WELLS[DOMN][w.name];
  let ws;
  if (set === 'all') ws = META.wells.filter(has);
  else if (set === 'checked') ws = META.wells.filter(w => has(w) && $('w_' + w.name).checked);
  else ws = META.wells.filter(w => has(w) && w.src === set);
  if (!ws.length && set === 'checked') ws = META.wells.filter(has);
  return ws.map(w => w.name);
}
function fenceOrder(mode) {
  if (mode === 'nn') return fenceAuto();
  const f = ORDER_KEY[mode];
  fence = fenceWells().map(n => [n, f(wellXY(n))]).sort((a, b) => a[1] - b[1]).map(a => a[0]);
  drawFenceList();
}
function fenceAuto() {        // nearest-neighbour path from the westernmost well (wells with data, checked)
  let left = fenceWells();
  let cur = left.reduce((a, b) => wellXY(b)[0] < wellXY(a)[0] ? b : a);
  const out = [cur];
  left = left.filter(n => n !== cur);
  while (left.length) {
    const p = wellXY(cur);
    cur = left.reduce((a, b) => Math.hypot(...wellXY(b).map((v, i) => v - p[i])) < Math.hypot(...wellXY(a).map((v, i) => v - p[i])) ? b : a);
    out.push(cur); left = left.filter(n => n !== cur);
  }
  fence = out; drawFenceList();
}
function drawFenceList() {
  $('flist').innerHTML = fence.map((n, k) => `<span class="chip" data-k="${k}" title="tirar da seção">${k + 1}. ${n}</span>`).join('');
}
async function drawFence() {
  if (fence.length < 2) { $('ftitle').textContent = 'Escolha pelo menos 2 poços.'; return; }
  fenceOpen = true;
  $('fpanel').style.display = 'flex';
  // polyline every 25 m (facies grid)
  const V = fence.map(wellXY).filter(v => v), X = [], Y = [], S = [], SV = [0];
  let s0 = 0;
  for (let q = 0; q + 1 < V.length; q++) {
    const [ax, ay] = V[q], [bx, by] = V[q + 1], L = Math.hypot(bx - ax, by - ay), n = Math.max(1, Math.ceil(L / 0.025));
    for (let m = 0; m < n; m++) { X.push(ax + (bx - ax) * m / n); Y.push(ay + (by - ay) * m / n); S.push((s0 + L * m / n) * 1000); }
    s0 += L; SV.push(s0 * 1000);
  }
  X.push(V[V.length - 1][0]); Y.push(V[V.length - 1][1]); S.push(s0 * 1000);
  const dx = META.gx[1] - META.gx[0], dy = META.gy[1] - META.gy[0];
  const FI = Y.map(y => Math.max(0, Math.min(GI - 1, Math.round((y - META.gy[0]) / dy))));
  const FJ = X.map(x => Math.max(0, Math.min(GJ - 1, Math.round((x - META.gx[0]) / dx))));
  // horizons along the fence: the ones chosen in the section panel (the interval ones are always read: they set the range)
  const hzs = [];
  for (const h of META.horizons) {
    const show = $('fh_' + h.name).checked;
    if (!(META.interval.includes(h.name) || show)) continue;
    const q = await hzData(h.name);
    if (!q) continue;
    hzs.push({ h, show, z: FI.map((i, m) => { const v = q[Math.min(NI - 1, Math.round(i / D0[0])) * NJ + Math.min(NJ - 1, Math.round(FJ[m] / D0[1]))]; return v ? v / 10 : null; }) });
  }
  // vertical range: the modelled interval plus every horizon chosen for the section
  const iv = hzs.filter(o => o.show || META.interval.includes(o.h.name)).flatMap(o => o.z.filter(v => v !== null));
  let lo = Infinity, hi = -Infinity;
  for (const v of iv) { if (v < lo) lo = v; if (v > hi) hi = v; }
  const pad = 150, zmin = iv.length ? Math.max(GZ[0], lo - pad) : GZ[0], zmax = iv.length ? Math.min(GZ[GK - 1], hi + pad) : GZ[GK - 1];
  const [di, dj, dk] = prop.d, [ni, nj, nk] = prop.n;
  const k0 = Math.max(0, Math.floor((zmin - GZ[0]) / (DZ * dk))), k1 = Math.min(nk - 1, Math.ceil((zmax - GZ[0]) / (DZ * dk)));
  const ZY = [], Zs = [];
  for (let k = k0; k <= k1; k++) {
    ZY.push(GZ[Math.min(GK - 1, k * dk)]);
    const row = [];
    for (let m = 0; m < S.length; m++) {
      const pi = Math.min(ni - 1, Math.round(FI[m] / di)), pj = Math.min(nj - 1, Math.round(FJ[m] / dj));
      row.push(value(nmCode(data[(pi * nj + pj) * nk + k], FI[m], FJ[m], ZY[ZY.length - 1])));
    }
    Zs.push(row);
  }
  const num = prop.kind === 'num';
  const traces = [{ type: 'heatmap', x: S, y: ZY, z: Zs, colorscale: colorscale(prop), reversescale: !!prop.reverse,
    zmin: num ? prop.lo : -0.5, zmax: num ? prop.hi : catMax(), showscale: num,
    colorbar: num ? { title: { text: prop.label, side: 'right' }, thickness: 12 } : undefined,
    hovertemplate: `dist %{x:.0f} m<br>${ZL} %{y:.0f} ${ZU}` + (num ? '<br>%{z:.3f}' : '') + '<extra></extra>' }];
  hzs.filter(o => o.show).forEach(o => traces.push({ type: 'scatter', mode: 'lines', x: S, y: o.z, name: o.h.name, connectgaps: false,
    line: { color: o.h.color, width: META.interval.includes(o.h.name) ? 2 : 1.4 }, hoverinfo: 'name' }));
  // wells at their vertex: facies intervals of the scheme followed by the planes
  const sc = wellScheme(), cur = wellCur(sc), wx = [], wy = [], wcol = [];
  fence.forEach((n, q) => {
    const d = WELLS[DOMN][n];
    if (!d) return;
    const ivs = sc === 7 ? d.iv7 : d.iv4, st = ZU === 'ms' ? 2 : 2;
    for (let s = 0; s < ivs.length; s += 5) {
      const z0 = ivs[s + 2], z1 = ivs[s + 3], c = ivs[s + 4];
      if (z1 < zmin || z0 > zmax) continue;
      for (let z = z0; z <= z1; z += st) { wx.push(SV[q]); wy.push(z); wcol.push(cur(c)); }
    }
  });
  SV.forEach(sv => traces.push({ type: 'scatter', mode: 'lines', x: [sv, sv], y: [zmin, zmax], line: { color: '#111', width: 0.6 },
    hoverinfo: 'skip', showlegend: false }));
  traces.push({ type: 'scatter', mode: 'markers', x: wx, y: wy, marker: { symbol: 'square', size: 7, color: wcol, line: { width: 0 } },
    hoverinfo: 'skip', showlegend: false });
  traces.push({ type: 'scatter', mode: 'markers', x: SV, y: SV.map(() => zmin), marker: { symbol: 'triangle-down', size: 12, color: '#1f3fbf' },
    text: fence, hovertemplate: '%{text}<extra></extra>', showlegend: false, cliponaxis: false });
  const ann = SV.map((sv, q) => ({ x: sv, y: zmin, yref: 'y', text: fence[q], textangle: -90, showarrow: false, yanchor: 'bottom',
    xanchor: 'center', yshift: 10, font: { size: 10 } }));
  Plotly.react('fsec', traces, { margin: { l: 60, r: 20, t: 70, b: 40 }, showlegend: true,
    legend: { orientation: 'h', x: 0, y: -0.12, font: { size: 10 } }, annotations: ann, plot_bgcolor: '#d9d9d9',
    xaxis: { title: 'distância ao longo da seção pelos poços (m)', range: [0, S[S.length - 1]] },
    yaxis: { title: `${ZL} (${ZU})`, range: [zmax, zmin] } }, { responsive: true, displaylogo: false });
  $('ftitle').textContent = `Seção pelos poços · ${prop.label} · ${fence.length} poços, ${(S[S.length - 1] / 1000).toFixed(1)} km · ${ZL}`;
  // path on top of the model in 3D
  const zt = -GZ[0] + 100, vx = V.map(v => v[0]), vy = V.map(v => v[1]);
  Plotly.restyle(gd, { x: [vx], y: [vy], z: [vx.map(() => zt)], visible: true }, [fenceTrace]);
  Plotly.Plots.resize(gd);
}
// ---------------------------------------------------------------- net-to-gross map between two horizons
const ntgCS = () => $('ntgcs').value || 'Jet';      // NTG colour map (default Jet: blue = low, red = high)
const ntgRev = () => $('ntgrev').checked;
let ntgOpen = false, ntgTrace = null;
function hzGridXY() {         // x / y grids of the horizon surfaces (shared with the horizons)
  if (!HXY) { HXY = { X: [], Y: [] }; for (let i = 0; i < NI; i++) { HXY.X.push(META.x.slice()); HXY.Y.push(new Array(NJ).fill(META.y[i])); } }
  return HXY;
}
function ntgRange(n, qt, qb) {   // top / base (domain unit) of node n clipped to the modelled interval; null = none
  const a = qt[n], b = qb[n];
  if (!a || !b) return null;
  let zt = a / 10, zb = b / 10;
  if (IVQ) { const ia = IVQ[0][n], ib = IVQ[1][n]; if (!ia || !ib) return null; zt = Math.max(zt, ia / 10); zb = Math.min(zb, ib / 10); }
  return zb > zt ? [zt, zb] : null;
}
function ntgSpec() {          // cube and 'sand' classes of the chosen NTG definition (class indices of that cube)
  const v = $('ntgsand').value, byLabel = (p, s) => p.classes.findIndex(c => c.toLowerCase().includes(s));
  const F7SEL = { oil: ['óleo', 'areia com óleo (FAC7)'], gas: ['gás', 'areia com gás (FAC7)'], cong: ['conglom', 'areia conglomerática (FAC7)'],
    brine: ['com água', 'areia com brine (FAC7)'] };
  if (F7SEL[v]) {
    const p = pfind('fac7'), k = p ? byLabel(p, F7SEL[v][0]) : -1;
    return { key: 'fac7', label: F7SEL[v][1], test: c => c === k };
  }
  if (v === 'hc') return { key: 'fac4', label: 'areia com HC (FAC4)', test: c => c === 3 };
  const m = +v;
  return { key: 'fac4', label: m === 1 ? 'FAC4 ≥ 1' : 'areias limpas (água + HC)', test: c => c >= m && c <= 3 };
}
async function drawNTG() {
  const spec = ntgSpec(), p4 = pfind(spec.key);
  if (!p4) { $('ntgstat').textContent = `Sem cubo ${spec.key.toUpperCase()} neste domínio.`; return; }
  const tn = $('ntgtop').value, bn = $('ntgbase').value;
  const qt = await hzData(tn), qb = await hzData(bn);
  if (!qt || !qb) { $('ntgstat').textContent = 'Horizonte sem dados neste domínio.'; return; }
  busy(true);
  const d4 = await propData(spec.key), water = p4.colors.length - 1, isSand = spec.test;
  const [di, dj, dk] = p4.d, [ni, nj, nk] = p4.n;
  const Z = [], G = [], ZT = [], NN = [];
  let sum = 0, cnt = 0, nsum = 0;
  for (let i = 0; i < NI; i++) {
    const rz = [], rg = [], rt = [], rn = [];
    for (let j = 0; j < NJ; j++) {
      const n = i * NJ + j, r = ntgRange(n, qt, qb);
      rt.push(qt[n] ? -(qt[n] / 10) : null);
      if (!r) { rz.push(null); rg.push(null); rn.push(null); continue; }
      const pi = Math.min(ni - 1, Math.round(Math.min(GI - 1, i * D0[0]) / di)), pj = Math.min(nj - 1, Math.round(Math.min(GJ - 1, j * D0[1]) / dj));
      const k0 = Math.max(0, Math.ceil((r[0] - GZ[0]) / (DZ * dk))), k1 = Math.min(nk - 1, Math.floor((r[1] - GZ[0]) / (DZ * dk)));
      let s = 0, tot = 0;
      const b0 = (pi * nj + pj) * nk;
      for (let k = k0; k <= k1; k++) { const c = d4[b0 + k]; if (c === water) continue; tot++; if (isSand(c)) s++; }
      const v = tot ? s / tot : null;
      rz.push(v); rg.push(r[1] - r[0]); rn.push(v === null ? null : v * (r[1] - r[0]));
      if (v !== null) { sum += v; cnt++; nsum += v * (r[1] - r[0]); }
    }
    Z.push(rz); G.push(rg); ZT.push(rt); NN.push(rn);
  }
  // wells: thickness-weighted sand fraction of the measured FAC4 intervals between the same horizons
  const wx = [], wy = [], wv = [], wn = [], wt = [], dmap = [], dnet = [];
  const dyh = META.y[1] - META.y[0], dxh = META.x[1] - META.x[0];
  if ($('ntgwells').checked) META.wells.forEach(w => {
    const d = WELLS[DOMN][w.name], xy = wellXY(w.name);
    const ivs = d ? (spec.key === 'fac7' ? d.iv7 : d.iv4) : null;
    if (!d || !xy || !ivs.length) return;
    const i = Math.round((xy[1] - META.y[0]) / dyh), j = Math.round((xy[0] - META.x[0]) / dxh);
    if (i < 0 || i >= NI || j < 0 || j >= NJ) return;
    const r = ntgRange(i * NJ + j, qt, qb);
    if (!r) return;
    let s = 0, tot = 0;
    for (let q = 0; q < ivs.length; q += 5) {
      const ov = Math.min(ivs[q + 3], r[1]) - Math.max(ivs[q + 2], r[0]);
      if (ov <= 0) continue;
      tot += ov; if (isSand(ivs[q + 4])) s += ov;
    }
    if (tot < 0.5 * (r[1] - r[0])) return;               // the log must cover at least half of the interval
    const v = s / tot, m = Z[i][j], g = r[1] - r[0], nv = v * g, nm = NN[i][j];
    wx.push(xy[0]); wy.push(xy[1]); wv.push(v); wn.push(nv);
    wt.push(`${w.name}<br>NTG poço ${v.toFixed(2)} · mapa ${m === null ? '–' : m.toFixed(2)}` +
      `<br>esp. líquida poço ${nv.toFixed(1)} · mapa ${nm === null ? '–' : nm.toFixed(1)} ${ZU} (total ${g.toFixed(1)} ${ZU})` +
      `<br>log cobre ${(100 * tot / g).toFixed(0)} % do intervalo`);
    if (m !== null) { dmap.push(m - v); dnet.push(nm - nv); }
  });
  busy(false);
  ntgOpen = true; probOpen = false;
  $('npanel').style.display = 'flex';
  const lbl = spec.label, net = $('ntgmode').value === 'net';
  const V = net ? NN : Z, WV = net ? wn : wv, DM = net ? dnet : dmap, fx = net ? 1 : 2, un = net ? ' ' + ZU : '';
  let vmin = Infinity, vmax = -Infinity;          // colour range = min / max of the computed map and well values
  const ext = x => { if (x !== null && isFinite(x)) { if (x < vmin) vmin = x; if (x > vmax) vmax = x; } };
  V.forEach(r => r.forEach(ext));               // map only: wells outside the map range saturate
  if (!isFinite(vmin)) { vmin = 0; vmax = 1; }
  if (vmax - vmin < 1e-6) { vmin -= net ? 0.5 : 0.01; vmax += net ? 0.5 : 0.01; }
  const vname = net ? `Esp. líquida (${ZU})` : 'NTG';
  const mean = cnt ? (net ? nsum : sum) / cnt : NaN;
  $('ntitle').textContent = `${net ? 'Espessura líquida' : 'NTG'} ${tn} → ${bn} (dentro de ${META.interval.join('–')}) · areia = ${lbl} · ${ZL} · média do mapa ${mean.toFixed(fx)}${un}`;
  const wm = WV.length ? WV.reduce((a, b) => a + b, 0) / WV.length : NaN;
  const bias = DM.length ? DM.reduce((a, b) => a + b, 0) / DM.length : NaN;
  $('ntgstat').textContent = `Média do mapa ${mean.toFixed(fx)}${un}` + (WV.length ? ` · ${WV.length} poços: média ${wm.toFixed(fx)}${un}, mapa − poço ${bias >= 0 ? '+' : ''}${bias.toFixed(fx)}${un} nos poços` : '');
  const CD = Z.map((r, i) => r.map((v, j) => [v, G[i][j], NN[i][j]]));
  const traces = [{ type: 'heatmap', x: META.x, y: META.y, z: V, customdata: CD, text: mapHoverText(), zmin: vmin, zmax: vmax, zsmooth: $('ntgsmooth').checked ? 'best' : false, colorscale: ntgCS(), reversescale: ntgRev(),
    colorbar: { title: { text: vname, side: 'right' }, thickness: 12 },
    hovertemplate: `NTG %{customdata[0]:.2f}<br>esp. líquida %{customdata[2]:.1f} ${ZU}<br>espessura total ${ZU === 'ms' ? '(tempo) ' : ''}%{customdata[1]:.0f} ${ZU}<br>%{text}<extra></extra>` }];
  if (WV.length) traces.push({ type: 'scatter', mode: 'markers+text', x: wx, y: wy, text: wt.map(s => s.split('<br>')[0]),
    textposition: 'top center', textfont: { size: 9 }, hovertext: wt, hoverinfo: 'text',
    marker: { size: 11, color: WV, cmin: vmin, cmax: vmax, colorscale: ntgCS(), reversescale: ntgRev(), line: { color: '#000', width: 1.2 } }, showlegend: false });
  Plotly.react('nmap', traces, { margin: { l: 55, r: 20, t: 10, b: 40 }, plot_bgcolor: '#e5e5e5',
    ...mapAxes() },
    { responsive: true, displaylogo: false });
  if (ntgTrace !== null) {
    const on = $('ntg3d').checked, H = hzGridXY();
    Plotly.restyle(gd, on ? { x: [H.X], y: [H.Y], z: [ZT], surfacecolor: [V], customdata: [V], colorscale: [ntgCS()], reversescale: [ntgRev()],
      cmin: vmin, cmax: vmax, 'colorbar.title.text': vname, hovertemplate: `${vname} %{customdata:.${fx}f}<extra></extra>`, visible: true } : { visible: false }, [ntgTrace]);
    placeBars();
  }
  Plotly.Plots.resize(gd);
}
// ---------------------------------------------------------------- facies probability map (s11 posterior)
let probOpen = false;
async function drawProb() {
  const p = pfind($('pbcls').value);
  if (!p) { $('pbstatus').textContent = 'Sem probabilidades de fácies neste domínio (falta time_FACP).'; return; }
  const tn = $('pbtop').value, bn = $('pbbase').value;
  const qt = await hzData(tn), qb = await hzData(bn);
  if (!qt || !qb) { $('pbstatus').textContent = 'Horizonte sem dados neste domínio.'; return; }
  busy(true);
  const d = await propData(p.key), useMax = $('pbstat').value === 'max', interp = $('pbsmooth').checked;
  const frac = $('pbstat').value === 'frac', p7 = pfind('fac7'), d7 = frac && p7 && p.f7 >= 0 ? await propData('fac7') : null;
  if (frac && !d7) { busy(false); $('pbstatus').textContent = 'Sem cubo FAC7 neste domínio.'; return; }
  const [di, dj, dk] = p.d, [ni, nj, nk] = p.n;
  const Z = [], G = [], ZT = [];
  let sum = 0, cnt = 0;
  for (let i = 0; i < NI; i++) {
    const rz = [], rg = [], rt = [];
    for (let j = 0; j < NJ; j++) {
      const n = i * NJ + j, r = ntgRange(n, qt, qb);
      rt.push(qt[n] ? -(qt[n] / 10) : null);
      if (!r) { rz.push(null); rg.push(null); continue; }
      if (d7) {                                    // fraction of the class in the final FAC7 column (full facies grid)
        const [di7, dj7, dk7] = p7.d, [ni7, nj7, nk7] = p7.n, w7 = p7.colors.length - 1;
        const qi = Math.min(ni7 - 1, Math.round(Math.min(GI - 1, i * D0[0]) / di7)), qj = Math.min(nj7 - 1, Math.round(Math.min(GJ - 1, j * D0[1]) / dj7));
        const k0 = Math.max(0, Math.ceil((r[0] - GZ[0]) / (DZ * dk7))), k1 = Math.min(nk7 - 1, Math.floor((r[1] - GZ[0]) / (DZ * dk7)));
        let s7 = 0, t7 = 0;
        const b7 = (qi * nj7 + qj) * nk7;
        for (let k = k0; k <= k1; k++) { const c = d7[b7 + k]; if (c === w7 || c >= 250) continue; t7++; if (c === p.f7) s7++; }
        const v = t7 ? s7 / t7 : null;
        rz.push(v); rg.push(r[1] - r[0]);
        if (v !== null) { sum += v; cnt++; }
        continue;
      }
      // trilinear interpolation of the (coarser) probability cube, sampled every DZ along the column;
      // interpolation off = nearest node / sample
      let fi = Math.min(ni - 1, Math.min(GI - 1, i * D0[0]) / di), fj = Math.min(nj - 1, Math.min(GJ - 1, j * D0[1]) / dj);
      if (!interp) { fi = Math.round(fi); fj = Math.round(fj); }
      const i0 = Math.floor(fi), j0 = Math.floor(fj), i1 = Math.min(ni - 1, i0 + 1), j1 = Math.min(nj - 1, j0 + 1), ai = fi - i0, aj = fj - j0;
      const NB = [[i0, j0, (1 - ai) * (1 - aj)], [i1, j0, ai * (1 - aj)], [i0, j1, (1 - ai) * aj], [i1, j1, ai * aj]]
        .filter(q => q[2] > 1e-6).map(q => [(q[0] * nj + q[1]) * nk, q[2]]);
      let s = 0, tot = 0, mx = 0;
      const ns = Math.max(1, Math.round((r[1] - r[0]) / DZ));
      for (let m = 0; m < ns; m++) {
        let fk = (r[0] + (m + 0.5) * (r[1] - r[0]) / ns - GZ[0]) / (DZ * dk);
        if (fk < 0 || fk > nk - 1) continue;
        if (!interp) fk = Math.round(fk);
        const k0 = Math.floor(fk), k1 = Math.min(nk - 1, k0 + 1), ak = fk - k0;
        let vs = 0, ws = 0;
        for (const [b, w] of NB) {
          const c0 = d[b + k0], c1 = d[b + k1];
          if (c0 !== 255) { vs += w * (1 - ak) * c0; ws += w * (1 - ak); }
          if (c1 !== 255 && ak > 0) { vs += w * ak * c1; ws += w * ak; }
        }
        if (ws < 0.2) continue;                    // mostly outside the modelled interval / water
        const v = vs / ws / 254; tot++; s += v; if (v > mx) mx = v;
      }
      const v = tot ? (useMax ? mx : s / tot) : null;
      rz.push(v); rg.push(r[1] - r[0]);
      if (v !== null) { sum += v; cnt++; }
    }
    Z.push(rz); G.push(rg); ZT.push(rt);
  }
  // wells: thickness fraction of this facies in the FAC7 log between the same horizons
  const wx = [], wy = [], wv = [], wt = [], dmap = [];
  const dyh = META.y[1] - META.y[0], dxh = META.x[1] - META.x[0];
  if ($('pbwells').checked && p.f7 >= 0) META.wells.forEach(w => {
    const dw = WELLS[DOMN][w.name], xy = wellXY(w.name);
    if (!dw || !xy || !dw.iv7.length) return;
    const i = Math.round((xy[1] - META.y[0]) / dyh), j = Math.round((xy[0] - META.x[0]) / dxh);
    if (i < 0 || i >= NI || j < 0 || j >= NJ) return;
    const r = ntgRange(i * NJ + j, qt, qb);
    if (!r) return;
    let s = 0, tot = 0;
    for (let q = 0; q < dw.iv7.length; q += 5) {
      const ov = Math.min(dw.iv7[q + 3], r[1]) - Math.max(dw.iv7[q + 2], r[0]);
      if (ov <= 0) continue;
      tot += ov; if (dw.iv7[q + 4] === p.f7) s += ov;
    }
    if (tot < 0.5 * (r[1] - r[0])) return;
    const v = s / tot, m = Z[i][j];
    wx.push(xy[0]); wy.push(xy[1]); wv.push(v);
    wt.push(`${w.name}<br>fração no poço ${v.toFixed(2)} · mapa ${m === null ? '–' : m.toFixed(2)}<br>log cobre ${(100 * tot / (r[1] - r[0])).toFixed(0)} % do intervalo`);
    if (m !== null) dmap.push(m - v);
  });
  busy(false);
  probOpen = true; ntgOpen = false;
  $('npanel').style.display = 'flex';
  let vmin = 0, vmax = 1;
  if (!$('pbfix').checked) {
    vmin = Infinity; vmax = -Infinity;
    const ext = x => { if (x !== null && isFinite(x)) { if (x < vmin) vmin = x; if (x > vmax) vmax = x; } };
    Z.forEach(r => r.forEach(ext));              // map only: the well fractions (often 0 or 1) saturate instead
    if (!isFinite(vmin)) { vmin = 0; vmax = 1; }
    if (vmax - vmin < 1e-6) { vmin = Math.max(0, vmin - 0.01); vmax += 0.01; }
  }
  const stat = frac ? 'fração na fácies final' : useMax ? 'máximo' : 'média', vname = frac ? 'Fração FAC7' : `P ${stat}`, cs = $('pbcs').value || 'Jet', rev = $('pbrev').checked;
  const mean = cnt ? sum / cnt : NaN;
  $('ntitle').textContent = `${frac ? 'Proporção' : 'Probabilidade'} de ${p.cname} (${stat} na coluna) ${tn} → ${bn} (dentro de ${META.interval.join('–')}) · ${ZL} · média do mapa ${mean.toFixed(3)}`;
  const wm = wv.length ? wv.reduce((a, b) => a + b, 0) / wv.length : NaN;
  const bias = dmap.length ? dmap.reduce((a, b) => a + b, 0) / dmap.length : NaN;
  $('pbstatus').textContent = `Média do mapa ${mean.toFixed(3)}` + (wv.length ? ` · ${wv.length} poços: fração média ${wm.toFixed(3)}, mapa − poço ${bias >= 0 ? '+' : ''}${bias.toFixed(3)}` : '');
  const traces = [{ type: 'heatmap', x: META.x, y: META.y, z: Z, customdata: G, text: mapHoverText(), zmin: vmin, zmax: vmax, zsmooth: interp ? 'best' : false, colorscale: cs, reversescale: rev,
    colorbar: { title: { text: vname, side: 'right' }, thickness: 12 },
    hovertemplate: `${vname} %{z:.3f}<br>espessura ${ZU === 'ms' ? '(tempo) ' : ''}%{customdata:.0f} ${ZU}<br>%{text}<extra></extra>` }];
  if (wv.length) traces.push({ type: 'scatter', mode: 'markers+text', x: wx, y: wy, text: wt.map(s => s.split('<br>')[0]),
    textposition: 'top center', textfont: { size: 9 }, hovertext: wt, hoverinfo: 'text',
    marker: { size: 11, color: wv, cmin: vmin, cmax: vmax, colorscale: cs, reversescale: rev, line: { color: '#000', width: 1.2 } }, showlegend: false });
  Plotly.react('nmap', traces, { margin: { l: 55, r: 20, t: 10, b: 40 }, plot_bgcolor: '#e5e5e5',
    ...mapAxes() },
    { responsive: true, displaylogo: false });
  if (ntgTrace !== null) {
    const H = hzGridXY();
    Plotly.restyle(gd, $('pb3d').checked ? { x: [H.X], y: [H.Y], z: [ZT], surfacecolor: [Z], customdata: [Z], colorscale: [cs], reversescale: [rev],
      cmin: vmin, cmax: vmax, 'colorbar.title.text': vname, hovertemplate: `${vname} %{customdata:.3f}<extra></extra>`, visible: true } : { visible: false }, [ntgTrace]);
    placeBars();
  }
  Plotly.Plots.resize(gd);
}
function closeNTG() {
  probOpen = false;
  ntgOpen = false; $('npanel').style.display = 'none';
  if (ntgTrace !== null) { Plotly.restyle(gd, { visible: false }, [ntgTrace]); placeBars(); }
  Plotly.Plots.resize(gd);
}
function closeFence() {
  fenceOpen = false; $('fpanel').style.display = 'none';
  Plotly.restyle(gd, { visible: false }, [fenceTrace]);
  Plotly.Plots.resize(gd);
}
// ---------------------------------------------------------------- vertical domain
function domainLabels() {
  $('note').textContent = D.note;
  $('zlab').textContent = ZL;
  $('on2lab').textContent = ZU === 'ms' ? 'Fatia em tempo' : 'Fatia em profundidade';
  const v = +$('hzoff').value;
  $('vhzoff').textContent = v === 0 ? `0 ${ZU}` : (v > 0 ? `${v} ${ZU} acima` : `${-v} ${ZU} abaixo`);
  ['hzup', 'hzdn'].forEach(id => { $(id).textContent = (id === 'hzup' ? '▲ 5 ' : '▼ 5 ') + ZU; });
}
function sceneAxis() {
  Plotly.relayout(gd, { 'scene.zaxis.range': D.zrange, 'scene.zaxis.tickvals': D.ztick.map(v => -v),
    'scene.zaxis.ticktext': D.ztick.map(v => v.toFixed(0)), 'scene.zaxis.title.text': `${ZL} (${ZU})` });
  const zn = -GZ[0] + 150;
  Plotly.restyle(gd, { z: [[zn, zn], [zn, zn, zn], [zn]] }, META.north);
  setAspect();
}
async function setDomain(name) {
  if (name === DOMN) return;
  busy(true);
  const key = prop.key, zfrac = (pos[2]) / Math.max(1, GK - 1);
  useDomain(name);
  pos[2] = Math.max(0, GZ.findIndex(v => v >= D.zdefault));
  if (pos[2] < 0 || !isFinite(zfrac)) pos[2] = 0;
  $('s2').max = GK - 1; $('s2').value = pos[2];
  domainLabels();
  sceneAxis();
  META.horizons.forEach(h => { h.q = null; });
  await loadIv();
  for (const h of META.horizons) if ($('h_' + h.name).checked) await loadHz(h);
  Plotly.restyle(gd, { visible: META.horizons.map(h => hzMode === 'surf' && $('h_' + h.name).checked && !!h.q) }, META.horizons.map(h => h.trace));
  await buildWells();
  await setProp(key);
  if (ntgOpen) await drawNTG();
  if (probOpen) await drawProb();
  if ($('wsel').value) await showWell($('wsel').value, true);
  busy(false);
}

// ---------------------------------------------------------------- init
(async function init() {
  loadColors();
  const dsel = $('domain');
  dsel.innerHTML = META.domains.map(d => `<option value="${d}">${d === 'twt' ? 'Tempo (TWT, ms)' : 'Profundidade (TVDss, m)'}</option>`).join('');
  dsel.value = DOMN;
  dsel.disabled = META.domains.length < 2;
  dsel.onchange = e => setDomain(e.target.value);
  domainLabels();
  const sel = $('prop');
  PROPS.forEach(p => sel.insertAdjacentHTML('beforeend', `<option value="${p.key}">${p.label}</option>`));
  sel.onchange = async () => { await setProp(sel.value); savePrefs(); };
  [GI, GJ, GK].forEach((n, a) => {
    const s = $('s' + a); s.min = 0; s.max = n - 1; s.step = 1; s.value = i2s(a, pos[a]);
    s.oninput = () => { pos[a] = s2i(a, +s.value); drawPlane(a); };
    $('on' + a).onchange = e => { Plotly.restyle(gd, { visible: e.target.checked }, [a]); drawHzLines(); };
  });
  document.querySelectorAll('.stepper button').forEach(b => {
    b.onclick = e => { const a = +b.dataset.a; setPlane(a, pos[a] + (a === 0 && ilxlMode() ? -1 : 1) * (+b.dataset.d) * (e.shiftKey ? 10 : 1)); }; });
  [0, 1, 2].forEach(a => { $('n' + a).onchange = () => gotoPlane(a, +$('n' + a).value); });
  $('ptoggle').onclick = togglePanel;
  document.querySelectorAll('#ovl .grp button').forEach(b => { b.onclick = () => setView(b.dataset.v); });
  $('xall').onclick = () => document.querySelectorAll('#panel details').forEach(d => { d.open = true; });
  $('xnone').onclick = () => document.querySelectorAll('#panel details').forEach(d => { d.open = false; });
  document.addEventListener('keydown', e => {
    if (e.ctrlKey || e.metaKey || e.altKey || /^(INPUT|SELECT|TEXTAREA)$/.test(document.activeElement.tagName)) return;
    if (e.key === 'p' || e.key === 'P') togglePanel();
    else if (e.key === 'r' || e.key === 'R') setView('persp');
  });
  document.querySelectorAll('.grip').forEach(g => {
    g.onpointerdown = e => {
      const pn = $(g.dataset.p), h0 = pn.offsetHeight, y0 = e.clientY;
      g.setPointerCapture(e.pointerId);
      g.onpointermove = ev => { pn.style.height = Math.max(140, Math.min(window.innerHeight * 0.85, h0 - (ev.clientY - y0))) + 'px'; };
      g.onpointerup = () => { g.onpointermove = null; resizeAll(); };
    };
  });
  window.addEventListener('resize', () => setTimeout(resizeAll, 50));
  $('op').oninput = () => { const o = $('op').value / 100; $('vop').textContent = $('op').value + '%'; Plotly.restyle(gd, { opacity: o }, [0, 1, 2]); };
  $('vop').textContent = $('op').value + '%';
  const hz = $('hz');
  META.horizons.forEach((h, n) => {
    hz.insertAdjacentHTML('beforeend', `<label><input type="checkbox" id="h_${h.name}"><span class="hz-sw pick" data-pick="hz" data-k="${n}" title="clique para mudar a cor" style="background:${h.color}"></span>${h.name}${h.framework ? ' <span class="note" style="margin:0">(arcabouço)</span>' : ''}</label>`);
  });
  META.horizons.forEach(h => { $('h_' + h.name).onchange = e => toggleHz(h, e.target.checked); });
  // horizons of the well section (own selection; default: framework + interval)
  const fhz = $('fhz');
  META.horizons.forEach(h => {
    fhz.insertAdjacentHTML('beforeend', `<label><input type="checkbox" id="fh_${h.name}"${h.framework || META.interval.includes(h.name) ? ' checked' : ''}><span class="hz-sw" style="background:${h.color}"></span>${h.name}</label>`);
    $('fh_' + h.name).onchange = () => { if (fenceOpen) drawFence(); };
  });
  const fhzSet = f => e => { e.preventDefault(); META.horizons.forEach(h => { $('fh_' + h.name).checked = f(h); }); if (fenceOpen) drawFence(); };
  $('fhzall').onclick = fhzSet(() => true);
  $('fhznone').onclick = fhzSet(() => false);
  $('fhzfw').onclick = fhzSet(h => h.framework || META.interval.includes(h.name));
  $('fhz3d').onclick = fhzSet(h => $('h_' + h.name).checked);
  $('hzmode').onchange = e => setHzMode(e.target.value);
  $('hop').oninput = () => { $('vhop').textContent = $('hop').value + '%'; Plotly.restyle(gd, { opacity: $('hop').value / 100 }, META.horizons.map(h => h.trace)); };
  $('vhop').textContent = $('hop').value + '%';
  const wl = $('wells');
  const GROUPS = [['petrofísica', 'Fácies petrofísicas (Facies_petrofisica9)', 'gj'], ['derivada dos perfis', 'Fácies derivadas dos perfis', 'gd']];
  const syncGroups = () => GROUPS.forEach(([src, , id]) => {
    if (!$(id)) return;
    const ws_ = META.wells.filter(w => w.src === src), n = ws_.filter(w => $('w_' + w.name).checked).length;
    $(id).checked = n === ws_.length; $(id).indeterminate = n > 0 && n < ws_.length;
  });
  GROUPS.forEach(([src, title, id]) => {
    const ws_ = META.wells.filter(w => w.src === src);
    if (!ws_.length) return;
    wl.insertAdjacentHTML('beforeend', `<label class="wgrp"><input type="checkbox" id="${id}" checked>${title} (${ws_.length})</label>
      <div class="wlist">${ws_.map(w => `<label title="fácies ${w.src}"><input type="checkbox" id="w_${w.name}" checked>${w.name}</label>`).join('')}</div>`);
  });
  META.wells.forEach(w => { $('w_' + w.name).onchange = () => { syncGroups(); setWells(); }; });
  GROUPS.forEach(([src, , id]) => { if ($(id)) $(id).onchange = e => {
    META.wells.filter(w => w.src === src).forEach(w => { $('w_' + w.name).checked = e.target.checked; });
    syncGroups(); setWells(); }; });
  const only = src => { META.wells.forEach(w => { $('w_' + w.name).checked = w.src === src; }); syncGroups(); setWells(); };
  $('wjifi').onclick = () => only('petrofísica');
  $('wder').onclick = () => only('derivada dos perfis');
  $('wlab').onchange = setWells;
  $('wall').onclick = () => { META.wells.forEach(w => $('w_' + w.name).checked = true); syncGroups(); setWells(); };
  $('wnone').onclick = () => { META.wells.forEach(w => $('w_' + w.name).checked = false); syncGroups(); setWells(); };
  $('nr').value = nrMode; $('nm').value = nmMode;      // defaults (browsers may restore old form values)
  $('nr').onchange = e => setNonres(e.target.value);
  $('nm').onchange = e => { nmMode = e.target.value; redrawFacies(); };
  $('water').onchange = e => { showWater = e.target.checked; drawLegend(); [0, 1, 2].forEach(drawPlane); if (hzColor === 'prop') refreshHz(); if (fenceOpen) drawFence(); };
  const fadd = $('fadd');
  META.wells.forEach(w => fadd.insertAdjacentHTML('beforeend', `<option value="${w.name}">${w.name} (${w.src === 'petrofísica' ? 'petrofísica' : 'derivada'})</option>`));
  fadd.onchange = () => { if (fadd.value && !fence.includes(fadd.value)) { fence.push(fadd.value); drawFenceList(); if (fenceOpen) drawFence(); } fadd.value = ''; };
  $('flist').onclick = e => { const c = e.target.closest('.chip'); if (!c) return; fence.splice(+c.dataset.k, 1); drawFenceList(); if (fenceOpen) drawFence(); };
  $('forder').onchange = e => { if (!e.target.value) return; fenceOrder(e.target.value); drawFence(); };
  $('fset').onchange = () => {   // new well set: re-apply the chosen order (nearest neighbour by default)
    fenceOrder($('forder').value || 'nn');
    if (fenceOpen || fence.length >= 2) drawFence();
  };
  $('fclear').onclick = () => { fence = []; drawFenceList(); closeFence(); };
  $('fshow').onclick = () => { if (fence.length < 2) fenceAuto(); drawFence(); };
  $('fclose').onclick = closeFence;
  ['ntgtop', 'ntgbase'].forEach((id, q) => {
    const s = $(id);
    META.horizons.forEach(h => s.insertAdjacentHTML('beforeend', `<option value="${h.name}">${h.name}</option>`));
    s.value = META.interval[q];
  });
  $('ntgcs').value = 'Jet'; $('ntgrev').checked = false;      // defaults (browsers may restore old form values)
  $('ntgmode').value = 'ntg';
  ['ntgtop', 'ntgbase', 'ntgsand', 'ntgmode', 'ntgcs', 'ntgrev', 'ntgsmooth', 'ntg3d', 'ntgwells'].forEach(id => { $(id).onchange = () => { if (ntgOpen) drawNTG(); }; });
  $('ntgshow').onclick = drawNTG;
  $('nclose').onclick = closeNTG;
  {
    const pcs = META.dom[META.domains[0]].props.filter(p => p.prob), s = $('pbcls');
    pcs.forEach(p => s.insertAdjacentHTML('beforeend', `<option value="${p.key}">${p.cname}</option>`));
    const cg = pcs.find(p => p.key === 'p2'); if (cg) s.value = cg.key;
    ['pbtop', 'pbbase'].forEach((id, q) => {
      const e = $(id);
      META.horizons.forEach(h => e.insertAdjacentHTML('beforeend', `<option value="${h.name}">${h.name}</option>`));
      e.value = META.interval[q];
    });
    $('pbstat').value = 'mean'; $('pbcs').value = 'Jet'; $('pbrev').checked = false; $('pbfix').checked = false;
    ['pbcls', 'pbtop', 'pbbase', 'pbstat', 'pbcs', 'pbrev', 'pbfix', 'pbsmooth', 'pb3d', 'pbwells'].forEach(id => { $(id).onchange = () => { if (probOpen) drawProb(); }; });
    const fw = META.framework || [], ia = fw.indexOf(META.interval[0]), ib = fw.indexOf(META.interval[1]), zs = $('pbzone');
    zs.insertAdjacentHTML('beforeend', `<option value="">personalizado (topo / base abaixo)</option>`);
    zs.insertAdjacentHTML('beforeend', `<option value="${META.interval[0]}|${META.interval[1]}">intervalo modelado: ${META.interval.join(' → ')}</option>`);
    const za = ia >= 0 ? ia : 0, zb = ib > za ? ib : fw.length - 1;
    for (let q = za; q < zb; q++) zs.insertAdjacentHTML('beforeend', `<option value="${fw[q]}|${fw[q + 1]}">zona ${q - za + 1}: ${fw[q]} → ${fw[q + 1]}</option>`);
    zs.value = `${META.interval[0]}|${META.interval[1]}`;
    zs.onchange = () => {
      if (zs.value) { const [a, b] = zs.value.split('|'); $('pbtop').value = a; $('pbbase').value = b; }
      if (probOpen) drawProb();
    };
    ['pbtop', 'pbbase'].forEach(id => $(id).addEventListener('change', () => { zs.value = ''; }));
    $('pbshow').onclick = drawProb;
    $('pbplanes').onclick = probToPlanes;
  }
  $('hzcolor').onchange = e => { hzColor = e.target.value; refreshHz(); };
  $('smooth').onchange = e => { smooth = +e.target.value; [0, 1, 2].forEach(drawPlane); };
  const setShift = v => {         // slider value: positive = up; hzOff: positive = deeper / later
    v = Math.max(-300, Math.min(300, v)); $('hzoff').value = v; hzOff = -v;
    domainLabels();
    refreshHz();
  };
  $('hzoff').oninput = () => setShift(+$('hzoff').value);
  $('hzup').onclick = () => setShift(+$('hzoff').value + 5);
  $('hzdn').onclick = () => setShift(+$('hzoff').value - 5);
  $('hz0').onclick = () => setShift(0);
  $('ex').oninput = setAspect;
  const ws = $('wsel');
  const anyComp = n => META.domains.map(d => WCOMP[d][n]).find(x => x);
  GROUPS.forEach(([src, title]) => {
    const names = META.wells.filter(w => w.src === src && anyComp(w.name)).map(w => w.name);
    if (names.length) ws.insertAdjacentHTML('beforeend', `<optgroup label="${title}">${names.map(n => {
      const c = (WCOMP[META.domains[0]] || {})[n];
      return `<option value="${n}">${n}${c && c.acc !== null ? ' · acerto ' + c.acc.toFixed(2) : ''}</option>`; }).join('')}</optgroup>`);
  });
  ws.onchange = () => showWell(ws.value);
  $('wiso').onchange = () => showWell(ws.value, true);
  $('wclose').onclick = () => { ws.value = ''; showWell(''); };
  $('reset').onclick = () => setView('persp');
  $('axmode').onchange = () => { applyAxes(); savePrefs(); };
  $('northon').onchange = e => Plotly.restyle(gd, { visible: e.target.checked }, META.north);
  await Plotly.newPlot(gd, FIG.data, FIG.layout, { responsive: true, displaylogo: false });
  // two line traces per horizon (inline, crossline)
  const lt = [];
  META.horizons.forEach(h => { h.lines = [gd.data.length + lt.length, gd.data.length + lt.length + 1];
    [0, 1].forEach(() => lt.push({ type: 'scatter3d', mode: 'lines', x: [], y: [], z: [], visible: false, showlegend: false,
      name: h.name, line: { color: h.color, width: 6 }, connectgaps: false })); });
  fenceTrace = gd.data.length + lt.length;              // path of the well section on top of the model
  lt.push({ type: 'scatter3d', mode: 'lines+markers', x: [], y: [], z: [], visible: false, showlegend: false, hoverinfo: 'skip',
    line: { color: '#1f3fbf', width: 6 }, marker: { size: 4, color: '#1f3fbf' } });
  ntgTrace = gd.data.length + lt.length;                 // NTG map draped on the top horizon
  lt.push({ type: 'surface', x: [[META.x[0]]], y: [[META.y[0]]], z: [[-GZ[0]]], visible: false, showlegend: false,
    colorscale: 'Jet', cmin: 0, cmax: 1, showscale: true, colorbar: { title: { text: 'NTG', side: 'right' }, len: 0.45, y: 0.24, thickness: 12 },
    hovertemplate: 'NTG %{customdata:.2f}<extra></extra>' });
  if (lt.length) await Plotly.addTraces(gd, lt);
  META.horizons.forEach(h => Plotly.restyle(gd, { colorscale: [[[0, h.color], [1, h.color]]] }, [h.trace]));
  sceneAxis();
  const PREFS = loadPrefs();
  if (PREFS.axmode && [...$('axmode').options].some(o => o.value === PREFS.axmode)) $('axmode').value = PREFS.axmode;
  const dets = [...document.querySelectorAll('#panel details')];
  if (Array.isArray(PREFS.open) && PREFS.open.length === dets.length) dets.forEach((d, n) => { d.open = !!PREFS.open[n]; });
  if (PREFS.collapsed) { $('app').classList.add('collapsed'); setTimeout(resizeAll, 250); }
  dets.forEach(d => d.addEventListener('toggle', savePrefs));
  window.addEventListener('pagehide', savePrefs);
  document.addEventListener('visibilitychange', () => { if (document.visibilityState === 'hidden') savePrefs(); });
  gd.on('plotly_hover', ev => {
    const p = ev.points && ev.points[0];
    if (!p || p.curveNumber > 2 || p.x === undefined) return;
    $('readout').innerHTML = readoutHTML(+p.x, +p.y, +p.z);
    $('readout').style.display = 'block';
  });
  gd.on('plotly_unhover', () => { $('readout').style.display = 'none'; });
  applyAxes();
  await loadIv();
  await buildWells();
  await setProp(pfind(PREFS.prop) ? PREFS.prop : PROPS[0].key);
  $('prop').value = prop.key;
  [0, 1, 2].forEach(a => Plotly.restyle(gd, { opacity: $('op').value / 100 }, [a]));
})();
</script>
</body></html>
"""


if __name__ == "__main__":
    main()
