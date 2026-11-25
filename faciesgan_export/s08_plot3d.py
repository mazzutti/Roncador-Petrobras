"""Step 8 - interactive 3D viewer of the model (self-contained HTML, plotly.js + a small control panel).

The decimated depth cubes are embedded once (uint8, gzip, base64) and the slices are built in the browser,
so the page stays small and every option is available without re-running Python:
    property shown on the planes   FAC4, FAC7, VP, VS, RHO, PHI, SW, VSH, seismic
    planes                         inline / crossline / depth slice, each with its own slider and on/off
    horizons                       every LTrace horizon (depth-converted with the model), on/off, opacity
    wells                          one checkbox per well (trajectory + facies log as coloured cylinders),
                                   all / none, names on/off
    view                           plane opacity, vertical exaggeration
Water column: facies planes show it in light blue, continuous properties leave it empty.

Usage:
    .venv/Scripts/python.exe -m faciesgan_export.s08_plot3d [--di 2 --dj 4 --dk 4]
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

F4 = C.FACIES4_DISPLAY
F7_CODES = [2, 7, 8, 9, 10, 12, 13]
F7_DISPLAY = {2: ("Areia conglomerática", "#f58231"), 7: ("Arenito argiloso", "#ffe119"),
              8: ("Arenito com água", "#4363d8"), 9: ("Arenito com óleo", "#e6194b"),
              10: ("Arenito com gás", "#f032e6"), 12: ("Não-reservatório inferior (LNR)", "#4d4d4d"),
              13: ("Não-reservatório superior (UNR)", "#8c8c8c")}
WATER_COL = F4[4][1]
# (file, label, kind, colorscale)
PROPS = [("fac4", "FAC4 – fácies FaciesGAN", "cat4", None),
         ("fac7", "FAC7 – fácies Ji-Fi", "cat7", None),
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


def add_cylinder(acc, x, y, z0, z1, r, text, color, n=10):
    """Append a closed vertical cylinder (x, y in km; z elevation in m) to a mesh accumulator."""
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    cx, cy = x + r * np.cos(ang), y + r * np.sin(ang)
    base = len(acc["x"])
    acc["x"] += list(cx) + list(cx) + [x, x]
    acc["y"] += list(cy) + list(cy) + [y, y]
    acc["z"] += [z0] * n + [z1] * n + [z0, z1]
    acc["t"] += [text] * (2 * n + 2)
    b, t, cb, ct = base, base + n, base + 2 * n, base + 2 * n + 1
    for q in range(n):
        q2 = (q + 1) % n
        acc["i"] += [b + q, b + q2, cb, ct]
        acc["j"] += [b + q2, t + q2, b + q2, t + q]
        acc["k"] += [t + q, t + q, b + q, t + q2]
        acc["fc"] += [color] * 4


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


def well_traces(zg, r_km):
    """Per well inside the grid: trajectory line, facies cylinders (one mesh), name label."""
    wells = pd.read_parquet(C.WORK / "wells.parquet")
    heads = pd.read_csv(C.WORK / "well_heads.csv")
    zc, ZL, ZU = DOM["zcol"], DOM["zlabel"], DOM["zunit"]
    if zc == "TWT":
        wells = wells[np.isfinite(wells.TWT)].assign(TWT=wells.TWT + wells.WELL.map(tie_shifts()).fillna(0.0))
    traces, wmeta = [], []
    for _, h in heads.sort_values("well").iterrows():
        w = wells[wells.WELL == h.well].sort_values(zc)
        if w.empty or ("inside" in heads and not h.inside):
            continue
        x, y = h.x / 1000.0, h.y / 1000.0
        pth = w.iloc[:: max(1, len(w) // 200)]
        if h.get("trajectory", False):
            px = np.concatenate([[x, pth.X.values[0] / 1000.0], pth.X.values / 1000.0, [pth.X.values[-1] / 1000.0]])
            py = np.concatenate([[y, pth.Y.values[0] / 1000.0], pth.Y.values / 1000.0, [pth.Y.values[-1] / 1000.0]])
            pz = np.concatenate([[-zg[0] + 120, -zg[0]], -pth[zc].values, [-zg[-1]]])
        else:
            px, py, pz = [x, x], [y, y], [-zg[0] + 120, -zg[-1]]
        src = "Ji-Fi" if h.get("facies", "") == "jifi" else "derivada dos perfis"
        idx = [len(traces)]
        traces.append(go.Scatter3d(x=px, y=py, z=pz, mode="lines", line=dict(color="#111111", width=3),
                                   hoverinfo="text", text=h.well, showlegend=False, name=h.well))
        f4 = C.facies7_to_4(w.FAC7.fillna(-1).values, w.SW.values)
        ok = f4 >= 0
        zw, xw, yw = w[zc].values[ok], w.X.values[ok] / 1000.0, w.Y.values[ok] / 1000.0
        acc = dict(x=[], y=[], z=[], i=[], j=[], k=[], t=[], fc=[])
        for z0, z1, code in facies_intervals(zw, f4[ok]):
            m_ = (zw >= z0) & (zw <= z1)
            add_cylinder(acc, float(xw[m_].mean()), float(yw[m_].mean()), -z1, -z0, r_km,
                         f"{h.well} ({src})<br>{F4[code][0]}<br>{ZL} {z0:.0f}–{z1:.0f} {ZU}", F4[code][1])
        m4 = m7 = None
        if acc["x"]:
            m4 = len(traces)
            idx.append(m4)
            traces.append(go.Mesh3d(x=acc["x"], y=acc["y"], z=acc["z"], i=acc["i"], j=acc["j"], k=acc["k"],
                                    facecolor=acc["fc"], opacity=1.0, flatshading=True,
                                    lighting=dict(ambient=0.75, diffuse=0.5, specular=0.1),
                                    text=acc["t"], hoverinfo="text", showlegend=False, name=h.well))
        # the same well in the 7 Ji-Fi classes (shown when FAC7 is the plane property)
        f7 = w.FAC7.values
        ok7 = np.isin(f7, F7_CODES)
        z7, x7, y7 = w[zc].values[ok7], w.X.values[ok7] / 1000.0, w.Y.values[ok7] / 1000.0
        acc7 = dict(x=[], y=[], z=[], i=[], j=[], k=[], t=[], fc=[])
        for z0, z1, code in facies_intervals(z7, f7[ok7].astype(int)):
            m_ = (z7 >= z0) & (z7 <= z1)
            add_cylinder(acc7, float(x7[m_].mean()), float(y7[m_].mean()), -z1, -z0, r_km,
                         f"{h.well} ({src})<br>{F7_DISPLAY[code][0]}<br>{ZL} {z0:.0f}–{z1:.0f} {ZU}", F7_DISPLAY[code][1])
        if acc7["x"]:
            m7 = len(traces)
            idx.append(m7)
            traces.append(go.Mesh3d(x=acc7["x"], y=acc7["y"], z=acc7["z"], i=acc7["i"], j=acc7["j"], k=acc7["k"],
                                    facecolor=acc7["fc"], opacity=1.0, flatshading=True, visible=False,
                                    lighting=dict(ambient=0.75, diffuse=0.5, specular=0.1),
                                    text=acc7["t"], hoverinfo="text", showlegend=False, name=h.well))
        lab = len(traces)
        traces.append(go.Scatter3d(x=[x], y=[y], z=[-zg[0] + 220], mode="text", text=[h.well],
                                   textfont=dict(size=11, color="#222222"), hoverinfo="skip", showlegend=False))
        wmeta.append(dict(name=h.well, src=src, traces=idx, label=lab, m4=m4, m7=m7))
    return traces, wmeta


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="default: plots/facies_3d.html (depth) or facies_3d_twt.html")
    ap.add_argument("--domain", choices=("depth", "twt"), default="depth", help="vertical domain")
    ap.add_argument("--title", default=None)
    ap.add_argument("--well-radius", type=float, default=50.0, help="well cylinder radius in metres")
    ap.add_argument("--zoom", type=float, default=0.51, help="camera distance factor (smaller = closer)")
    ap.add_argument("--di", type=int, default=2, help="inline decimation")
    ap.add_argument("--dj", type=int, default=4, help="crossline decimation")
    ap.add_argument("--dk", type=int, default=4, help="depth decimation (samples of 5 m)")
    ap.add_argument("--fdi", type=int, default=2, help="inline decimation of the facies cubes (FAC4, FAC7)")
    ap.add_argument("--fdj", type=int, default=2, help="crossline decimation of the facies cubes")
    ap.add_argument("--fdk", type=int, default=1, help="depth decimation of the facies cubes")
    a = ap.parse_args()
    twt = a.domain == "twt"
    if twt:
        DOM.update(name="twt", zcol="TWT", zlabel="TWT", zunit="ms")
    if a.out is None:
        a.out = str(C.OUT / "plots" / ("facies_3d_twt.html" if twt else "facies_3d.html"))
    if a.title is None:
        a.title = "Roncador – modelo FaciesGAN em " + ("tempo (TWT)" if twt else "profundidade")
    out = Path(a.out)
    other = out.name.replace("_twt.html", ".html") if twt else out.stem + "_twt.html"

    geom = json.loads((C.OUT / "geometry.json").read_text())
    il, xl = np.array(geom["il"]), np.array(geom["xl"])
    zax = geom["z_tvdss_m"]
    zg = zax["start"] + zax["step"] * np.arange(zax["n"])
    if twt:                                                   # modelling time axis (ms)
        tax = np.load(C.WORK / "axes.npy", allow_pickle=True).item()
        assert list(tax["il"]) == list(il) and list(tax["xl"]) == list(xl), "time and depth grids differ"
        zg = np.asarray(tax["t"], float)
        zax = dict(start=float(zg[0]), step=float(zg[1] - zg[0]), n=len(zg))
    xs, ys = np.asarray(geom["x"]) / 1000.0, np.asarray(geom["y"]) / 1000.0
    sl = (slice(None, None, a.di), slice(None, None, a.dj), slice(None, None, a.dk))
    il_d, xl_d, z_d = il[::a.di], xl[::a.dj], zg[::a.dk]
    x_d, y_d = xs[::a.dj], ys[::a.di]
    water = water_mask(sl)
    print("decimated cube", water.shape, flush=True)

    slf = (slice(None, None, a.fdi), slice(None, None, a.fdj), slice(None, None, a.fdk))
    water_f = water_mask(slf)
    print("facies cubes", water_f.shape, flush=True)
    pmeta, pblobs = property_blobs(sl, water, slf, water_f)
    il_h, xl_h = il[::a.fdi], xl[::a.fdj]                 # horizons on the facies grid
    x_h, y_h = xs[::a.fdj], ys[::a.fdi]
    hmeta, hblobs = horizon_blobs(il_h, xl_h, il, xl)
    wtr, wmeta = well_traces(zg, a.well_radius / 1000.0)
    wcomp = well_compare(zg)

    # traces: 0-2 planes (filled in the browser), then one surface per horizon, then the wells
    p0 = dict(x=[[float(xs[0])]], y=[[float(ys[0])]], z=[[-float(zg[0])]])   # placeholder inside the grid box
    plane = dict(**p0, surfacecolor=[[0]], showscale=False, hoverinfo="skip",
                 lighting=dict(ambient=1.0, diffuse=0.0, specular=0.0))
    traces = [go.Surface(name=n, **plane) for n in ("inline", "crossline", "profundidade")]
    for h in hmeta:
        traces.append(go.Surface(**p0, surfacecolor=[[0]], visible=False,   # grid built in the browser
                                 colorscale=[[0, h["color"]], [1, h["color"]]], showscale=False, opacity=0.7,
                                 name=h["name"], hovertemplate=h["name"] + f"<br>{DOM['zlabel']} %{{customdata:.0f}} {DOM['zunit']}<extra></extra>",
                                 lighting=dict(ambient=0.8, diffuse=0.4, specular=0.05)))
    h0 = 3
    for w in wmeta:
        w["traces"] = [t + h0 + len(hmeta) for t in w["traces"]]
        w["label"] += h0 + len(hmeta)
        for k in ("m4", "m7"):
            if w[k] is not None:
                w[k] += h0 + len(hmeta)
    traces += wtr
    for n, h in enumerate(hmeta):
        h["trace"] = h0 + n
    # north arrow (+Y = UTM north) on top of the model, near the north-west corner
    xr, yr = float(np.ptp(xs)), float(np.ptp(ys))
    xa, za = float(xs.min()) + 0.07 * xr, -float(zg[0]) + 150.0
    y0, y1 = float(ys.max()) - 0.26 * yr, float(ys.max()) - 0.06 * yr
    hw, hl = 0.035 * xr, 0.06 * yr                                  # head half-width, head length
    north = [len(traces), len(traces) + 1, len(traces) + 2]
    traces.append(go.Scatter3d(x=[xa, xa], y=[y0, y1 - hl], z=[za, za], mode="lines",
                               line=dict(color="#c0392b", width=9), hoverinfo="skip", showlegend=False))
    traces.append(go.Mesh3d(x=[xa - hw, xa + hw, xa], y=[y1 - hl, y1 - hl, y1], z=[za, za, za], i=[0], j=[1], k=[2],
                            color="#c0392b", opacity=1.0, flatshading=True, hoverinfo="skip", showlegend=False,
                            lighting=dict(ambient=1.0, diffuse=0.0, specular=0.0)))
    traces.append(go.Scatter3d(x=[xa], y=[y1 + 0.04 * yr], z=[za], mode="text", text=["<b>N</b>"],
                               textfont=dict(size=20, color="#c0392b"), hoverinfo="skip", showlegend=False))

    zrange = float(zg[-1] - zg[0]) / 1000.0
    zt = np.arange(np.ceil(zg[0] / 500.0) * 500.0, zg[-1] + 1e-6, 500.0)      # positive tick labels
    ar = dict(x=float(np.ptp(xs)) / float(np.ptp(ys)), y=1.0)
    fig = go.Figure(traces)
    fig.update_layout(
        uirevision="keep", margin=dict(l=0, r=0, t=0, b=0), showlegend=False,
        # fixed box = grid extent: the scene must not re-fit to whatever is visible (hidden wells, horizons)
        scene=dict(xaxis=dict(title="X UTM (km)", range=[float(xs.min()), float(xs.max())], autorange=False),
                   yaxis=dict(title="Y UTM (km)", range=[float(ys.min()), float(ys.max())], autorange=False),
                   zaxis=dict(title=f"{DOM['zlabel']} ({DOM['zunit']})", range=[-float(zg[-1]), -float(zg[0]) + 260.0],
                              autorange=False, tickvals=list(-zt), ticktext=[f"{v:.0f}" for v in zt]),
                   aspectmode="manual", aspectratio=dict(**ar, z=2.0 * zrange / float(np.ptp(ys))),
                   camera=dict(eye=dict(x=a.zoom * 1.6, y=a.zoom * -1.6, z=a.zoom * 0.55),
                               center=dict(x=0, y=0, z=-0.07)), uirevision="keep"))
    meta = dict(title=a.title, ni=len(il_h), nj=len(xl_h), nk=len(z_d),          # ni/nj/x/y: horizon grid
                x=x_h.round(5).tolist(), y=y_h.round(5).tolist(), props=pmeta, horizons=hmeta,
                nonres_color=F4[0][1], interval=list(C.RESERVOIR_INTERVAL),
                logs=[dict(key=k, label=l) for k, _, l in LOGS],
                wells=wmeta, aspect=dict(**ar, zunit=zrange / float(np.ptp(ys))), north=north,
                d0=[a.fdi, a.fdj, a.dk], gx=xs.round(5).tolist(), gy=ys.round(5).tolist(), gz=zg.tolist(),
                gil=il.tolist(), gxl=xl.tolist(),
                petrel=[C.PETREL_IL0, C.PETREL_IL_REF, C.PETREL_XL0, C.PETREL_XL_REF],
                domain=DOM["name"], zlabel=DOM["zlabel"], zunit=DOM["zunit"], zdefault=3500.0 if twt else 3000.0,
                other=other,
                note=f"Fácies a cada {a.fdi} inlines, {a.fdj} crosslines e {a.fdk * zax['step']:.0f} {DOM['zunit']}; "
                     f"demais propriedades a cada {a.di} inlines, {a.dj} crosslines e {a.dk * zax['step']:.0f} "
                     f"{DOM['zunit']}. Inline/crossline na numeração interna (Petrel entre parênteses).")
    html = (TEMPLATE.replace("%%TITLE%%", a.title)
            .replace("%%PLOTLY%%", get_plotlyjs())
            .replace("%%FIG%%", fig.to_json())
            .replace("%%META%%", json.dumps(meta, ensure_ascii=False))
            .replace("%%PBLOBS%%", json.dumps(pblobs))
            .replace("%%HBLOBS%%", json.dumps(hblobs))
            .replace("%%WCOMP%%", json.dumps(wcomp, ensure_ascii=False)))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print("saved", out, f"{out.stat().st_size / 1e6:.1f} MB")


TEMPLATE = r"""<!doctype html>
<html lang="pt-BR"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>%%TITLE%%</title>
<style>
:root { --bg:#f6f7f8; --panel:#ffffff; --fg:#1d2327; --muted:#5f6b72; --line:#d9dee2; --accent:#0f6378; }
* { box-sizing:border-box; }
html, body { margin:0; height:100%; background:var(--bg); color:var(--fg); font:14px/1.4 system-ui, -apple-system, "Segoe UI", sans-serif; }
#app { display:flex; height:100vh; }
#panel { width:320px; flex:none; overflow-y:auto; background:var(--panel); border-right:1px solid var(--line); padding:14px 16px 24px; }
#plot { flex:1; min-width:0; position:relative; display:flex; flex-direction:column; }
#wpanel { display:none; height:48vh; flex:none; border-top:1px solid var(--line); background:var(--panel); flex-direction:column; }
#whead { display:flex; justify-content:space-between; align-items:center; padding:4px 12px; font-size:13px; }
#whead button { border:none; background:none; font-size:20px; cursor:pointer; color:var(--muted); }
#wbody { flex:1; display:flex; min-height:0; }
#wsec { flex:1.3; min-width:0; } #wtracks { flex:1; min-width:0; }
#busy { position:absolute; top:12px; left:50%; transform:translateX(-50%); background:#1d2327; color:#fff; padding:6px 12px; border-radius:6px; font-size:13px; display:none; z-index:5; }
h1 { font-size:16px; margin:0 0 4px; }
.note { color:var(--muted); font-size:12px; margin:0 0 10px; }
details { border-top:1px solid var(--line); padding:8px 0; }
summary { font-weight:600; cursor:pointer; padding:2px 0; }
label { display:flex; align-items:center; gap:6px; margin:4px 0; }
select, input[type=range] { width:100%; }
select { padding:4px; font:inherit; }
.row { margin:8px 0; }
.row .lab { display:flex; justify-content:space-between; font-size:13px; }
.row .val { color:var(--muted); font-variant-numeric:tabular-nums; }
.legend { display:grid; grid-template-columns:14px 1fr; gap:4px 8px; align-items:center; font-size:13px; margin:6px 0; }
.sw { width:14px; height:14px; border:1px solid #0003; border-radius:2px; }
.btns { display:flex; gap:6px; margin:6px 0; }
.btns button { flex:1; font:inherit; font-size:12px; padding:4px; border:1px solid var(--line); background:#fff; border-radius:4px; cursor:pointer; }
.btns button:hover { border-color:var(--accent); }
#wells { max-height:300px; overflow-y:auto; font-size:13px; }
#wells .wgrp { margin:6px 0 2px; font-weight:600; font-size:13px; }
#wells .wlist { columns:2; column-gap:10px; }
#wells .wlist label { margin:2px 0; break-inside:avoid; }
.hz-sw { width:12px; height:12px; border-radius:2px; flex:none; }
.pick { cursor:pointer; } .pick:hover { outline:2px solid var(--accent); outline-offset:1px; }
#cpop { display:none; position:fixed; z-index:20; background:var(--panel); border:1px solid var(--line); border-radius:8px;
  box-shadow:0 6px 24px #0003; padding:10px; width:212px; }
.cp-grid { display:grid; grid-template-columns:repeat(8, 1fr); gap:4px; }
.cp-sw { width:20px; height:20px; border:1px solid #0003; border-radius:3px; cursor:pointer; padding:0; }
.cp-sw:hover { outline:2px solid var(--accent); outline-offset:1px; }
.cp-row { display:flex; gap:6px; margin-top:8px; align-items:center; }
#cp-native { width:34px; height:26px; padding:0; border:1px solid var(--line); border-radius:4px; background:none; cursor:pointer; }
#cp-hex { flex:1; min-width:0; font:12px ui-monospace, monospace; padding:4px; border:1px solid var(--line); border-radius:4px; }
#cp-ok { font:inherit; font-size:12px; padding:4px 8px; border:1px solid var(--line); background:#fff; border-radius:4px; cursor:pointer; }
@media (max-width:760px) { #app { flex-direction:column; height:auto; } #panel { width:100%; border-right:none; border-bottom:1px solid var(--line); } #plot { height:80vh; } }
</style>
<script>%%PLOTLY%%</script>
</head><body>
<div id="app">
<div id="panel">
  <h1>%%TITLE%%</h1>
  <p class="note" id="note"></p>
  <div class="row"><div class="lab"><span>Domínio vertical</span></div>
    <select id="domain"><option value="depth">Profundidade (TVDss, m)</option><option value="twt">Tempo (TWT, ms)</option></select></div>
  <details open><summary>Propriedade</summary>
    <div class="row"><select id="prop"></select></div>
    <div class="row" id="nrrow"><div class="lab"><span>Não-reservatório</span></div>
      <select id="nr"><option value="none">transparente (só reservatório)</option><option value="white">branco</option><option value="gray">cinza</option></select></div>
    <div id="legend" class="legend"></div>
  </details>
  <details open><summary>Planos</summary>
    <label><input type="checkbox" id="on0" checked> Inline</label>
    <div class="row"><div class="lab"><span>Inline</span><span class="val" id="v0"></span></div><input type="range" id="s0"></div>
    <label><input type="checkbox" id="on1" checked> Crossline</label>
    <div class="row"><div class="lab"><span>Crossline</span><span class="val" id="v1"></span></div><input type="range" id="s1"></div>
    <label><input type="checkbox" id="on2" checked> Fatia em profundidade</label>
    <div class="row"><div class="lab"><span id="zlab">TVDss</span><span class="val" id="v2"></span></div><input type="range" id="s2"></div>
    <div class="row"><div class="lab"><span>Suavizar planos (só a exibição)</span></div>
      <select id="smooth"><option value="0">nenhuma</option><option value="1" selected>leve (3×3 células)</option><option value="2">forte (5×5 células)</option></select></div>
    <label><input type="checkbox" id="water" checked> Mostrar coluna d'água <span class="note" style="margin:0">(fácies)</span></label>
    <div class="row"><div class="lab"><span>Opacidade dos planos</span><span class="val" id="vop"></span></div><input type="range" id="op" min="10" max="100" step="5" value="80"></div>
  </details>
  <details open><summary>Horizontes</summary>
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
  <details open><summary>Poços</summary>
    <div class="btns"><button id="wall">Todos</button><button id="wnone">Nenhum</button></div>
    <div class="btns"><button id="wjifi">Só Ji-Fi</button><button id="wder">Só derivados</button></div>
    <label><input type="checkbox" id="wlab" checked> Mostrar nomes</label>
    <div id="wells"></div>
    <div class="legend" id="wlegend"></div>
  </details>
  <details open><summary>Comparar poço</summary>
    <div class="row"><select id="wsel"><option value="">— escolha um poço —</option></select></div>
    <label><input type="checkbox" id="wiso" checked> Mostrar só este poço no 3D</label>
    <label><input type="checkbox" id="wgo" checked> Levar os planos até o poço</label>
    <p class="note" id="wacc"></p>
  </details>
  <details><summary>Visualização</summary>
    <div class="row"><div class="lab"><span>Exagero vertical</span><span class="val" id="vex"></span></div><input type="range" id="ex" min="1" max="6" step="0.5" value="2"></div>
    <label><input type="checkbox" id="northon" checked> Mostrar seta do norte</label>
    <div class="btns"><button id="reset">Restaurar câmera</button></div>
  </details>
</div>
<div id="plot"><div id="busy">carregando…</div>
  <div id="gd" style="width:100%;flex:1;min-height:0"></div>
  <div id="wpanel"><div id="whead"><b id="wtitle"></b><button id="wclose" title="fechar">×</button></div>
    <div id="wbody"><div id="wsec"></div><div id="wtracks"></div></div></div>
</div>
</div>
<script>
const FIG = %%FIG%%;
const META = %%META%%;
const PBLOBS = %%PBLOBS%%;
const HBLOBS = %%HBLOBS%%;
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
async function propData(key) {
  if (!cache['p' + key]) {
    busy(true);
    const d = await inflate(PBLOBS[key]);          // vertical differences mod 256 -> codes
    const nk = META.props.find(p => p.key === key).n[2];
    for (let c = 0; c < d.length; c += nk) for (let k = 1; k < nk; k++) d[c + k] = (d[c + k] + d[c + k - 1]) & 255;
    cache['p' + key] = d;
    busy(false);
  }
  return cache['p' + key];
}
async function hzData(name) {
  if (!cache['h' + name]) {
    const u8 = await inflate(HBLOBS[name]), d = new Uint16Array(u8.buffer), q = new Uint32Array(d.length);
    for (let r = 0; r < d.length; r += NJ) {        // undo the row differences; half metres -> decimetres
      let acc = 0;
      for (let c = 0; c < NJ; c++) { acc = (acc + d[r + c]) & 65535; q[r + c] = acc * 5; }
    }
    cache['h' + name] = q;
  }
  return cache['h' + name];
}
const NI = META.ni, NJ = META.nj, NK = META.nk;          // coarse grid of the horizons
const GI = META.gy.length, GJ = META.gx.length, GK = META.gz.length;   // full model grid
const D0 = META.d0;
const DZ = META.gz[1] - META.gz[0];
const petrelIL = il => META.petrel[0] + (META.petrel[1] - il), petrelXL = xl => META.petrel[2] + (xl - META.petrel[3]);
function pidx(fi, fj, fk) {   // full-grid indices -> index of the shown property's own grid
  const [di, dj, dk] = prop.d, [ni, nj, nk] = prop.n;
  return [Math.min(ni - 1, Math.round(fi / di)), Math.min(nj - 1, Math.round(fj / dj)), Math.min(nk - 1, Math.round(fk / dk))];
}
let prop = META.props[0], data = null, nrMode = 'none', showWater = true;
const CAM0 = JSON.parse(JSON.stringify(FIG.layout.scene.camera));   // plotly mutates the layout camera
const NR_WHITE = '#ffffff', NR_WELL_LIGHT = '#d9d9d9';
const F4ORIG = (META.props.find(p => p.key === 'fac4') || { colors: [] }).colors.slice();   // colours baked in the well meshes
const F7ORIG = (META.props.find(p => p.key === 'fac7') || { colors: [] }).colors.slice();
let wellNR = null;            // user colour of the non-reservoir well cylinders (null = automatic)
const STORE = 'roncador3d.colors';
function saveColors() {
  try {
    localStorage.setItem(STORE, JSON.stringify({ props: Object.fromEntries(META.props.filter(p => p.colors).map(p => [p.key, p.colors])),
      hz: Object.fromEntries(META.horizons.map(h => [h.name, h.color])), wellNR }));
  } catch (e) { /* storage unavailable */ }
}
function loadColors() {
  try {
    const s = JSON.parse(localStorage.getItem(STORE) || 'null');
    if (!s) return;
    META.props.forEach(p => { if (p.colors && s.props && s.props[p.key] && s.props[p.key].length === p.colors.length) p.colors = s.props[p.key]; });
    META.horizons.forEach(h => { if (s.hz && s.hz[h.name]) h.color = s.hz[h.name]; });
    if (s.wellNR) wellNR = s.wellNR;
  } catch (e) { /* ignore */ }
}
// in-page colour popover (the native dialog alone opens at unpredictable places)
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
pop.addEventListener('click', e => {
  const b = e.target.closest('.cp-sw');
  if (b) { applyPop(b.dataset.c); closePop(); }
});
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
function wellNRColor() {
  if (wellNR) return wellNR;
  const f4 = META.props.find(p => p.key === 'fac4');
  return nrMode === 'gray' ? (f4 ? f4.colors[0] : META.nonres_color) : NR_WELL_LIGHT;
}
function onPick(el) {
  const kind = el.dataset.pick, k = +el.dataset.k;
  if (kind === 'prop') {
    pickColor(prop.colors[k], c => {
      prop.colors[k] = c;
      if (prop.nonres.includes(k) && nrMode !== 'gray') { nrMode = 'gray'; $('nr').value = 'gray'; }
      drawLegend(); [0, 1, 2].forEach(drawPlane);
      if (prop.key === 'fac4' || prop.key === 'fac7') { wellColors(); if ($('wsel').value) showWell($('wsel').value, true); }
      saveColors();
    });
  } else if (kind === 'well') {
    const sc = wellScheme(), p = META.props.find(q => q.key === (sc === 7 ? 'fac7' : 'fac4'));
    const isNR = sc === 7 ? p.nonres.includes(k) : k === 0;
    pickColor(isNR ? wellCur(sc)(k) : p.colors[k], c => {
      if (isNR) wellNR = c; else p.colors[k] = c;
      wellColors();
      if (prop.key === p.key) { drawLegend(); [0, 1, 2].forEach(drawPlane); }
      if ($('wsel').value) showWell($('wsel').value, true);
      saveColors();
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
function isNonres(q) { return prop.kind !== 'num' && prop.nonres.includes(q); }
function shownColors(p) {
  if (p.kind === 'num') return null;
  return p.colors.map((c, k) => (p.nonres.includes(k) && nrMode !== 'gray') ? NR_WHITE : c);
}
const pos = [Math.floor(GI / 2), Math.floor(GJ / 2), Math.max(0, META.gz.findIndex(v => v >= META.zdefault))];   // full grid

function colorscale(p) {
  if (p.kind !== 'num') {
    const cols = shownColors(p), n = cols.length, cs = [];
    cols.forEach((c, k) => { cs.push([k / n, c]); cs.push([(k + 1) / n, c]); });
    return cs;
  }
  return p.colorscale;
}
function value(q) {           // code -> value shown (null = empty)
  if (prop.kind !== 'num') {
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
  if (axis === 0) {           // inline: rows = depth, cols = crossline
    R = nk; Cn = nj; get = (r, c) => data[(pi * nj + c) * nk + r];
    xf = (r, c) => META.gx[c * dj]; yf = () => META.gy[idxFull]; zf = r => -META.gz[r * dk];
  } else if (axis === 1) {    // crossline: rows = depth, cols = inline
    R = nk; Cn = ni; get = (r, c) => data[(c * nj + pj) * nk + r];
    xf = () => META.gx[idxFull]; yf = (r, c) => META.gy[c * di]; zf = r => -META.gz[r * dk];
  } else {                    // depth slice: rows = inline, cols = crossline
    R = ni; Cn = nj; get = (r, c) => data[(r * nj + c) * nk + pk];
    xf = (r, c) => META.gx[c * dj]; yf = r => META.gy[r * di]; zf = () => -META.gz[idxFull];
  }
  let Q = new Uint8Array(R * Cn);
  for (let r = 0; r < R; r++) for (let c = 0; c < Cn; c++) Q[r * Cn + c] = get(r, c);
  if (smooth) Q = prop.kind === 'num' ? meanFilter(Q, R, Cn, smooth)
                                      : modeFilter(Q, R, Cn, smooth, prop.colors.length - 2, prop.colors.length - 1);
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
function hover() {
  if (prop.kind === 'num') return prop.label + ': %{surfacecolor:.3f}<extra></extra>';
  return null;
}
function drawPlane(axis) {
  const a = sliceArrays(axis, pos[axis]);
  const upd = { x: [a.X], y: [a.Y], z: [a.Z], surfacecolor: [a.S], colorscale: [colorscale(prop)],
    reversescale: [!!prop.reverse], showscale: [prop.kind === 'num' && axis === 0],
    cmin: [prop.kind === 'num' ? prop.lo : -0.5], cmax: [prop.kind === 'num' ? prop.hi : prop.colors.length - 0.5],
    hoverinfo: [prop.kind === 'num' ? 'all' : 'skip'], hovertemplate: [hover()],
    colorbar: [{ title: { text: prop.label, side: 'right' }, len: 0.6, thickness: 14 }] };
  Plotly.restyle(gd, upd, [axis]);
  const lab = axis === 0 ? `${META.gil[pos[0]]} (Petrel ${petrelIL(META.gil[pos[0]])})`
            : axis === 1 ? `${META.gxl[pos[1]]} (Petrel ${petrelXL(META.gxl[pos[1]])})` : `${META.gz[pos[2]].toFixed(0)} ${META.zunit}`;
  $('v' + axis).textContent = lab;
  if (axis < 2 && hzMode === 'lines') drawHzLines();
}
function drawLegend() {
  const el = $('legend');
  el.innerHTML = '';
  if (prop.kind === 'num') { el.style.display = 'none'; return; }
  el.style.display = 'grid';
  const cols = shownColors(prop);
  prop.classes.forEach((c, k) => {
    const hidden = (nrMode === 'none' && prop.nonres.includes(k)) || (!showWater && k === prop.colors.length - 1);
    el.insertAdjacentHTML('beforeend', `<span class="sw pick" data-pick="prop" data-k="${k}" title="clique para mudar a cor" style="background:${hidden ? 'transparent' : cols[k]};${hidden ? 'border-style:dashed' : ''}"></span><span>${c}${hidden ? ' (oculto)' : ''}</span>`);
  });
}
function wellScheme() { return prop.key === 'fac7' ? 7 : 4; }   // facies shown on the wells follows the planes
function wellCur(scheme) {    // class index -> colour of the well cylinders
  if (scheme === 7) {
    const f7 = META.props.find(p => p.key === 'fac7');
    return k => (f7.nonres.includes(k) && nrMode !== 'gray') ? (wellNR || NR_WELL_LIGHT) : f7.colors[k];
  }
  const f4 = META.props.find(p => p.key === 'fac4'), c = wellNRColor();
  return k => k === 0 ? c : (f4 ? f4.colors[k] : F4ORIG[k]);
}
function wellColors() {
  const idx = [], fcs = [];
  [[4, 'm4', F4ORIG], [7, 'm7', F7ORIG]].forEach(([sc, key, orig]) => {
    const cur = wellCur(sc);
    META.wells.forEach(w => {
      const t = w[key];
      if (t === null || t === undefined) return;
      const tr = FIG.data[t];
      if (!tr._fc0) tr._fc0 = tr.facecolor.slice();
      idx.push(t); fcs.push(tr._fc0.map(x => { const q = orig.indexOf(x); return q >= 0 ? cur(q) : x; }));
    });
  });
  if (idx.length) Plotly.restyle(gd, { facecolor: fcs }, idx);
  const sc = wellScheme(), p = META.props.find(q => q.key === (sc === 7 ? 'fac7' : 'fac4')), cur = wellCur(sc);
  if (p) $('wlegend').innerHTML = `<span></span><span class="note" style="margin:0">fácies ${sc === 7 ? 'FAC7 (Ji-Fi)' : 'FAC4'} medidas nos poços (clique na cor para mudar):</span>` +
    p.classes.slice(0, p.classes.length - 1).map((n, k) => `<span class="sw pick" data-pick="well" data-k="${k}" title="clique para mudar a cor" style="background:${cur(k)}"></span><span>${n}</span>`).join('');
}
function setNonres(mode) {
  nrMode = mode;
  if (prop.kind !== 'num') { drawLegend(); [0, 1, 2].forEach(drawPlane); }
  wellColors();
  if ($('wsel').value) showWell($('wsel').value, true);
  if (hzColor === 'prop') refreshHz();
}
async function setProp(key) {
  prop = META.props.find(p => p.key === key);
  data = await propData(key);
  $('nrrow').style.display = prop.kind === 'num' ? 'none' : 'block';
  drawLegend();
  [0, 1, 2].forEach(drawPlane);
  if (hzColor === 'prop') refreshHz();
  const sc = wellScheme();
  if (sc !== lastScheme) { lastScheme = sc; wellColors(); setWells(); if ($('wsel').value) showWell($('wsel').value, true); }
}
let lastScheme = 4;
let hzMode = 'lines', hzColor = 'fixed', hzOff = 0;
let HXY = null;               // x / y grid of the horizon surfaces (shared)
async function loadHz(h) {
  if (h.q) return;
  h.q = await hzData(h.name);
  drawHzSurface(h);
}
function hzSample(i, j, v) {  // value of the plane property at the horizon (+ offset), null = not shown
  const fk = Math.round((v / 10 + hzOff - META.gz[0]) / DZ);
  if (fk < 0 || fk >= GK) return null;
  const [pi, pj, pk] = pidx(Math.min(GI - 1, i * D0[0]), Math.min(GJ - 1, j * D0[1]), fk);
  return value(data[(pi * prop.n[1] + pj) * prop.n[2] + pk]);
}
function hzStyle(h) {         // colour attributes of a horizon trace (fixed colour or plane property)
  if (hzColor === 'fixed') return { colorscale: [[0, h.color], [1, h.color]], cmin: 0, cmax: 1 };
  return { colorscale: colorscale(prop), cmin: prop.kind === 'num' ? prop.lo : -0.5,
           cmax: prop.kind === 'num' ? prop.hi : prop.colors.length - 0.5, reversescale: !!prop.reverse };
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
    cmax: [st.cmax], reversescale: [!!st.reversescale] }, [h.trace]);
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
  const idx = [], X = [], Y = [], Zl = [], vis = [], LC = [], LCS = [], LMIN = [], LMAX = [], LREV = [];
  META.horizons.forEach(h => {
    if (h.lines === undefined) return;
    const on = hzMode === 'lines' && $('h_' + h.name).checked && h.q, st = hzStyle(h);
    [0, 1].forEach(a => {
      const show = on && $('on' + a).checked;
      const l = show ? hzLine(h, a) : { x: [], y: [], z: [], c: [] };
      idx.push(h.lines[a]); X.push(l.x); Y.push(l.y); Zl.push(l.z); vis.push(!!show);
      LC.push(hzColor === 'fixed' ? h.color : l.c); LCS.push(st.colorscale); LMIN.push(st.cmin); LMAX.push(st.cmax);
      LREV.push(!!st.reversescale);
    });
  });
  if (idx.length) Plotly.restyle(gd, { x: X, y: Y, z: Zl, visible: vis, 'line.color': LC, 'line.colorscale': LCS,
    'line.cmin': LMIN, 'line.cmax': LMAX, 'line.reversescale': LREV }, idx);
}
function refreshHz() {        // after a property / colour / offset change
  META.horizons.forEach(h => { if (h.q) drawHzSurface(h); });
  drawHzLines();
}
async function toggleHz(h, on) {
  if (on) await loadHz(h);
  Plotly.restyle(gd, { visible: on && hzMode === 'surf' }, [h.trace]);
  drawHzLines();
}
async function setHzMode(mode) {
  hzMode = mode;
  for (const h of META.horizons) if ($('h_' + h.name).checked) await loadHz(h);
  Plotly.restyle(gd, { visible: META.horizons.map(h => mode === 'surf' && $('h_' + h.name).checked) }, META.horizons.map(h => h.trace));
  drawHzLines();
}
function setWells() {
  const lab = $('wlab').checked, vis = [], idx = [], sel = $('wsel').value, iso = sel && $('wiso').checked, sc = wellScheme();
  META.wells.forEach(w => {
    const on = iso ? w.name === sel : $('w_' + w.name).checked;
    w.traces.forEach(t => { idx.push(t); vis.push(on && !(t === w.m4 && sc === 7) && !(t === w.m7 && sc === 4)); });
    idx.push(w.label); vis.push(on && (lab || iso));
  });
  Plotly.restyle(gd, { visible: vis }, idx);
}
function setAspect() {
  const ex = parseFloat($('ex').value);
  $('vex').textContent = ex + 'x';
  Plotly.relayout(gd, { 'scene.aspectratio': { x: META.aspect.x, y: META.aspect.y, z: ex * META.aspect.zunit } });
}


// ---------------------------------------------------------------- well comparison
async function showWell(name, noMove) {
  const panel = $('wpanel');
  if (!name) { panel.style.display = 'none'; Plotly.Plots.resize(gd); setWells(); $('wacc').textContent = ''; return; }
  const sc = wellScheme(), d = WCOMP[name], wm = META.wells.find(w => w.name === name);
  const fp = META.props.find(p => p.key === (sc === 7 ? 'fac7' : 'fac4'));
  const cols = (() => { const s = prop; prop = fp; const c = shownColors(fp); prop = s; return c; })();
  const ncl = fp.colors.length - 1, wc = wellCur(sc);
  panel.style.display = 'flex';
  $('wtitle').textContent = `${name} · fácies ${wm ? wm.src : ''} · seção pelo poço (azimute ${d.az}°, poço a até ${d.perp} m da seção)`;
  $('wacc').textContent = d.acc === null ? 'Acerto FAC4 poço × cubo: – (poucas amostras no intervalo)'
    : `Acerto FAC4 poço × cubo no intervalo ${META.interval.join('–')}: ${d.acc.toFixed(2)} (${d.n_lab} amostras)`;
  // section (FAC4 cube) + well facies on top
  const sec = await inflate(sc === 7 ? d.sec7 : d.sec), Zs = [];
  for (let k = 0; k < d.nz; k++) { const row = []; for (let s = 0; s < d.ns; s++) { const v = sec[s * d.nz + k]; row.push(v === 255 ? null : v); } Zs.push(row); }
  const cs = [];
  cols.slice(0, ncl).forEach((c, k) => { cs.push([k / ncl, c]); cs.push([(k + 1) / ncl, c]); });
  const traces = [{ type: 'heatmap', x: d.s, y: d.z, z: Zs, colorscale: cs, zmin: -0.5, zmax: ncl - 0.5, showscale: false,
    hovertemplate: `dist %{x:.0f} m<br>${META.zlabel} %{y:.0f} ${META.zunit}<extra></extra>` }];
  META.interval.forEach((n, q) => traces.push({ type: 'scatter', mode: 'lines', x: d.s, y: d.hz[n], name: n,
    line: { color: q ? '#111111' : '#f58231', dash: 'dash', width: 1.5 }, hoverinfo: 'name' }));
  traces.push({ type: 'scatter', mode: 'lines', x: d.sw, y: d.tz, line: { color: '#000', width: 12 }, hoverinfo: 'skip', showlegend: false });
  traces.push({ type: 'scatter', mode: 'markers', x: d.sw, y: d.tz, showlegend: false,
    marker: { symbol: 'square', size: 8, color: (sc === 7 ? d.f7 : d.f4).map(f => f >= 0 ? wc(f) : '#d0d0d0') },
    hovertemplate: `poço<br>${META.zlabel} %{y:.0f} ${META.zunit}<extra></extra>` });
  Plotly.react('wsec', traces, { margin: { l: 55, r: 10, t: 10, b: 40 }, showlegend: true,
    legend: { x: 0.01, y: 0.01, bgcolor: 'rgba(255,255,255,0.8)', font: { size: 11 } },
    xaxis: { title: 'distância ao longo da seção (m)' }, yaxis: { title: `${META.zlabel} (${META.zunit})`, autorange: 'reversed' },
    plot_bgcolor: '#f2f2f2' }, { responsive: true, displaylogo: false });
  // tracks: FAC4 well | cube, then logs well (black) vs cube (red)
  const tr = d.tracks, nt = 2 + META.logs.length, gap = 0.012, wdt = (1 - gap * (nt - 1)) / nt, lay = {
    margin: { l: 50, r: 10, t: 28, b: 30 }, showlegend: false, yaxis: { autorange: 'reversed', title: `${META.zlabel} (${META.zunit})` } };
  const T = [], colw = f => f >= 0 ? wc(f) : '#d0d0d0', colc = f => f >= 0 ? cols[f] : '#d0d0d0';
  const ann = [];
  (sc === 7 ? ['f7w', 'f7c'] : ['f4w', 'f4c']).forEach((key, q) => {
    const xa = 'x' + (q ? q + 1 : '');
    T.push({ type: 'bar', orientation: 'h', x: tr.z.map(() => 1), y: tr.z, base: 0, xaxis: xa, yaxis: 'y', width: 1.2,
      marker: { color: tr[key].map(q ? colc : colw), line: { width: 0 } }, hoverinfo: 'skip' });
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
  // 3D: isolate the well and bring the planes to it
  setWells();
  if ($('wgo').checked && !noMove) {
    const near = (arr, v) => arr.reduce((b, a, i) => Math.abs(a - v) < Math.abs(arr[b] - v) ? i : b, 0);
    pos[0] = near(META.gy, d.y); pos[1] = near(META.gx, d.x);
    const zmid = 0.5 * (d.z[0] + d.z[d.z.length - 1]); pos[2] = near(META.gz, zmid);
    [0, 1, 2].forEach(a => { $('s' + a).value = pos[a]; drawPlane(a); });
  }
}
(async function init() {
  loadColors();
  $('note').textContent = META.note;
  $('zlab').textContent = META.zlabel;
  $('vhzoff').textContent = '0 ' + META.zunit;
  ['hzup', 'hzdn'].forEach(id => { $(id).textContent = (id === 'hzup' ? '▲ 5 ' : '▼ 5 ') + META.zunit; });
  $('domain').value = META.domain;
  $('domain').onchange = e => { if (e.target.value !== META.domain) location.href = META.other; };
  const sel = $('prop');
  META.props.forEach(p => sel.insertAdjacentHTML('beforeend', `<option value="${p.key}">${p.label}</option>`));
  sel.onchange = () => setProp(sel.value);
  [GI, GJ, GK].forEach((n, a) => {
    const s = $('s' + a); s.min = 0; s.max = n - 1; s.step = 1; s.value = pos[a];
    s.oninput = () => { pos[a] = +s.value; drawPlane(a); };
    $('on' + a).onchange = e => { Plotly.restyle(gd, { visible: e.target.checked }, [a]); drawHzLines(); };
  });
  $('op').oninput = () => { const o = $('op').value / 100; $('vop').textContent = $('op').value + '%'; Plotly.restyle(gd, { opacity: o }, [0, 1, 2]); };
  $('vop').textContent = $('op').value + '%';
  const hz = $('hz');
  META.horizons.forEach((h, n) => {
    hz.insertAdjacentHTML('beforeend', `<label><input type="checkbox" id="h_${h.name}"><span class="hz-sw pick" data-pick="hz" data-k="${n}" title="clique para mudar a cor" style="background:${h.color}"></span>${h.name}${h.framework ? ' <span class="note" style="margin:0">(arcabouço)</span>' : ''}</label>`);
  });
  META.horizons.forEach(h => { $('h_' + h.name).onchange = e => toggleHz(h, e.target.checked); });
  $('hzmode').onchange = e => setHzMode(e.target.value);
  $('hop').oninput = () => { $('vhop').textContent = $('hop').value + '%'; Plotly.restyle(gd, { opacity: $('hop').value / 100 }, META.horizons.map(h => h.trace)); };
  $('vhop').textContent = $('hop').value + '%';
  const wl = $('wells');
  const GROUPS = [['Ji-Fi', 'Fácies Ji-Fi (interpretação do Petrel)', 'gj'], ['derivada dos perfis', 'Fácies derivadas dos perfis', 'gd']];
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
  $('wjifi').onclick = () => only('Ji-Fi');
  $('wder').onclick = () => only('derivada dos perfis');
  $('wlab').onchange = setWells;
  $('wall').onclick = () => { META.wells.forEach(w => $('w_' + w.name).checked = true); syncGroups(); setWells(); };
  $('wnone').onclick = () => { META.wells.forEach(w => $('w_' + w.name).checked = false); syncGroups(); setWells(); };
  $('nr').onchange = e => setNonres(e.target.value);
  $('water').onchange = e => { showWater = e.target.checked; drawLegend(); [0, 1, 2].forEach(drawPlane); if (hzColor === 'prop') refreshHz(); };
  $('hzcolor').onchange = e => { hzColor = e.target.value; refreshHz(); };
  $('smooth').onchange = e => { smooth = +e.target.value; [0, 1, 2].forEach(drawPlane); };
  const setShift = v => {         // slider value: positive = up; hzOff: positive = deeper
    v = Math.max(-300, Math.min(300, v)); $('hzoff').value = v; hzOff = -v;
    const u = META.zunit;
    $('vhzoff').textContent = v === 0 ? `0 ${u}` : (v > 0 ? `${v} ${u} acima` : `${-v} ${u} abaixo`);
    refreshHz();
  };
  $('hzoff').oninput = () => setShift(+$('hzoff').value);
  $('hzup').onclick = () => setShift(+$('hzoff').value + 5);
  $('hzdn').onclick = () => setShift(+$('hzoff').value - 5);
  $('hz0').onclick = () => setShift(0);
  $('ex').oninput = setAspect;
  const ws = $('wsel');
  GROUPS.forEach(([src, title]) => {
    const names = Object.keys(WCOMP).filter(n => (META.wells.find(w => w.name === n) || {}).src === src);
    if (names.length) ws.insertAdjacentHTML('beforeend', `<optgroup label="${title}">${names.map(n =>
      `<option value="${n}">${n}${WCOMP[n].acc === null ? '' : ' · acerto ' + WCOMP[n].acc.toFixed(2)}</option>`).join('')}</optgroup>`);
  });
  ws.onchange = () => showWell(ws.value);
  $('wiso').onchange = () => showWell(ws.value, true);
  $('wclose').onclick = () => { ws.value = ''; showWell(''); };
  $('reset').onclick = () => Plotly.relayout(gd, { 'scene.camera': JSON.parse(JSON.stringify(CAM0)) });
  $('northon').onchange = e => Plotly.restyle(gd, { visible: e.target.checked }, META.north);
  await Plotly.newPlot(gd, FIG.data, FIG.layout, { responsive: true, displaylogo: false });
  // two line traces per horizon (inline, crossline), appended after the wells
  const lt = [];
  META.horizons.forEach(h => { h.lines = [gd.data.length + lt.length, gd.data.length + lt.length + 1];
    [0, 1].forEach(() => lt.push({ type: 'scatter3d', mode: 'lines', x: [], y: [], z: [], visible: false, showlegend: false,
      name: h.name, line: { color: h.color, width: 6 }, hovertemplate: h.name + '<br>' + (META.domain === 'twt' ? '−TWT' : 'elevação') + ' %{z:.0f} ' + META.zunit + '<extra></extra>', connectgaps: false })); });
  if (lt.length) await Plotly.addTraces(gd, lt);
  META.horizons.forEach(h => Plotly.restyle(gd, { colorscale: [[[0, h.color], [1, h.color]]] }, [h.trace]));
  setAspect();
  wellColors();
  await setProp(META.props[0].key);
  [0, 1, 2].forEach(a => Plotly.restyle(gd, { opacity: $('op').value / 100 }, [a]));
})();
</script>
</body></html>
"""


if __name__ == "__main__":
    main()
