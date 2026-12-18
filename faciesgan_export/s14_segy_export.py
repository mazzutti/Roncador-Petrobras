"""Step 14 - depth cubes -> SEG-Y for import into Petrel.

Reads <OUT>/cubes/*.npy (il, xl, z) and geometry.json written by s04, writes <OUT>/segy/<name>.sgy:
    IEEE float (format 5), inline sorted, one trace per (il, xl), z = TVDSS (m, positive down).
Trace headers (Petrel 'SEG-Y general' defaults):
    inline 189, crossline 193, CDP X 181, CDP Y 185 (coordinate scalar -100 at byte 71, i.e. cm),
    sample interval 117 = DZ * 1000 (Petrel reads 5000 as 5 m for a depth volume),
    delay 109 = first depth (m).
CRS: SIRGAS2000 / UTM 24S (EPSG:31984). Import in Petrel as depth domain, template by name:
    fac4 -> discrete, 0 non-reservoir, 1 shaly sand, 2 brine sand, 3 HC sand
    fac7 -> discrete Ji-Fi codes (2, 7, 8, 9, 10, 12, 13)
Usage: python -m faciesgan_export.s14_segy_export [--only fac4,fac7]   (OUT from config / FACIESGAN_OUT)
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import segyio

from faciesgan_export import config as C

CUBES = ["vp", "vs", "rho", "phi", "sw", "vsh", "seismic", "fac4", "fac7"]


def out_grid(geom):
    """Output inline/crossline numbers, X, Y and, per output inline, the internal inline index.
    Default: the internal numbering. FACIESGAN_GRID=petrel: numbering and exact node coordinates of the
    Petrel survey (inline increasing northwards -> internal inlines reversed)."""
    il, xl = np.array(geom["il"]), np.array(geom["xl"])
    P = C.PETREL_GRID
    if not P:
        return il, xl, np.array(geom["x"]), np.array(geom["y"]), np.arange(len(il))
    pil = P["il0"] + P["il_sign"] * (il - P["il_ref"])
    pxl = P["xl0"] + (xl - P["xl_ref"])
    order = np.argsort(pil)
    pil = pil[order]
    x = P["x0"] + P["dx_per_xl"] * (pxl - P["xl0"])
    y = P["y0"] + P["dy_per_il"] * (pil - P["il0"])
    return pil, pxl, x, y, order


def twt_window(ts):
    """(first sample index, n, exported first TWT) of the exported TWT window."""
    dt = float(ts[1] - ts[0])
    P = C.PETREL_GRID
    if not P:
        return 0, len(ts), float(ts[0])
    t0, t1 = P["twt"]
    k0 = int(round((t0 - P["twt_shift_ms"] - ts[0]) / dt))
    n = int(round((t1 - t0) / dt)) + 1
    assert k0 >= 0 and k0 + n <= len(ts), "TWT window outside the modelling grid"
    return k0, n, t0


def write(name, cube, geom, path, z=None, domain="depth", k0=0, fmt=5, units=None):
    """z: {'start', 'step', 'n'} of the written vertical axis (default: geometry depth axis); domain 'depth'
    or 'time'; k0: first sample of the cube written (vertical crop); fmt 5 = IEEE float32, 8 = int8."""
    il, xl, x, y, order = out_grid(geom)
    z = z or geom["z_tvdss_m"]
    nz = z["n"]
    dtype = np.int8 if fmt == 8 else np.float32
    spec = segyio.spec()
    spec.sorting = segyio.TraceSortingFormat.INLINE_SORTING
    spec.format = fmt
    spec.samples = np.arange(nz) * z["step"] + z["start"]
    spec.ilines, spec.xlines = il.astype(int), xl.astype(int)
    dz_us = int(round(z["step"] * 1000))
    with segyio.create(str(path), spec) as f:
        txt = {1: f"FaciesGAN Roncador - {name}", 2: f"Interval {C.RESERVOIR_INTERVAL}",
               3: (f"Depth domain: TVDSS (m, positive down), sample interval {z['step']:g} m, first sample "
                   f"{z['start']:.0f} m" if domain == "depth" else
                   f"Time domain: TWT (ms), sample interval {z['step']:g} ms, first sample {z['start']:.0f} ms"),
               4: "CRS SIRGAS2000 UTM 24S EPSG:31984",
               5: "Inline 189  Crossline 193  CDP X 181  CDP Y 185  coord scalar -100 (cm)",
               6: f"Units: {units or geom['units'].get(name.upper(), 'class code' if name.startswith('fac') else '')}",
               7: (f"Survey of Petrel project roncador_04-26-resampled_Tiago; TWT shifted "
                   f"{C.PETREL_GRID['twt_shift_ms']:+g} ms vs KPSDM-14" if C.PETREL_GRID else "")}
        f.text[0] = segyio.tools.create_text_header(txt)
        f.bin.update(hns=nz, hdt=dz_us, format=fmt, mfeet=1)
        t = 0
        for a, ila in enumerate(il):
            sec = np.asarray(cube[int(order[a])])[:, k0:k0 + nz].astype(dtype)          # (nxl, nz)
            for b, xla in enumerate(xl):
                f.header[t] = {
                    segyio.su.iline: int(ila), segyio.su.xline: int(xla),
                    segyio.su.cdpx: int(round(x[b] * 100)), segyio.su.cdpy: int(round(y[a] * 100)),
                    segyio.su.sx: int(round(x[b] * 100)), segyio.su.sy: int(round(y[a] * 100)),
                    segyio.su.scalco: -100, segyio.su.cdp: t + 1, segyio.su.tracl: t + 1,
                    segyio.su.ns: nz, segyio.su.dt: dz_us, segyio.su.delrt: int(round(z["start"])),
                }
                f.trace[t] = sec[b]
                t += 1
    print(f"  {path.name}: {len(il)} x {len(xl)} traces, {nz} samples", flush=True)


PROB4 = {0: "prob_nao_reservatorio", 1: "prob_arenito_argiloso", 2: "prob_arenito_agua", 3: "prob_arenito_hc"}


def depth_window(geom):
    """(vertical axis dict, first depth index) of the exported depth volumes (petrel: TVDSS spanned by the
    exported TWT window)."""
    zd, kz0 = dict(geom["z_tvdss_m"]), 0
    if C.PETREL_GRID:
        ts = np.asarray(np.load(C.WORK / "axes.npy", allow_pickle=True).item()["t"], float)
        k0, nk, _ = twt_window(ts)
        Z = np.load(C.WORK / "depth_of_time.npy", mmap_mode="r")
        zmin = float(np.nanmin(Z[:, :, k0]))
        zmax = float(np.nanmax(Z[:, :, k0 + nk - 1]))
        za = zd["start"] + zd["step"] * np.arange(zd["n"])
        kz0 = int(np.clip(np.floor((zmin - zd["start"]) / zd["step"]), 0, zd["n"] - 1))
        kz1 = int(np.clip(np.ceil((zmax - zd["start"]) / zd["step"]), kz0, zd["n"] - 1))
        zd = {"start": float(za[kz0]), "step": zd["step"], "n": kz1 - kz0 + 1}
    return zd, kz0


def main_prob():
    """FAC4 class probabilities (ensemble + Markov posterior of s11, WORK/time_FACP.npy) as SEG-Y in TWT and
    depth. Values in percent (0-100), int8 SEG-Y (format 8) to keep the files small. Ji-Fi probabilities
    grouped like facies7_to_4 (conglomeratic sand to brine/HC by the modelled Sw). Water column and cells
    outside RESERVOIR_INTERVAL = 100 % non-reservoir, as in the facies cubes."""
    geom = json.loads((C.OUT / "geometry.json").read_text())
    ax = np.load(C.WORK / "axes.npy", allow_pickle=True).item()
    ts = np.asarray(ax["t"], float)
    dt = float(ts[1] - ts[0])
    fp = np.load(C.WORK / "time_FACP.npy", mmap_mode="r")                 # (il, xl, t, nc) posterior x 255
    classes = [int(c) for c in np.load(C.WORK / "facp_classes.npy")]
    sw = np.load(C.WORK / "time_SW.npy", mmap_mode="r")
    fw = np.load(C.WORK / "framework.npz")
    names = [str(n) for n in fw["names"]]
    top, base = (fw["horizons"][names.index(n)] for n in C.RESERVOIR_INTERVAL) if C.RESERVOIR_INTERVAL else (None, None)
    Z = np.load(C.WORK / "depth_of_time.npy", mmap_mode="r")
    za = geom["z_tvdss_m"]["start"] + geom["z_tvdss_m"]["step"] * np.arange(geom["z_tvdss_m"]["n"])
    groups = {0: [12, 13], 1: [7], 2: [8], 3: [9, 10]}
    idx = {k: [classes.index(c) for c in v if c in classes] for k, v in groups.items()}
    icg = classes.index(2) if 2 in classes else None
    print(f"probability classes (Ji-Fi) {classes} -> FAC4 {groups} (+2 by Sw)", flush=True)

    def p4_time(a):
        """(4, nxl, nt) FAC4 probability in percent of internal inline a."""
        p = np.asarray(fp[a], np.float32) / 255.0
        out = np.stack([p[..., i].sum(-1) for i in (idx[k] for k in range(4))])
        if icg is not None:
            br = np.asarray(sw[a]) >= 0.5
            out[2] += np.where(br, p[..., icg], 0)
            out[3] += np.where(br, 0, p[..., icg])
        out /= np.clip(out.sum(0, keepdims=True), 1e-6, None)
        if top is not None:                   # outside the reservoir interval (and water column): non-reservoir
            t = ts[None, :]
            outside = ~((t > top[a][:, None]) & (t <= base[a][:, None]))
            out[:, outside] = 0
            out[0][outside] = 1
        return np.rint(out * 100)

    cache = {}

    def p4(a, domain):
        if cache.get("key") != (a, domain):
            pt = p4_time(a)
            if domain == "depth":                # linear in depth along each trace (depth_of_time)
                zt = np.asarray(Z[a])
                pd_ = np.empty((4, pt.shape[1], len(za)), np.float32)
                for j in range(pt.shape[1]):
                    for k in range(4):
                        pd_[k, j] = np.interp(za, zt[j], pt[k, j])
                pt = np.rint(pd_)
            cache.update(key=(a, domain), val=pt)
        return cache["val"]

    class Cls:
        def __init__(self, k, domain):
            self.k, self.domain = k, domain

        def __getitem__(self, a):
            return p4(int(a), self.domain)[self.k]

    k0w, nk, t0 = twt_window(ts)
    zt_ax = {"start": t0, "step": dt, "n": nk}
    zd, kz0 = depth_window(geom)
    (C.OUT / "segy_twt").mkdir(exist_ok=True)
    (C.OUT / "segy").mkdir(exist_ok=True)
    for k, name in PROB4.items():
        write(name, Cls(k, "time"), geom, C.OUT / "segy_twt" / f"{name}_twt.sgy", zt_ax, "time", k0w, fmt=8,
              units="probability, percent 0-100")
    for k, name in PROB4.items():
        write(name, Cls(k, "depth"), geom, C.OUT / "segy" / f"{name}.sgy", zd, "depth", kz0, fmt=8,
              units="probability, percent 0-100")
    with segyio.open(str(C.OUT / "segy_twt" / f"{PROB4[3]}_twt.sgy"), iline=189, xline=193) as f:
        d = segyio.tools.cube(f)
        print("check:", PROB4[3], "TWT min/max", int(d.min()), int(d.max()), "samples", f.samples[0], "..", f.samples[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma-separated cube names (default: all)")
    ap.add_argument("--twt", action="store_true",
                    help="seismic in time (TWT): full stack + near/mid/far from WORK/seis_*.npy -> <OUT>/segy_twt")
    ap.add_argument("--survey", action="store_true",
                    help="facies in TWT (same survey as segy_twt) + framework horizons (TWT and depth) + import guide")
    ap.add_argument("--prob", action="store_true",
                    help="FAC4 class probabilities (s11 posterior) as int8 percent SEG-Y, TWT and depth")
    args = ap.parse_args()
    if args.prob:
        return main_prob()
    if args.twt:
        return main_twt()
    if args.survey:
        return main_survey()
    names = args.only.split(",") if args.only else CUBES
    geom = json.loads((C.OUT / "geometry.json").read_text())
    out = C.OUT / "segy"
    out.mkdir(exist_ok=True)
    print(f"SEG-Y export from {C.OUT}", flush=True)
    zd, kz0 = dict(geom["z_tvdss_m"]), 0
    if C.PETREL_GRID:              # depth window = TVDSS spanned by the exported TWT window
        ts = np.asarray(np.load(C.WORK / "axes.npy", allow_pickle=True).item()["t"], float)
        k0, nk, _ = twt_window(ts)
        Z = np.load(C.WORK / "depth_of_time.npy", mmap_mode="r")
        zmin = float(np.nanmin(Z[:, :, k0]))
        zmax = float(np.nanmax(Z[:, :, k0 + nk - 1]))
        za = zd["start"] + zd["step"] * np.arange(zd["n"])
        kz0 = int(np.clip(np.floor((zmin - zd["start"]) / zd["step"]), 0, zd["n"] - 1))
        kz1 = int(np.clip(np.ceil((zmax - zd["start"]) / zd["step"]), kz0, zd["n"] - 1))
        zd = {"start": float(za[kz0]), "step": zd["step"], "n": kz1 - kz0 + 1}
        print(f"depth window {zd['start']:.0f}-{za[kz1]:.0f} m ({zd['n']} samples)", flush=True)
    for n in names:
        cube = np.load(C.OUT / "cubes" / f"{n}.npy", mmap_mode="r")
        write(n, cube, geom, out / f"{n}.sgy", zd, "depth", kz0)
    # check: read back headers of the first file
    with segyio.open(str(out / f"{names[0]}.sgy"), iline=189, xline=193) as f:
        print("check:", names[0], "inlines", f.ilines[0], "..", f.ilines[-1], "xlines", f.xlines[0], "..",
              f.xlines[-1], "samples", f.samples[0], "..", f.samples[-1],
              "first trace X,Y", f.header[0][segyio.su.cdpx] / 100, f.header[0][segyio.su.cdpy] / 100)


def main_twt():
    """Time-domain seismic on the model grid (IL/XL step 4, 4 ms): amplitudes normalised like the depth
    'seismic' cube (geometry.json seismic_norm), full stack = mean of near/mid/far."""
    geom = json.loads((C.OUT / "geometry.json").read_text())
    ax = np.load(C.WORK / "axes.npy", allow_pickle=True).item()
    ts = np.asarray(ax["t"], float)
    assert np.array_equal(np.asarray(ax["il"]), np.array(geom["il"])) and np.array_equal(np.asarray(ax["xl"]), np.array(geom["xl"]))
    k0, nk, t0 = twt_window(ts)
    zt = {"start": t0, "step": float(ts[1] - ts[0]), "n": nk}
    norm = float(geom["seismic_norm"])
    out = C.OUT / "segy_twt"
    out.mkdir(exist_ok=True)
    st = {s: np.load(C.WORK / f"seis_{s}.npy", mmap_mode="r") for s in ("near", "mid", "far")}

    class Norm:                                   # lazy per-inline normalisation (no full cube in memory)
        def __init__(self, f):
            self.f = f

        def __getitem__(self, a):
            return np.clip(self.f(a) / norm, -1, 1).astype(np.float32)
    print(f"TWT seismic {t0:.0f}-{t0 + (nk - 1) * zt['step']:.0f} ms, dt {zt['step']:g} ms -> {out}", flush=True)
    write("seismic", Norm(lambda a: (np.asarray(st["near"][a], float) + np.asarray(st["mid"][a], float)
                                     + np.asarray(st["far"][a], float)) / 3.0), geom, out / "seismic_twt.sgy", zt, "time", k0)
    for s in st:
        write(f"seismic_{s}", Norm(lambda a, s=s: np.asarray(st[s][a], float)), geom, out / f"seismic_{s}_twt.sgy",
              zt, "time", k0)
    with segyio.open(str(out / "seismic_twt.sgy"), iline=189, xline=193) as f:
        print("check: samples", f.samples[0], "..", f.samples[-1], "ms; inlines", f.ilines[0], "..", f.ilines[-1])


def write_charisma(path, il, xl, x, y, v, fmt="%.2f"):
    """Charisma horizon ASCII: 'INLINE :' inline xline X Y Z (one line per grid node, NaN skipped)."""
    I, J = np.meshgrid(np.arange(len(il)), np.arange(len(xl)), indexing="ij")
    ok = np.isfinite(v)
    with open(path, "w") as f:
        for a, b in zip(I[ok], J[ok]):
            f.write(f"INLINE :{il[a]:7d}{xl[b]:7d}{x[b]:14.2f}{y[a]:14.2f}{fmt % v[a, b]:>12s}\n")


def main_survey():
    """Facies in TWT on the segy_twt survey + framework horizons in TWT and depth (Charisma ASCII)."""
    geom = json.loads((C.OUT / "geometry.json").read_text())
    ax = np.load(C.WORK / "axes.npy", allow_pickle=True).item()
    ts = np.asarray(ax["t"], float)
    il, xl, x, y, order = out_grid(geom)
    k0w, nk, t0 = twt_window(ts)
    dt = float(ts[1] - ts[0])
    shift = C.PETREL_GRID["twt_shift_ms"] if C.PETREL_GRID else 0.0
    zt = {"start": t0, "step": dt, "n": nk}
    out = C.OUT / "segy_twt"
    out.mkdir(exist_ok=True)
    for f in ("FAC4", "FAC7"):
        cube = np.load(C.WORK / f"time_{f}{C.FAC_SUFFIX}.npy", mmap_mode="r")
        write(f.lower(), cube, geom, out / f"{f.lower()}_twt.sgy", zt, "time", k0w)
    hz = C.OUT / "horizons"
    if not C.FAC_SUFFIX:                               # horizons are the same for every facies variant
        from faciesgan_export import readers as R
        Z = np.load(C.WORK / "depth_of_time.npy", mmap_mode="r")   # (il, xl, t) TVDSS of each time sample
        A, B = np.meshgrid(np.arange(Z.shape[0]), np.arange(Z.shape[1]), indexing="ij")
        ili, xli = np.asarray(ax["il"]), np.asarray(ax["xl"])

        def depth_of(h):
            q = (h - ts[0]) / dt
            k = np.clip(np.floor(np.nan_to_num(q)).astype(int), 0, len(ts) - 2)
            fr = np.clip(q - k, 0, 1)
            d = np.empty(h.shape, np.float64)
            for a in range(h.shape[0]):                # per inline (Z is memory-mapped)
                za = np.asarray(Z[a])
                d[a] = za[B[a], k[a]] * (1 - fr[a]) + za[B[a], k[a] + 1] * fr[a]
            d[~np.isfinite(h)] = np.nan
            return d

        def export(folder, name, h):
            (hz / folder / "twt").mkdir(parents=True, exist_ok=True)
            (hz / folder / "depth").mkdir(parents=True, exist_ok=True)
            d = depth_of(h)
            write_charisma(hz / folder / "twt" / f"{name}_twt.dat", il, xl, x, y, (h + shift)[order])
            write_charisma(hz / folder / "depth" / f"{name}_depth.dat", il, xl, x, y, d[order])
            print(f"  horizon {folder}/{name}: {np.isfinite(h).mean() * 100:.0f}% of the survey, TWT "
                  f"{np.nanmin(h) + shift:.0f}-{np.nanmax(h) + shift:.0f} ms, TVDSS {np.nanmin(d):.0f}-"
                  f"{np.nanmax(d):.0f} m", flush=True)
        # all interpreted horizons of the source the framework was built with (as interpreted, no filling)
        src = R.work_horizon_source()
        print(f"  interpreted horizons: source {src}")
        for name in R.horizon_names(src):
            full = R.load_horizon(name, src)
            export("interpreted", name, full[np.ix_(ili - C.NHZ_IL0, xli - C.NHZ_XL0)])
        # the 8 framework horizons as used to build the cubes (partial ones filled)
        fw = np.load(C.WORK / "framework.npz")
        for n, name in enumerate(str(v) for v in fw["names"]):
            export("framework_filled", name, fw["horizons"][n])
    c = [(il[0], xl[0], x[0], y[0]), (il[0], xl[-1], x[-1], y[0]), (il[-1], xl[0], x[0], y[-1])]
    bx, by = abs(x[1] - x[0]), abs(y[1] - y[0])
    note = (f"  = survey of the Petrel project roncador_04-26-resampled_Tiago; TWT shifted {shift:+g} ms vs the "
            f"KPSDM-14 data of this project (as in that project)\n" if C.PETREL_GRID else "")
    guide = f"""FaciesGAN Roncador - import into Petrel (one seismic survey)
Folder: {C.OUT}
Reservoir interval of these facies: {C.RESERVOIR_INTERVAL}

SURVEY (created by the first SEG-Y import; all files share it)
{note}  CRS SIRGAS2000 / UTM 24S (EPSG:31984)
  inlines {il[0]}..{il[-1]} step {il[1]-il[0]} ({len(il)}), crosslines {xl[0]}..{xl[-1]} step {xl[1]-xl[0]} ({len(xl)})
  corner points (inline, crossline, X, Y):
    P1 {c[0][0]} {c[0][1]} {c[0][2]:.2f} {c[0][3]:.2f}
    P2 {c[1][0]} {c[1][1]} {c[1][2]:.2f} {c[1][3]:.2f}
    P3 {c[2][0]} {c[2][1]} {c[2][2]:.2f} {c[2][3]:.2f}
  node spacing {bx:g} m along X (crosslines) x {by:g} m along Y (inlines)

1. TIME (TWT) - segy_twt/
   Import > SEG-Y seismic data (SEG-Y toolbox or 'SEG-Y seismic data (*.*)'), domain TIME, {dt:g} ms,
   {t0:.0f}-{t0 + (nk - 1) * dt:.0f} ms
   Byte locations: inline 189, crossline 193, CDP X 181, CDP Y 185 (coordinate scalar at 71 = -100)
   Files: seismic_twt.sgy (full stack), seismic_near/mid/far_twt.sgy, fac4_twt.sgy, fac7_twt.sgy
2. DEPTH (TVDSS) - segy/  (separate depth volumes on the same survey)
   Same byte locations, domain DEPTH, {C.DZ:g} m (header {int(C.DZ * 1000)} -> {C.DZ:g} m); range in the text header
   Files: vp, vs, rho, phi, sw, vsh, seismic, fac4, fac7 (.sgy)
3. FACIES TEMPLATE (after import, Settings > Info > Template -> discrete)
   fac4: 0 nao-reservatorio, 1 arenito argiloso, 2 arenito com agua, 3 arenito com HC
   fac7 (Ji-Fi): 2 areia conglomeratica, 7 shaly sand, 8 brine sand, 9 oil sand, 10 gas sand, 12 LNR, 13 UNR
   FACIES PROBABILITIES (s14 --prob): prob_nao_reservatorio, prob_arenito_argiloso, prob_arenito_agua,
   prob_arenito_hc - segy_twt/*_twt.sgy (TIME) and segy/*.sgy (DEPTH); 8-bit integer SEG-Y (format 8),
   probability in percent 0-100 (continuous template, e.g. 'Probability' / general); the 4 add up to ~100
4. HORIZONS - horizons/
   Import (on the survey / Seismic interpretation folder) > file type 'Charisma horizon (ASCII)'
   columns: 'INLINE :' inline crossline X Y Z ; <name>_twt.dat (ms) and <name>_depth.dat (TVDSS m, from
   the depth model used for the cubes)
   interpreted/      all horizons of the source used (standard: Petrel folder Horizontes_Interpretation_LTrace;
                     legacy runs: KPSDM-14 .nhz of horizontes_legado_kpsdm14/), only where interpreted
   framework_filled/ the 8 horizons used to build the cubes (partial ones filled between the full ones)
5. FACIES PROPORTION MAPS (s18) - maps/proportion/
   Import as surface > file type 'IRAP classic grid (ASCII)': irap/<zone>__<facies>_mean.irap, proportion 0-1 of
   each FAC7 facies per framework zone (and Ksis-Macae), mean of stochastic realisations of the s11 posterior
   (Ji-Fi 'Proportion' maps); details in maps/proportion/README.txt
"""
    (C.OUT / "PETREL_IMPORT.txt").write_text(guide, encoding="utf-8")
    print(guide)


if __name__ == "__main__":
    main()
