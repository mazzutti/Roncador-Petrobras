"""Step 17 - fence section through the wells (the 'zig-zag' well section of the Petrel intersection window).

A polyline joins the wells in the given order (or, by default, all wells inside the grid ordered by nearest
neighbour from the westernmost one); the facies cube (or any property cube) is sampled every 12.5 m along each
segment, in TWT or depth, with the LTrace horizons, a triangle at every vertex and the facies log of each well
drawn at its vertex.

Usage:
    python -m faciesgan_export.s17_fence [--domain twt|depth] [--prop fac7|fac4|vp|...]
                                         [--wells RO_033,RO_047,...] [--out docs/figs/secao_pocos.png]
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from faciesgan_export import config as C  # noqa: E402
from faciesgan_export import readers as R  # noqa: E402
from faciesgan_export.s08_plot3d import F7_CODES, F7_DISPLAY  # noqa: E402

STEP_M = 12.5
F4 = C.FACIES4_DISPLAY
CUBES_TWT = {"fac4": "time_FAC4", "fac7": "time_FAC7", "vp": "time_VP", "vs": "time_VS", "rho": "time_RHO",
             "phi": "time_PHI", "sw": "time_SW", "vsh": "time_VSH"}
LABELS = {"fac4": "FAC4", "fac7": "FAC7", "vp": "VP (km/s)", "vs": "VS (km/s)", "rho": "ρ (g/cm³)",
          "phi": "φ", "sw": "Sw", "vsh": "Vsh"}


def well_positions(heads, wells):
    """Reservoir position of each well inside the grid: mean X, Y of its samples with facies."""
    w = wells[np.isfinite(wells.FAC7) & np.isfinite(wells.X) & np.isfinite(wells.Y)]
    pos = w.groupby("WELL")[["X", "Y"]].mean()
    names = [n for n in heads.loc[heads.inside, "well"] if n in pos.index]
    return pos.loc[names]


def nearest_order(pos):
    """Greedy nearest-neighbour path from the westernmost well."""
    left = list(pos.index)
    cur = min(left, key=lambda n: pos.loc[n, "X"])
    order = [cur]
    left.remove(cur)
    while left:
        p = pos.loc[cur, ["X", "Y"]].values
        cur = min(left, key=lambda n: float(np.hypot(*(pos.loc[n, ["X", "Y"]].values - p))))
        order.append(cur)
        left.remove(cur)
    return order


ORDERS = {"ns": lambda x, y: -y, "sn": lambda x, y: y, "we": lambda x, y: x, "ew": lambda x, y: -x,
          "nwse": lambda x, y: x - y, "senw": lambda x, y: y - x, "swne": lambda x, y: x + y,
          "nesw": lambda x, y: -(x + y)}


def geo_order(pos, mode):
    """Wells sorted by their reservoir position: ns, sn, we, ew, nwse, senw, swne, nesw."""
    key = ORDERS[mode](pos.X.values, pos.Y.values)
    return list(pos.index[np.argsort(key, kind="stable")])


def fence_path(pos, order):
    """Sample points (x, y) every STEP_M along the polyline and the distance of each vertex."""
    pts, s_vert, s0 = [], [0.0], 0.0
    xy = pos.loc[order, ["X", "Y"]].values
    for a, b in zip(xy[:-1], xy[1:]):
        L = float(np.hypot(*(b - a)))
        n = max(1, int(np.ceil(L / STEP_M)))
        f = np.arange(n) / n
        pts.append(a[None] + f[:, None] * (b - a)[None])
        s0 += L
        s_vert.append(s0)
    pts.append(xy[-1:])
    P = np.vstack(pts)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
    return P, s, np.array(s_vert)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=("twt", "depth"), default="twt")
    ap.add_argument("--prop", default="fac7")
    ap.add_argument("--wells", default="", help="comma-separated wells; with --order they are only selected, "
                                                "otherwise this is the path order")
    ap.add_argument("--source", default="all", choices=("all", "petro", "derived"),
                    help="wells with petrophysical facies (Facies_petrofisica9), derived facies, or all")
    ap.add_argument("--order", default="nn", choices=["nn"] + list(ORDERS),
                    help="nn nearest neighbour (zig-zag), ns/sn north-south, we/ew west-east, nwse/senw/swne/nesw "
                         "diagonals")
    ap.add_argument("--pad", type=float, default=150.0, help="ms / m above and below the reservoir interval")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    twt = a.domain == "twt"
    unit, zlab = ("ms", "TWT") if twt else ("m", "TVDss")

    ax_ = np.load(C.WORK / "axes.npy", allow_pickle=True).item()
    ils, xls, ts = ax_["il"], ax_["xl"], np.asarray(ax_["t"], float)
    if twt:
        cube = np.load(C.WORK / f"{CUBES_TWT[a.prop]}.npy", mmap_mode="r")
        zax = ts
    else:
        geom = json.loads((C.OUT / "geometry.json").read_text())
        zz = geom["z_tvdss_m"]
        zax = zz["start"] + zz["step"] * np.arange(zz["n"])
        cube = np.load(C.OUT / "cubes" / f"{a.prop}.npy", mmap_mode="r")
    dep = None if twt else np.load(C.WORK / "depth_of_time.npy", mmap_mode="r")

    heads = pd.read_csv(C.WORK / "well_heads.csv")
    wells = pd.read_parquet(C.WORK / "wells.parquet", columns=["WELL", "X", "Y", "TVDSS", "TWT", "FAC7", "SW"])
    pos = well_positions(heads, wells)
    if a.source != "all":
        src = dict(zip(heads.well, heads.get("facies", pd.Series([""] * len(heads)))))
        pos = pos[[(src.get(n) == "jifi") == (a.source == "petro") for n in pos.index]]
    sel = [w.strip() for w in a.wells.split(",") if w.strip() and w.strip() in pos.index]
    if sel and a.order == "nn" and a.wells:
        order = sel                                           # explicit path order
    else:
        sub = pos.loc[sel] if sel else pos
        order = nearest_order(sub) if a.order == "nn" else geo_order(sub, a.order)
    P, s, s_vert = fence_path(pos, order)
    il, xl = R.xy_to_ilxl(P[:, 0], P[:, 1])
    ii = np.clip(np.rint((il - ils[0]) / C.IL_STEP).astype(int), 0, len(ils) - 1)
    jj = np.clip(np.rint((xl - xls[0]) / C.XL_STEP).astype(int), 0, len(xls) - 1)
    print(f"fence: {len(order)} wells, {s[-1] / 1000:.1f} km, {len(s)} traces", flush=True)

    # horizons along the fence (TWT, or depth through the model's time-depth function)
    hz = {}
    for name in R.horizon_names():
        try:
            th = R.load_horizon(name)[ils[ii] - C.NHZ_IL0, xls[jj] - C.NHZ_XL0]
        except Exception:                                   # noqa: BLE001
            continue
        if not twt:
            th = np.array([np.interp(t, ts, np.asarray(dep[i, j], float)) if np.isfinite(t) else np.nan
                           for t, i, j in zip(th, ii, jj)])
        hz[name] = th
    top, base = (hz.get(n) for n in C.RESERVOIR_INTERVAL)
    z0 = np.nanmin(top) - a.pad if top is not None else zax[0]
    z1 = np.nanmax(base) + a.pad if base is not None else zax[-1]
    k0, k1 = int(np.searchsorted(zax, z0)), int(np.searchsorted(zax, z1))
    sec = np.stack([np.asarray(cube[i, j, k0:k1], float) for i, j in zip(ii, jj)], 1)     # (nz, ns)
    zs = zax[k0:k1]

    fig, axp = plt.subplots(figsize=(18, 7.5), constrained_layout=True)
    cat = a.prop in ("fac4", "fac7")
    if a.prop == "fac7":
        cols = [F7_DISPLAY[c][1] for c in F7_CODES]
        names = [F7_DISPLAY[c][0] for c in F7_CODES]
        idx = np.full(256, -1)
        for n, c in enumerate(F7_CODES):
            idx[c] = n
        img = np.where(np.isfinite(sec) & (sec >= 0), idx[np.clip(np.nan_to_num(sec), 0, 255).astype(int)], -1).astype(float)
    elif a.prop == "fac4":
        cols, names = [F4[k][1] for k in range(4)], [F4[k][0] for k in range(4)]
        img = np.where(np.isfinite(sec) & (sec >= 0) & (sec <= 3), sec, -1).astype(float)
    if cat:
        img[img < 0] = np.nan
        axp.imshow(img, cmap=ListedColormap(cols), vmin=-0.5, vmax=len(cols) - 0.5, aspect="auto",
                   interpolation="nearest", extent=(s[0], s[-1], zs[-1], zs[0]))
    else:
        im = axp.imshow(sec, cmap="viridis", aspect="auto", interpolation="nearest",
                        extent=(s[0], s[-1], zs[-1], zs[0]),
                        vmin=np.nanpercentile(sec, 1), vmax=np.nanpercentile(sec, 99))
        fig.colorbar(im, ax=axp, fraction=0.02, label=LABELS.get(a.prop, a.prop))
    axp.set_facecolor("#d9d9d9")
    for n, (name, th) in enumerate(hz.items()):
        lw = 1.6 if name in C.FRAMEWORK else 0.9
        axp.plot(s, th, color="k", lw=lw, ls="-" if name in C.FRAMEWORK else "--")
        k = int(np.nanargmin(np.abs(s - s[-1] * (0.03 + 0.05 * (n % 4)))))
        if np.isfinite(th[k]) and zs[0] < th[k] < zs[-1]:
            axp.text(s[k], th[k] - 4, name, fontsize=7, va="bottom")
    # wells: facies log at the vertex (TWT with the accepted synthetic-tie shift)
    ties = C.WORK / "well_ties.csv"
    sh = {}
    if ties.exists():
        tt = pd.read_csv(ties)
        sh = dict(zip(tt.well, np.where(tt.accepted, tt.shift_ms, 0.0)))
    wbar = s[-1] * 0.004
    for sv, name in zip(s_vert, order):
        g = wells[(wells.WELL == name) & np.isfinite(wells.FAC7)]
        z = (g.TWT + sh.get(name, 0.0)).values if twt else g.TVDSS.values
        if a.prop == "fac7" or not cat:
            f = np.array([F7_CODES.index(int(c)) if int(c) in F7_CODES else -1 for c in g.FAC7.values])
            wc = [F7_DISPLAY[c][1] for c in F7_CODES]
        else:
            f = C.facies7_to_4(g.FAC7.values, g.SW.values)
            wc = [F4[k][1] for k in range(4)]
        ok = (f >= 0) & np.isfinite(z)
        z, f = z[ok], f[ok]
        o = np.argsort(z)
        z, f = z[o], f[o]
        axp.plot([sv, sv], [zs[0], zs[-1]], color="k", lw=0.5, zorder=3)
        if len(z) > 1:
            from matplotlib.collections import LineCollection
            dz = np.diff(z)
            keep = dz < 5 * np.median(dz) + 1e-6                       # no bar across log gaps
            segs = [[(sv, z0), (sv, z1)] for z0, z1, k in zip(z[:-1], z[1:], keep) if k]
            cl = [wc[k] for k, kk in zip(f[:-1], keep) if kk]
            axp.add_collection(LineCollection(segs, colors="k", linewidths=7.5, zorder=4, capstyle="butt"))
            axp.add_collection(LineCollection(segs, colors=cl, linewidths=5.5, zorder=5, capstyle="butt",
                                              antialiaseds=False))
    axp.scatter(s_vert, np.full(len(s_vert), zs[0]), marker="v", s=70, color="#1f3fbf", zorder=5, clip_on=False)
    for sv, name in zip(s_vert, order):
        axp.text(sv, zs[0] - (zs[-1] - zs[0]) * 0.012, name, rotation=90, fontsize=7, ha="center", va="bottom")
    axp.set_xlim(s[0], s[-1])
    axp.set_ylim(zs[-1], zs[0])
    axp.set_xlabel("distância ao longo da seção pelos poços (m)")
    axp.set_ylabel(f"{zlab} ({unit})")
    axp.set_title(f"Seção pelos poços: {LABELS.get(a.prop, a.prop)} em {zlab} · {len(order)} poços, {s[-1] / 1000:.1f} km",
                  pad=46)
    if cat:
        axp.legend(handles=[Patch(color=c, label=n) for c, n in zip(cols, names)], loc="lower left", fontsize=7,
                   ncol=len(cols), framealpha=0.9)
    out = a.out or str(C.ROOT / "docs" / "figs" / f"secao_pocos_{a.prop}_{a.domain}_{a.order}_{a.source}.png")
    fig.savefig(out, dpi=110)
    print("saved", out, "| order:", ",".join(order))


if __name__ == "__main__":
    main()
