"""Step 15 - figures for the process documentation (docs/processo_facies.html).

Run after the pipeline (s11 with --dump-section for the ensemble figures, s07, s14 --prob):
    python -m faciesgan_export.s11_facies_ensemble --dump-section <inline index>   (WORK/doc_ensemble_section.npz)
    python -m faciesgan_export.s15_doc_figures                                     (docs/figs/*.png)
Every figure is drawn from the current WORK / OUT products, so the documentation can be regenerated
whenever the cubes change.
"""

from __future__ import annotations

import json
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from faciesgan_export import config as C  # noqa: E402
from faciesgan_export import readers as R  # noqa: E402
from faciesgan_export.s03_model import zone_coords_cube  # noqa: E402

FIG = C.ROOT / "docs" / "figs"
F4_COL = [C.FACIES4_DISPLAY[k][1] for k in range(4)]
F4_NAME = [C.FACIES4_DISPLAY[k][0] for k in range(4)]
F4_CM = ListedColormap(F4_COL)
ORIG_SURVEY = (1655, 2610, 4028, 6460)          # original PSDM survey (internal IL/XL), config default grid
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "figure.dpi": 90})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=90, bbox_inches="tight")
    plt.close(fig)
    print("  fig", name, flush=True)


def f4_legend(ax, loc="lower right", ncol=4):
    ax.legend(handles=[Patch(color=F4_COL[k], label=F4_NAME[k]) for k in range(4)], loc=loc, ncol=ncol,
              fontsize=7, framealpha=0.9)


def load_common():
    ax = np.load(C.WORK / "axes.npy", allow_pickle=True).item()
    fw = np.load(C.WORK / "framework.npz")
    return dict(ils=np.asarray(ax["il"]), xls=np.asarray(ax["xl"]), ts=np.asarray(ax["t"], float),
                hs=fw["horizons"], names=[str(n) for n in fw["names"]],
                geom=json.loads((C.OUT / "geometry.json").read_text()))


def interval_window(c, i, pad=60.0):
    """TWT sample range covering the reservoir interval on inline i (+ pad ms)."""
    top = c["hs"][c["names"].index(C.RESERVOIR_INTERVAL[0]), i]
    bot = c["hs"][c["names"].index(C.RESERVOIR_INTERVAL[1]), i]
    t0, t1 = np.nanmin(top) - pad, np.nanmax(bot) + pad
    ts = c["ts"]
    return int(np.searchsorted(ts, t0)), int(np.searchsorted(ts, t1))


# ----------------------------------------------------------------------------------------------- figures
def fig_base_map(c):
    heads = pd.read_csv(C.WORK / "well_heads.csv")
    wells = pd.read_parquet(C.WORK / "wells.parquet", columns=["WELL", "IL", "XL"])
    logged = set(wells.WELL.unique())
    heads = heads[heads.well.isin(logged)]
    # same rule as s07: less than half of the logged well path inside the cube grid -> 'fora da grade'
    il, xl = c["ils"], c["xls"]
    hi_, hj = 0.5 * C.IL_STEP, 0.5 * C.XL_STEP
    ing = ((wells.IL >= il[0] - hi_) & (wells.IL <= il[-1] + hi_) & (wells.XL >= xl[0] - hj) & (wells.XL <= xl[-1] + hj))
    frac = ing.groupby(wells.WELL).mean()
    outside = set(frac.index[frac < 0.5])

    def box(il0, il1, xl0, xl1):
        il = [il0, il0, il1, il1, il0]
        xl = [xl0, xl1, xl1, xl0, xl0]
        return R.ilxl_to_xy(np.array(il, float), np.array(xl, float))
    fig, ax = plt.subplots(figsize=(8, 7))
    x, y = box(*ORIG_SURVEY)
    ax.plot(np.asarray(x) / 1000, np.asarray(y) / 1000, color="0.5", lw=1.2, ls="--", label="Survey sísmico PSDM original")
    x, y = box(c["ils"][0], c["ils"][-1], c["xls"][0], c["xls"][-1])
    ax.fill(np.asarray(x) / 1000, np.asarray(y) / 1000, color="#0f6378", alpha=0.12)
    ax.plot(np.asarray(x) / 1000, np.asarray(y) / 1000, color="#0f6378", lw=2, label="Grade dos cubos (projeto Petrel)")
    kinds = [("Fácies petrofísicas (Facies_petrofisica9)", lambda h: h.facies == "jifi" and h.well not in outside, "o", "#e6194b"),
             ("Fácies derivadas dos perfis", lambda h: h.facies != "jifi" and h.well not in outside, "s", "#4363d8"),
             ("Fora da grade (não usados)", lambda h: h.well in outside, "x", "0.35")]
    for lab, f, m, col in kinds:
        sel = heads[heads.apply(f, axis=1)]
        ax.scatter(sel.x / 1000, sel.y / 1000, marker=m, color=col, s=36, label=f"{lab} ({len(sel)})", zorder=3)
        for _, h in sel.iterrows():
            ax.annotate(h.well.replace("RO_", ""), (h.x / 1000, h.y / 1000), xytext=(3, 3),
                        textcoords="offset points", fontsize=6, color=col)
    ax.set_aspect("equal")
    ax.set_xlabel("X UTM (km)")
    ax.set_ylabel("Y UTM (km)")
    ax.set_title("Mapa base: grade dos cubos, survey sísmico e poços com perfis")
    ax.legend(loc="lower left", fontsize=7)
    ax.grid(alpha=0.3)
    save(fig, "mapa_base")


def _wells_for_framework(c):
    """Well samples (TWT with the accepted synthetic-tie shift), FAC4, inside/outside flag, and the TWT of
    the markers of the top and base of the facies interval (config.MARKER_ALIASES, e.g. RO310_t for RO300_t)."""
    w = pd.read_parquet(C.WORK / "wells.parquet", columns=["WELL", "MD", "TWT", "TVDSS", "X", "Y", "IL", "XL", "FAC7", "SW"])
    w = w[np.isfinite(w.TWT)]
    ties = C.WORK / "well_ties.csv"
    if ties.exists():
        t = pd.read_csv(ties)
        sh = dict(zip(t.well, np.where(t.accepted, t.shift_ms, 0.0)))
        w = w.assign(TWT=w.TWT + w.WELL.map(sh).fillna(0.0))
    f4 = C.facies7_to_4(w.FAC7.values, w.SW.values)
    w = w.assign(F4=np.where(np.isfinite(w.FAC7.values), f4, -1))
    il, xl = c["ils"], c["xls"]
    ing = (w.IL >= il[0] - 0.5) & (w.IL <= il[-1] + 0.5) & (w.XL >= xl[0] - 1) & (w.XL <= xl[-1] + 1)
    inside = ing.groupby(w.WELL).mean() >= 0.5
    mk = R.read_markers()
    keys = {R.well_key(n): n for n in mk.index}
    marks = []
    for name, g in w.groupby("WELL"):
        m = keys.get(R.well_key(name))
        if m is None:
            continue
        g = g.sort_values("MD")
        for lab in C.RESERVOIR_INTERVAL:
            col = next((a for a in C.MARKER_ALIASES.get(lab, [lab]) if a in mk.columns), None)
            if col is not None and np.isfinite(mk.loc[m, col]) and g.MD.min() <= mk.loc[m, col] <= g.MD.max():
                md = float(mk.loc[m, col])
                marks.append(dict(well=name, hz=lab, TWT=np.interp(md, g.MD, g.TWT), IL=np.interp(md, g.MD, g.IL),
                                  XL=np.interp(md, g.MD, g.XL)))
    return w, inside, pd.DataFrame(marks)


def fig_framework_wells(c):
    """Framework with the wells: maps of the top / base of the facies interval and its thickness with the
    well paths, and inline sections with the seismic, the LTrace horizons and the wells (FAC4 + markers)."""
    w, inside, marks = _wells_for_framework(c)
    ils, xls, ts, hs, names = c["ils"], c["xls"], c["ts"], c["hs"], c["names"]
    top, bot = hs[names.index(C.RESERVOIR_INTERVAL[0])], hs[names.index(C.RESERVOIR_INTERVAL[1])]
    X = R.ilxl_to_xy(0, xls)[0] / 1000
    Y = R.ilxl_to_xy(ils, 0)[1] / 1000
    ext = (X.min(), X.max(), Y.min(), Y.max())
    heads = w.groupby("WELL").agg(X=("X", "median"), Y=("Y", "median"))

    # ------------------------------------------------------------------ maps
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.6), constrained_layout=True)
    panels = [(top, f"{C.RESERVOIR_INTERVAL[0]} (TWT interno, ms)", "viridis_r"),
              (bot, f"{C.RESERVOIR_INTERVAL[1]} (TWT interno, ms)", "viridis_r"),
              (bot - top, f"Espessura {C.RESERVOIR_INTERVAL[0]}–{C.RESERVOIR_INTERVAL[1]} (ms)", "magma_r")]
    for ax, (arr, title, cm) in zip(axs, panels):
        im = ax.imshow(arr, extent=ext, origin="upper" if Y[0] > Y[-1] else "lower", cmap=cm, aspect="equal",
                       interpolation="nearest")
        cs = ax.contour(X, Y, arr, levels=12, colors="k", linewidths=0.3, alpha=0.5)
        ax.clabel(cs, fontsize=5, fmt="%.0f")
        fig.colorbar(im, ax=ax, shrink=0.8)
        for name, g in w.groupby("WELL"):
            ok = bool(inside.get(name, False))
            ax.plot(g.X / 1000, g.Y / 1000, color="white" if ok else "0.6", lw=2.2 if ok else 1, zorder=3)
            ax.plot(g.X / 1000, g.Y / 1000, color="k" if ok else "0.6", lw=0.8, zorder=4)
            hx, hy = heads.loc[name]
            if ok:
                ax.scatter(hx / 1000, hy / 1000, s=14, color="k", zorder=5)
                ax.annotate(name.replace("RO_", ""), (hx / 1000, hy / 1000), xytext=(3, 3), textcoords="offset points",
                            fontsize=6, zorder=6, bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))
        if len(marks):
            mm = marks[marks.hz == (C.RESERVOIR_INTERVAL[0] if arr is top else C.RESERVOIR_INTERVAL[1])]
            if arr is not bot - top and len(mm):
                mx, my = R.ilxl_to_xy(mm.IL.values, mm.XL.values)
                ax.scatter(mx / 1000, my / 1000, marker="D", s=22, facecolor="none", edgecolor="red", lw=1.1, zorder=6)
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(min(ext[2:]), max(ext[2:]))
        ax.set_title(title)
        ax.set_xlabel("X UTM (km)")
    axs[0].set_ylabel("Y UTM (km)")
    fig.suptitle(f"Intervalo {C.RESERVOIR_INTERVAL[0]}–{C.RESERVOIR_INTERVAL[1]} (horizontes LTrace) com as trajetórias dos poços dentro da grade (preto) e fora "
                 "(cinza); losangos vermelhos: marcador do poço no horizonte", fontsize=11)
    save(fig, "arcabouco_mapas_pocos")

    # ------------------------------------------------------------------ sections
    win = 20                                              # inlines on each side projected onto the section
    wi = w[w.WELL.map(inside).fillna(False)]
    ii = np.clip(np.rint((wi.IL.values - ils[0]) / C.IL_STEP).astype(int), 0, len(ils) - 1)
    cnt = np.array([wi.WELL[np.abs(ii - k) <= win].nunique() for k in range(len(ils))])
    picks = []
    for k in np.argsort(-cnt, kind="stable"):
        if all(abs(k - p) > 60 for p in picks):
            picks.append(int(k))
        if len(picks) == 3:
            break
    seis = np.load(C.WORK / "seis_near.npy", mmap_mode="r")
    others = [n for n in R.horizon_names() if n not in C.RESERVOIR_INTERVAL and n != "FDM"]
    oth = {n: hs[names.index(n)] if n in names else R.load_horizon(n)[np.ix_(ils - C.NHZ_IL0, xls - C.NHZ_XL0)]
           for n in others}
    fig, axs = plt.subplots(len(picks), 1, figsize=(15, 5.2 * len(picks)), constrained_layout=True)
    for ax, k in zip(np.atleast_1d(axs), sorted(picks)):
        t0 = np.nanmin(top[k]) - 150
        t1 = np.nanmax(bot[k]) + 150
        k0, k1 = np.searchsorted(ts, [t0, t1])
        sec = np.asarray(seis[k, :, k0:k1], float)
        v = np.percentile(np.abs(sec), 98)
        ax.imshow(sec.T, cmap="gray_r", vmin=-v, vmax=v, aspect="auto",
                  extent=(xls[0], xls[-1], ts[k1 - 1], ts[k0]), interpolation="bilinear")
        for n, h in oth.items():
            ax.plot(xls, h[k], color="#2f7d8f", lw=0.8, ls="--")
            jj = np.nanargmin(np.abs(h[k] - (t0 + 40))) if np.isfinite(h[k]).any() else None
            ax.annotate(n, (xls[5], h[k][5]), fontsize=6, color="#2f7d8f", va="bottom")
        ax.plot(xls, top[k], color="#f58231", lw=2, label=C.RESERVOIR_INTERVAL[0])
        ax.plot(xls, bot[k], color="#e6194b", lw=2, label=C.RESERVOIR_INTERVAL[1])
        near = wi[np.abs(ii - k) <= win]
        for name, g in near.groupby("WELL"):
            g = g[(g.TWT >= ts[k0]) & (g.TWT <= ts[k1 - 1])]
            if g.empty:
                continue
            for f in range(-1, 4):
                s = g[g.F4 == f]
                ax.scatter(s.XL, s.TWT, s=6, marker="s", color=F4_COL[f] if f >= 0 else "0.75", zorder=4,
                           edgecolors="none")
            d = np.median(np.abs(g.IL - ils[k])) * abs(R.DY)
            g0 = g.sort_values("TWT").iloc[0]
            clipped = g0.TWT < ts[k0] + 45                 # well enters above the window: label inside, at the top
            ax.annotate(f"{name.replace('RO_', '')}\n{d:.0f} m", (g0.XL, max(g0.TWT, ts[k0] + 4)),
                        xytext=(4, -2) if clipped else (0, 6), textcoords="offset points",
                        ha="left" if clipped else "center", va="top" if clipped else "bottom", fontsize=7, zorder=6,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="0.5", alpha=0.85))
        if len(marks):
            mm = marks[(np.abs(marks.IL - ils[k]) <= win * C.IL_STEP) & marks.well.isin(near.WELL.unique())]
            for _, m in mm.iterrows():
                col = "#f58231" if m.hz == C.RESERVOIR_INTERVAL[0] else "#e6194b"
                ax.plot([m.XL - 25, m.XL + 25], [m.TWT, m.TWT], color=col, lw=3, zorder=7)
                ax.plot([m.XL - 25, m.XL + 25], [m.TWT, m.TWT], color="k", lw=0.8, zorder=8)
        ax.set_ylim(ts[k1 - 1], ts[k0])
        ax.set_xlim(xls[0], xls[-1])
        pil = C.PETREL_IL0 + (C.PETREL_IL_REF - ils[k]) if C.PETREL_GRID else ils[k]
        ax.set_title(f"Inline interna {ils[k]} (Petrel {pil}): sísmica 2005 (9–18°), arcabouço e poços a até "
                     f"{win * C.IL_STEP * abs(R.DY):.0f} m da seção ({near.WELL.nunique()} poços)")
        ax.set_ylabel("TWT interno (ms)")
        ax.set_xlabel("crossline (numeração interna)")
    handles = [plt.Line2D([], [], color="#f58231", lw=2, label=C.RESERVOIR_INTERVAL[0]),
               plt.Line2D([], [], color="#e6194b", lw=2, label=C.RESERVOIR_INTERVAL[1]),
               plt.Line2D([], [], color="#2f7d8f", lw=0.8, ls="--", label="outros horizontes LTrace"),
               plt.Line2D([], [], color="k", lw=3, label="marcador do poço no topo / base do intervalo")]
    handles += [Patch(color=F4_COL[k], label=F4_NAME[k]) for k in range(4)] + [Patch(color="0.75", label="sem fácies")]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8, bbox_to_anchor=(0.5, -0.03))
    save(fig, "arcabouco_secoes_pocos")


def _well_section(c, g, fac, Z, z, ext_m=1500.0):
    """FAC4 depth section through one well, along the main horizontal direction of its path in the reservoir
    window (east-west for near-vertical wells). Returns a dict for _draw_well_section, or None."""
    ils, xls, ts, hs, names = c["ils"], c["xls"], c["ts"], c["hs"], c["names"]
    g = g[np.isfinite(g.TVDSS)].sort_values("MD")
    lab = g[g.F4 >= 0]
    ref = lab if len(lab) > 5 else g
    z0, z1 = ref.TVDSS.min() - 120, ref.TVDSS.max() + 120
    gw = g[(g.TVDSS >= z0) & (g.TVDSS <= z1)]
    if len(gw) < 5:
        return None
    P = gw[["X", "Y"]].values
    C0 = P.mean(0)
    e = float(np.max(np.hypot(*(P - C0).T)))
    if e > 100:
        u = np.linalg.svd(P - C0, full_matrices=False)[2][0]
        if u[0] < 0 or (abs(u[0]) < 1e-6 and u[1] < 0):
            u = -u
    else:
        u = np.array([1.0, 0.0])
    L = max(ext_m, e + 1000)
    s = np.arange(-L, L + 1e-6, 12.5)
    px, py = C0[0] + s * u[0], C0[1] + s * u[1]
    il, xl = R.xy_to_ilxl(px, py)
    ii = np.rint((il - ils[0]) / C.IL_STEP).astype(int)
    jj = np.rint((xl - xls[0]) / C.XL_STEP).astype(int)
    ok = (ii >= 0) & (ii < len(ils)) & (jj >= 0) & (jj < len(xls))
    q0, q1 = np.searchsorted(z, z0), np.searchsorted(z, z1)
    sec = np.full((len(s), q1 - q0), np.nan)
    sec[ok] = np.asarray(fac[ii[ok], jj[ok], q0:q1], float)
    sec[sec < 0] = np.nan
    hz = {}
    for n in C.RESERVOIR_INTERVAL:
        d = np.full(len(s), np.nan)
        th = hs[names.index(n)][ii[ok], jj[ok]]
        zc = np.asarray(Z[ii[ok], jj[ok]], float)
        d[ok] = [np.interp(t, ts, zr) for t, zr in zip(th, zc)]
        hz[n] = d
    sw = (gw[["X", "Y"]].values - C0) @ u
    perp = np.abs((gw[["X", "Y"]].values - C0) @ np.array([-u[1], u[0]]))
    # in-sample FAC4 match: well label vs the cube cell the sample falls in (labelled samples, inside interval)
    wi, wj = R.xy_to_ilxl(lab.X.values, lab.Y.values)
    wi = np.rint((wi - ils[0]) / C.IL_STEP).astype(int)
    wj = np.rint((wj - xls[0]) / C.XL_STEP).astype(int)
    wk = np.rint((lab.TVDSS.values - z[0]) / (z[1] - z[0])).astype(int)
    v = (wi >= 0) & (wi < len(ils)) & (wj >= 0) & (wj < len(xls)) & (wk >= 0) & (wk < len(z))
    cube = np.asarray([fac[a, b, k] for a, b, k in zip(wi[v], wj[v], wk[v])])
    # only inside the reservoir interval (outside it the cube is non-reservoir by construction), as in s07
    ls_ = (lab[["X", "Y"]].values[v] - C0) @ u
    zt = np.interp(ls_, s, hz[C.RESERVOIR_INTERVAL[0]])
    zb = np.interp(ls_, s, hz[C.RESERVOIR_INTERVAL[1]])
    m = (cube >= 0) & (lab.TVDSS.values[v] >= zt) & (lab.TVDSS.values[v] <= zb)
    acc = float((cube[m] == lab.F4.values[v][m]).mean()) if m.sum() >= 10 else np.nan
    az = (np.degrees(np.arctan2(u[0], u[1])) + 360) % 180
    return dict(s=s, z=z[q0:q1], sec=sec, hz=hz, sw=sw, tz=gw.TVDSS.values, f4=gw.F4.values, perp=float(perp.max()),
                az=az, acc=acc, n_lab=int(m.sum()))


def _draw_well_section(ax, name, d, small=False):
    ax.imshow(d["sec"].T, cmap=F4_CM, vmin=-0.5, vmax=3.5, aspect="auto", interpolation="nearest",
              extent=(d["s"][0], d["s"][-1], d["z"][-1], d["z"][0]))
    ax.set_facecolor("#f2f2f2")
    for n, col in zip(C.RESERVOIR_INTERVAL, ("#f58231", "#ffffff")):
        ax.plot(d["s"], d["hz"][n], color=col, lw=1.0 if small else 1.6, ls="--")
    from matplotlib.collections import LineCollection
    pts = np.c_[d["sw"], d["tz"]]
    segs = np.stack([pts[:-1], pts[1:]], 1)
    cols = [F4_COL[f] if f >= 0 else "#d0d0d0" for f in d["f4"][:-1]]
    ax.plot(d["sw"], d["tz"], color="k", lw=7 if small else 13, solid_capstyle="butt", zorder=3)
    ax.plot(d["sw"], d["tz"], color="white", lw=5.5 if small else 10.5, solid_capstyle="butt", zorder=3)
    ax.add_collection(LineCollection(segs, colors=cols, linewidths=4.5 if small else 9, capstyle="butt", zorder=4,
                                     antialiaseds=False))
    acc = "–" if not np.isfinite(d["acc"]) else f"{d['acc']:.2f}"
    if small:
        ax.set_title(f"{name}  ·  acerto {acc}", fontsize=8)
        ax.tick_params(labelsize=6)
    else:
        ax.set_title(f"{name}: seção FAC4 pelo poço (azimute {d['az']:.0f}°), poço a até {d['perp']:.0f} m da seção · "
                     f"acerto FAC4 poço × cubo {acc} ({d['n_lab']} amostras)")
        ax.set_xlabel("distância ao longo da seção (m)")
        ax.set_ylabel("TVDSS (m)")
    ax.set_xlim(d["s"][0], d["s"][-1])
    ax.set_ylim(d["z"][-1], d["z"][0])


def fig_wells_fac4(c):
    """One FAC4 depth section through each well inside the grid (well facies log on top, at its true position):
    docs/figs/pocos_fac4/<well>.png, OUT/qc_wells/secoes_fac4/<well>.png and a mosaic for the documentation."""
    w, inside, _ = _wells_for_framework(c)
    g = c["geom"]
    zz = g["z_tvdss_m"]
    z = zz["start"] + zz["step"] * np.arange(zz["n"])
    fac = np.load(C.OUT / "cubes" / "fac4.npy", mmap_mode="r")
    Z = np.load(C.WORK / "depth_of_time.npy", mmap_mode="r")
    outs = [FIG / "pocos_fac4", C.OUT / "qc_wells" / "secoes_fac4"]
    for o in outs:
        o.mkdir(parents=True, exist_ok=True)
    wells = sorted(n for n in w.WELL.unique() if bool(inside.get(n, False)))
    data = {}
    handles = [Patch(color=F4_COL[k], label=F4_NAME[k]) for k in range(4)] + [
        Patch(color="0.8", label="poço sem fácies"),
        plt.Line2D([], [], color="#f58231", ls="--", label=C.RESERVOIR_INTERVAL[0]),
        plt.Line2D([], [], color="0.4", ls="--", label=f"{C.RESERVOIR_INTERVAL[1]} (branco)")]
    for n in wells:
        d = _well_section(c, w[w.WELL == n], fac, Z, z)
        if d is None:
            continue
        data[n] = d
        fig, ax = plt.subplots(figsize=(11, 6), constrained_layout=True)
        _draw_well_section(ax, n, d)
        ax.legend(handles=handles, loc="lower left", fontsize=7, ncol=4, framealpha=0.9)
        for o in outs:
            fig.savefig(o / f"{n}.png", dpi=90, bbox_inches="tight")
        plt.close(fig)
    nc = 5
    nr = int(np.ceil(len(data) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(18, 3.1 * nr), constrained_layout=True)
    for ax in axs.ravel()[len(data):]:
        ax.axis("off")
    for ax, (n, d) in zip(axs.ravel(), data.items()):
        _draw_well_section(ax, n, d, small=True)
    fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Seção do cubo FAC4 pelo poço (TVDSS, distância ao longo da seção em m) com as fácies do poço por cima",
                 fontsize=12)
    save(fig, "pocos_fac4_mosaico")
    print(f"  {len(data)} wells; FAC4 match median {np.nanmedian([d['acc'] for d in data.values()]):.2f}", flush=True)


def fig_framework(c, i):
    ts, xls = c["ts"], c["xls"]
    zone, r = zone_coords_cube(ts, c["hs"][:, i, :])
    k0, k1 = interval_window(c, i, pad=250)
    ext = [xls[0], xls[-1], ts[k1], ts[k0]]
    fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
    zz = np.ma.masked_less(zone[:, k0:k1].T.astype(float), 1)
    nzn = int(zone.max())
    im = ax[0].imshow(zz, cmap=plt.get_cmap("Pastel2", nzn), vmin=0.5, vmax=nzn + 0.5, aspect="auto", extent=ext,
                      interpolation="nearest")
    cb = fig.colorbar(im, ax=ax[0], pad=0.01, ticks=range(1, nzn + 1))
    cb.set_label("zona")
    im = ax[1].imshow(np.ma.masked_where(zone[:, k0:k1].T < 1, r[:, k0:k1].T), cmap="viridis", aspect="auto",
                      extent=ext, vmin=0, vmax=1)
    fig.colorbar(im, ax=ax[1], pad=0.01, label="r (0 topo, 1 base)")
    hcol = ["#000000", "#ff7f0e", "#d62728", "#1f77b4", "#9467bd", "#8c564b", "#e377c2", "#17becf"]
    for a in ax:
        for n, name in enumerate(c["names"]):
            a.plot(xls, c["hs"][n, i], color=hcol[n % len(hcol)], lw=1.4 if a is ax[0] else 1.0,
                   label=name if a is ax[0] else None)
        a.set_ylabel("TWT interno (ms)")
    # horizon names in a legend outside the section (labels at the section edge overlap: RO 300 horizons
    # are only a few ms apart)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=8, fontsize=8,
               title="Horizontes do arcabouço (topo → base)", title_fontsize=8)
    ax[0].set_title(f"Arcabouço: {len(C.FRAMEWORK)} horizontes dividem o volume em zonas (inline interna {c['ils'][i]})")
    ax[1].set_title("Coordenada relativa r dentro de cada zona: amostras com o mesmo r são estratigraficamente equivalentes")
    ax[1].set_xlabel("crossline (numeração interna)")
    save(fig, "arcabouco")


def fig_model_layers(c, well="RO_047"):
    """Trend (zone x r median of the upscaled logs, rebuilt for illustration) vs final cube at a well."""
    ws = pd.read_parquet(C.WORK / "well_samples.parquet") if (C.WORK / "well_samples.parquet").exists() else None
    if ws is None or "VP" not in ws:
        print("  skip model layers (well_samples.parquet)")
        return
    cols = {k.upper(): k for k in ws.columns}
    wcol, zcol, rcol, kcol = cols.get("WELL"), cols.get("ZONE"), cols.get("R"), cols.get("K")
    icol, jcol = cols.get("I"), cols.get("J")
    if None in (wcol, zcol, rcol, kcol, icol, jcol):
        print("  skip model layers (columns)", list(ws.columns))
        return
    ws = ws[np.isfinite(ws.VP)]
    ws["RB"] = np.clip((ws[rcol] * 10).astype(int), 0, 9)
    tab = ws.groupby([zcol, "RB"]).VP.median()
    g = ws[ws[wcol] == well].sort_values(kcol)
    if g.empty:
        print("  skip model layers (well)")
        return
    i, j = int(g[icol].iloc[0]), int(g[jcol].iloc[0])
    ts = c["ts"]
    vp = np.load(C.WORK / "time_VP.npy", mmap_mode="r")
    zone, r = zone_coords_cube(ts, c["hs"][:, i, j:j + 1])
    zone, r = zone[0], r[0]
    trend = np.array([tab.get((zz, min(int(rr * 10), 9)), np.nan) for zz, rr in zip(zone, r)])
    cube = np.asarray(vp[i, j], float)
    k0, k1 = int(g[kcol].min()) - 20, int(g[kcol].max()) + 20
    t = ts[k0:k1]
    fig, ax = plt.subplots(1, 3, figsize=(10, 7), sharey=True, constrained_layout=True)
    ax[0].plot(g.VP, ts[g[kcol].values], color="0.6", lw=1, label="perfil (média por amostra)")
    ax[0].plot(trend[k0:k1], t, color="#0f6378", lw=2, label="tendência por zona e r")
    ax[0].set_title("1. Tendência estratigráfica")
    ax[1].plot(cube[k0:k1] - trend[k0:k1], t, color="#e6194b", lw=1.2)
    ax[1].axvline(0, color="k", lw=0.6)
    ax[1].set_title("2. Detalhe (cubo − tendência):\nsísmica + condicionamento")
    ax[2].plot(g.VP, ts[g[kcol].values], color="0.6", lw=1, label="perfil")
    ax[2].plot(cube[k0:k1], t, color="k", lw=1.4, label="cubo final")
    ax[2].set_title("3. Resultado no poço")
    for a in ax:
        a.grid(alpha=0.3)
        for n, name in enumerate(c["names"]):
            h = c["hs"][n, i, j]
            if t[0] <= h <= t[-1]:
                a.axhline(h, color="tab:blue", ls="--", lw=0.6)
                if a is ax[0]:
                    a.text(a.get_xlim()[0] if False else np.nanmin(g.VP), h, f" {name}", fontsize=7, color="tab:blue",
                           va="bottom")
    ax[0].invert_yaxis()
    ax[0].set_ylabel("TWT interno (ms)")
    ax[0].set_xlabel("VP (km/s)")
    ax[1].set_xlabel("ΔVP (km/s)")
    ax[2].set_xlabel("VP (km/s)")
    ax[0].legend(fontsize=7, loc="lower left")
    ax[2].legend(fontsize=7, loc="lower left")
    fig.suptitle(f"Modelagem de propriedades em camadas - poço {well} (tendência reconstruída para ilustração)")
    save(fig, "camadas_modelagem")


def ensemble_npz():
    p = C.WORK / "doc_ensemble_section.npz"
    return np.load(p) if p.exists() else None


def fig_ensemble(c, d):
    i = int(d["i"])
    classes = list(d["classes"])
    hc = [classes.index(k) for k in (9, 10) if k in classes]
    br = [classes.index(8)] if 8 in classes else []
    ts, xls = c["ts"], c["xls"]
    k0, k1 = interval_window(c, i)
    ext = [xls[0], xls[-1], ts[k1], ts[k0]]
    panels = [("pg", "Membro 1 - classificador sísmico"), ("pb", "Membro 2 - bayesiano em impedância (AI, EI30)"),
              ("pc", "Membro 3 - contexto estratigráfico"), ("mean", "Média dos três"),
              ("fluid", "Após o modelo de fluido"), ("post", "Após a cadeia de Markov (posterior)")]
    fig, axs = plt.subplots(4, 2, figsize=(12, 12), sharex=True, sharey=True, constrained_layout=True)
    for a, (k, title) in zip(axs.ravel()[:6], panels):
        p = d[k].astype(np.float32)
        p = p / np.clip(p.sum(-1, keepdims=True), 1e-6, None)
        im = a.imshow(p[..., hc].sum(-1)[:, k0:k1].T, cmap="magma_r", vmin=0, vmax=1, aspect="auto", extent=ext)
        a.set_title(f"{title}: P(arenito com HC)")
    fig.colorbar(im, ax=axs[:3, :], pad=0.01, shrink=0.6, label="probabilidade")
    p = d["post"].astype(np.float32)
    p = p / np.clip(p.sum(-1, keepdims=True), 1e-6, None)
    im2 = axs[3, 0].imshow(p[..., br].sum(-1)[:, k0:k1].T, cmap="Blues", vmin=0, vmax=1, aspect="auto", extent=ext)
    axs[3, 0].set_title("Posterior: P(arenito com água)")
    fig.colorbar(im2, ax=axs[3, 0], pad=0.01)
    f4 = np.ma.masked_less(d["fac4"][:, k0:k1].T.astype(float), 0)
    axs[3, 1].imshow(f4, cmap=F4_CM, vmin=-0.5, vmax=3.5, aspect="auto", extent=ext, interpolation="nearest")
    axs[3, 1].set_title("FAC4 final (com pós-processamento)")
    f4_legend(axs[3, 1], ncol=2)
    for a in axs.ravel():
        for n in C.RESERVOIR_INTERVAL:
            a.plot(xls, c["hs"][c["names"].index(n), i], color="#00a0b0", lw=1.3, ls="--")
    for n in C.RESERVOIR_INTERVAL:
        axs[0, 1].text(xls[-1], c["hs"][c["names"].index(n), i][-1], f" {n}", fontsize=8, va="center", color="#007a87")
    for a in axs[:, 0]:
        a.set_ylabel("TWT interno (ms)")
    for a in axs[-1]:
        a.set_xlabel("crossline (numeração interna)")
    fig.suptitle(f"Ensemble de fácies na inline interna {int(d['il'])}: cada etapa refina a anterior "
                 f"(tracejado: {C.RESERVOIR_INTERVAL[0]} e {C.RESERVOIR_INTERVAL[1]}; fora dele tudo vira "
                 f"não-reservatório)", fontsize=11)
    save(fig, "ensemble_membros")


def fig_markov(c, d):
    i = int(d["i"])
    classes = np.asarray(d["classes"])
    k0, k1 = interval_window(c, i)
    ts = c["ts"]
    fl = d["fluid"].astype(np.float32)
    post = d["post"].astype(np.float32)
    # trace with the most label changes before Markov inside the interval
    a7 = classes[fl.argmax(-1)][:, k0:k1]
    p7 = classes[post.argmax(-1)][:, k0:k1]
    j = int(np.argmax((np.diff(a7, axis=1) != 0).sum(1) - (np.diff(p7, axis=1) != 0).sum(1)))
    to4 = lambda f: C.facies7_to_4(f).astype(float)
    fig, ax = plt.subplots(1, 3, figsize=(8, 7), sharey=True, constrained_layout=True,
                           gridspec_kw={"width_ratios": [3, 1, 1]})
    t = ts[k0:k1]
    hc = np.isin(classes, (9, 10))
    br = classes == 8
    for arr, ls, lab in ((fl, ":", "antes"), (post, "-", "depois")):
        p = arr[j, k0:k1] / np.clip(arr[j, k0:k1].sum(-1, keepdims=True), 1e-6, None)
        ax[0].plot(p[:, hc].sum(1), t, color=F4_COL[3], ls=ls, lw=1.5, label=f"P(HC) {lab}")
        ax[0].plot(p[:, br].sum(1), t, color=F4_COL[2], ls=ls, lw=1.5, label=f"P(água) {lab}")
    ax[0].set_xlabel("probabilidade")
    ax[0].legend(fontsize=7, loc="lower right")
    ax[0].grid(alpha=0.3)
    for a, f, title in ((ax[1], to4(a7[j]), "antes\n(argmax)"), (ax[2], to4(p7[j]), "depois\n(Markov)")):
        a.imshow(f[:, None], cmap=F4_CM, vmin=-0.5, vmax=3.5, aspect="auto", extent=[0, 1, t[-1], t[0]],
                 interpolation="nearest")
        a.set_xticks([])
        a.set_title(title)
    ax[0].set_ylabel("TWT interno (ms)")
    ax[0].set_ylim(t[-1], t[0])
    fig.suptitle(f"Efeito da cadeia de Markov num traço (crossline interna {c['xls'][j]}): "
                 f"{int((np.diff(a7[j]) != 0).sum())} → {int((np.diff(p7[j]) != 0).sum())} trocas de fácies")
    save(fig, "markov_traco")


def fig_ensemble_steps():
    """How each piece of the ensemble changes the blind-well scores (s10c / s12 LOWO results)."""
    base = C.ROOT / "faciesgan_work"
    b = json.loads((base / "bayes_facies_test.json").read_text()) if (base / "bayes_facies_test.json").exists() else {}
    e = json.loads((base / "experiments.json").read_text()) if (base / "experiments.json").exists() else {}
    steps = [("Só sísmico\n(membro 1)", b.get("sem_impedancia|prior_gbc|independente|a1.0")),
             ("Só contexto\n(membro 3)", b.get("sem_impedancia|prior_contexto|independente|a1.0")),
             ("Bayesiano\n(membro 2)", b.get("AI_EI30|prior_contexto|independente|a0.5")),
             ("Média dos 3", b.get("AI_EI30|prior_media3|independente|a0.5")),
             ("Média + Markov", b.get("AI_EI30|prior_media3|markov|a0.5")),
             ("+ modelo de fluido\n(adotado)", e.get("fluid2|fluid_g3.0"))]
    steps = [(n, d) for n, d in steps if d]
    if not steps:
        print("  skip ensemble steps")
        return
    names = [n for n, _ in steps]
    acc = [d["acc4"] for _, d in steps]
    bal = [d["bal4"] for _, d in steps]
    rec = {k: [d["recall4"].get(str(k), d["recall4"].get(k, 0)) for _, d in steps] for k in range(4)}
    x = np.arange(len(steps))
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    ax[0].plot(x, acc, "o-", color="0.35", lw=2, label="acerto geral")
    ax[0].plot(x, bal, "s-", color="#0f6378", lw=2, label="acerto balanceado")
    for xi, a_, b_ in zip(x, acc, bal):
        ax[0].text(xi, a_ + 0.012, f"{a_:.1%}", ha="center", fontsize=8, color="0.3")
        ax[0].text(xi, b_ - 0.03, f"{b_:.1%}", ha="center", fontsize=8, color="#0f6378")
    ax[0].set_ylim(0.4, 0.85)
    ax[0].set_title("Acerto em poço cego a cada etapa")
    ax[1].set_title("Recall por classe a cada etapa")
    for k in range(4):
        ax[1].plot(x, rec[k], "o-", color=F4_COL[k], lw=2.2, label=F4_NAME[k])
    for xi, v in zip(x, rec[2]):
        ax[1].text(xi, v + 0.03, f"{v:.0%}", ha="center", fontsize=8, color=F4_COL[2])
    ax[1].set_ylim(-0.02, 1.0)
    for a in ax:
        a.set_xticks(x, names, fontsize=8)
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=8, loc="lower right")
    ax[1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4)
    fig.suptitle("Contribuição de cada peça do ensemble (teste de poço cego, grade anterior)", fontsize=11)
    save(fig, "ensemble_etapas")


def fig_transition(d):
    if "P" not in d:
        return
    P = np.asarray(d["P"], float)
    cl = [int(c) for c in d["classes"]]
    lab = [f"{c} {C.FACIES7.get(c, '')}" for c in cl]
    fig, ax = plt.subplots(figsize=(6.4, 5.4), constrained_layout=True)
    im = ax.imshow(P, cmap="Blues", vmin=0, vmax=1)
    for (r_, c_), v in np.ndenumerate(P):
        ax.text(c_, r_, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > 0.6 else "black")
    ax.set_xticks(range(len(cl)), lab, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(cl)), lab, fontsize=8)
    ax.set_xlabel("fácies na amostra de baixo (t + 4 ms)")
    ax.set_ylabel("fácies na amostra de cima (t)")
    fig.colorbar(im, ax=ax, label="probabilidade de transição")
    ax.set_title("Matriz de transição vertical, contada nos poços")
    save(fig, "markov_matriz")


def fig_cell_example(c, d):
    """Probabilities of one cell through the ensemble steps (a brine-sand cell the seismic member misses)."""
    i = int(d["i"])
    classes = list(d["classes"])
    k0, k1 = interval_window(c, i, pad=0)
    sw = np.asarray(np.load(C.WORK / "time_SW.npy", mmap_mode="r")[i], float)
    stages = ["pg", "pb", "pc", "mean", "fluid", "post"]
    p4 = {}
    for s in stages:
        p = d[s].astype(np.float32)[:, k0:k1]
        p = p / np.clip(p.sum(-1, keepdims=True), 1e-6, None)
        out = np.zeros(p.shape[:2] + (4,), np.float32)
        for n, cc in enumerate(classes):
            if cc == 2:
                br = sw[:, k0:k1] >= 0.5
                out[..., 2] += np.where(br, p[..., n], 0)
                out[..., 3] += np.where(br, 0, p[..., n])
            else:
                out[..., int(C.facies7_to_4(np.array([cc]))[0])] += p[..., n]
        p4[s] = out
    top = c["hs"][c["names"].index(C.RESERVOIR_INTERVAL[0]), i][:, None]
    bot = c["hs"][c["names"].index(C.RESERVOIR_INTERVAL[1]), i][:, None]
    tt = c["ts"][None, k0:k1]
    inside = (tt > top) & (tt <= bot)
    f4 = d["fac4"][:, k0:k1]
    # a brine-sand cell of the final cube, inside the reservoir interval, that the seismic member misses
    cand = inside & (f4 == 2) & (p4["pg"].argmax(-1) != 2) & (p4["post"][..., 2] > 0.5)
    if not cand.any():
        cand = inside & (f4 == 2)
    if not cand.any():
        cand = inside & (f4 == 3)
    js, ks = np.nonzero(cand)
    n = len(js) // 2
    j, k = int(js[n]), int(ks[n])
    titles = ["1 · Sísmico", "2 · Bayesiano", "3 · Contexto", "Média", "+ fluido", "+ Markov\n(final)"]
    fig, ax = plt.subplots(1, len(stages), figsize=(13, 3.6), sharey=True, constrained_layout=True)
    for a, s, t in zip(ax, stages, titles):
        v = p4[s][j, k]
        a.bar(range(4), v, color=F4_COL, edgecolor="k", lw=0.5)
        for q, val in enumerate(v):
            a.text(q, val + 0.02, f"{val:.0%}", ha="center", fontsize=7)
        a.set_xticks(range(4), ["NR", "Arg", "Água", "HC"], fontsize=8)
        a.set_title(t, fontsize=9)
        a.set_ylim(0, 1.1)
        a.grid(axis="y", alpha=0.3)
    ax[0].set_ylabel("probabilidade")
    abbr = ["NR", "Arg", "Água", "HC"]
    fig.legend(handles=[Patch(facecolor=F4_COL[q], edgecolor="k", lw=0.5, label=f"{abbr[q]} = {F4_NAME[q]}")
                        for q in range(4)], loc="outside lower center", ncol=4, fontsize=8, frameon=False,
               title="Classes FAC4 · da esquerda para a direita: os 3 membros, a média deles, o ajuste do modelo "
                     "de fluido e o posterior da cadeia de Markov (classe final = maior barra)", title_fontsize=8)
    fig.suptitle(f"Uma célula passo a passo (inline interna {int(d['il'])}, crossline {c['xls'][j]}, "
                 f"TWT {c['ts'][k0 + k]:.0f} ms)", fontsize=10)
    save(fig, "exemplo_celula")


def fig_fluid(c, d):
    i = int(d["i"])
    k0, k1 = interval_window(c, i)
    ts, xls = c["ts"], c["xls"]
    ext = [xls[0], xls[-1], ts[k1], ts[k0]]
    # only where the model acts: inside the reservoir interval (outside it every cell is non-reservoir)
    top = c["hs"][c["names"].index(C.RESERVOIR_INTERVAL[0]), i][:, None]
    bot = c["hs"][c["names"].index(C.RESERVOIR_INTERVAL[1]), i][:, None]
    t = ts[None, k0:k1]
    inside = (t > top) & (t <= bot)
    pf = np.ma.masked_where(~inside.T, d["pf"][:, k0:k1].T.astype(float))
    f4 = d["fac4"][:, k0:k1].T
    sand = np.isin(f4, (2, 3)).astype(float)
    fig, ax = plt.subplots(figsize=(10, 4.4), constrained_layout=True)
    ax.set_facecolor("#e9e9e9")
    im = ax.imshow(pf, cmap="RdBu_r", vmin=0, vmax=1, aspect="auto", extent=ext)
    X, Y = np.meshgrid(xls, ts[k0:k1])
    ax.contour(X, Y, sand, levels=[0.5], colors="k", linewidths=0.7)
    for n in C.RESERVOIR_INTERVAL:
        ax.plot(xls, c["hs"][c["names"].index(n), i], color="k", lw=1.2, ls="--")
        ax.text(xls[-1], c["hs"][c["names"].index(n), i][-1], f" {n}", fontsize=8, va="center")
    fig.colorbar(im, ax=ax, pad=0.01, label="p(HC | X, Y, TVDSS, zona)")
    ax.set_title(f"Modelo de fluido no intervalo {C.RESERVOIR_INTERVAL[0]}–{C.RESERVOIR_INTERVAL[1]}: "
                 "p(HC) de uma areia pela posição\n"
                 "contorno preto = areias do cubo final (água + HC); cinza = fora do intervalo")
    ax.set_xlabel("crossline (numeração interna)")
    ax.set_ylabel("TWT interno (ms)")
    save(fig, "modelo_fluido")


def fig_time_depth(c, i):
    ts, xls, geom = c["ts"], c["xls"], c["geom"]
    st = [np.load(C.WORK / f"seis_{s}.npy", mmap_mode="r") for s in ("near", "mid", "far")]
    s_t = sum(np.asarray(a[i], float) for a in st) / 3
    Z = np.asarray(np.load(C.WORK / "depth_of_time.npy", mmap_mode="r")[i], float)
    zz = geom["z_tvdss_m"]
    za = zz["start"] + zz["step"] * np.arange(zz["n"])
    s_z = np.asarray(np.load(C.OUT / "cubes" / "seismic.npy", mmap_mode="r")[i], float)
    k0, k1 = interval_window(c, i, pad=200)
    z0 = np.nanmin(Z[:, k0])
    z1 = np.nanmax(Z[:, k1])
    q0 = int(np.clip(np.searchsorted(za, z0), 0, len(za) - 2))
    q1 = int(np.clip(np.searchsorted(za, z1), q0 + 1, len(za) - 1))
    import matplotlib.patheffects as pe
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.6), constrained_layout=True)
    # seismic as a soft background: light grey ramp with a wide clip (low contrast) so the horizons stand out
    soft = matplotlib.colors.LinearSegmentedColormap.from_list("soft", ["#4a4a4a", "#f2f2f2", "#ffffff"])
    v = 1.6 * np.nanpercentile(np.abs(s_t[:, k0:k1]), 98)
    ax[0].imshow(s_t[:, k0:k1].T, cmap=soft, vmin=-v, vmax=v, aspect="auto", extent=[xls[0], xls[-1], ts[k1], ts[k0]])
    v = 1.6 * np.nanpercentile(np.abs(s_z[:, q0:q1]), 98)
    ax[1].imshow(s_z[:, q0:q1].T, cmap=soft, vmin=-v, vmax=v, aspect="auto", extent=[xls[0], xls[-1], za[q1], za[q0]])
    hcol = ["#000000", "#ff7f0e", "#d62728", "#1f77b4", "#9467bd", "#8c564b", "#e377c2", "#17becf"]
    stroke = [pe.Stroke(linewidth=3.6, foreground="white"), pe.Normal()]
    for n, name in enumerate(c["names"]):
        h = c["hs"][n, i]
        ax[0].plot(xls, h, lw=2.0, color=hcol[n % len(hcol)], label=name, path_effects=stroke)
        hd = np.array([np.interp(h[j], ts, Z[j]) if np.isfinite(h[j]) else np.nan for j in range(len(xls))])
        ax[1].plot(xls, hd, lw=2.0, color=hcol[n % len(hcol)], path_effects=stroke)
    ax[0].set_ylim(ts[k1], ts[k0])
    ax[1].set_ylim(za[q1], za[q0])
    ax[0].set_title("Tempo (TWT): onde a sísmica foi registrada e a modelagem é feita")
    ax[1].set_title("Profundidade (TVDSS): após a conversão dz = VP·Δt/2 ajustada aos checkshots")
    ax[0].set_ylabel("TWT interno (ms)")
    ax[1].set_ylabel("TVDSS (m)")
    for a in ax:
        a.set_xlabel("crossline (numeração interna)")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=8, fontsize=8,
               title="Horizontes do arcabouço (topo → base)", title_fontsize=8)
    save(fig, "tempo_profundidade")


def fig_inversion(c):
    p = C.WORK / "inversion" / "wavelets.npz"
    if not p.exists():
        print("  skip wavelets")
        return
    w = np.load(p)
    dt = float(w["dt"])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    for s, col in (("near0", "#911eb4"), ("near", "#4363d8"), ("mid", "#3cb44b"), ("far", "#e6194b")):
        if s not in w:
            continue
        a = w[s]
        t = (np.arange(len(a)) - len(a) // 2) * dt
        ax[0].plot(t, a / np.abs(a).max(), color=col, lw=1.5, label=s)
    ax[0].axhline(0, color="k", lw=0.5)
    ax[0].set_xlabel("tempo (ms)")
    ax[0].set_title("Wavelets estimadas nos poços (normalizadas)")
    ax[0].legend()
    ax[0].grid(alpha=0.3)
    wl = pd.read_parquet(C.WORK / "wells.parquet", columns=["VP", "VS", "RHO", "FAC7", "SW", "TWT", "X", "Y"])
    wl = wl[np.isfinite(wl.VP) & np.isfinite(wl.VS) & np.isfinite(wl.RHO) & (wl.VS > 0.3) & wl.FAC7.notna()]
    f4 = C.facies7_to_4(wl.FAC7.values, wl.SW.values)
    ai, vv = wl.VP * wl.RHO, wl.VP / wl.VS
    rng = np.random.default_rng(0)
    for k in (0, 1, 2, 3):
        m = np.nonzero(f4 == k)[0]
        if len(m) > 4000:
            m = rng.choice(m, 4000, replace=False)
        ax[1].scatter(ai.values[m], vv.values[m], s=2, alpha=0.35, color=F4_COL[k], label=F4_NAME[k])
    ax[1].set_xlabel("AI (km/s · g/cm³)")
    ax[1].set_ylabel("Vp/Vs")
    ax[1].set_title("Perfis: AI × Vp/Vs por fácies - Vp/Vs baixo marca o HC;\nágua e não-reservatório se sobrepõem")
    ax[1].legend(fontsize=7, markerscale=4)
    ax[1].set_xlim(np.percentile(ai, 0.5), np.percentile(ai, 99.5))
    ax[1].set_ylim(np.percentile(vv, 0.5), np.percentile(vv, 99.5))
    ax[1].grid(alpha=0.3)
    save(fig, "inversao")


def lowo_results():
    """(adopted configuration, ensemble without fluid, label) from the newest blind-well run available:
    the s12 run on the current grid ('s11cfg') if present, else the earlier run (grade anterior)."""
    for p in (C.WORK / "experiments.json", C.ROOT / "faciesgan_work" / "experiments.json"):
        if p.exists():
            d = json.loads(p.read_text())
            if "s11cfg|fluidHOA_g3.0_zp0.5" in d:            # branch ksis-macae production (scripts/lowo_production.py)
                return d["s11cfg|fluidHOA_g3.0_zp0.5"], d.get("s11cfg|ens3_markov"), "configuração atual"
            if "s11cfg|fluid_g3.0" in d:
                return d["s11cfg|fluid_g3.0"], d.get("s11cfg|ens3_markov"), "grade atual"
            if "fluid2|fluid_g3.0" in d:
                return d["fluid2|fluid_g3.0"], d.get("base|ens3_markov"), "grade anterior"
    return None, None, ""


def place_labels(ax, xs, ys, texts, char_w=0.075, h=0.16, r_pt=0.16):
    """Greedy label placement in data units (km): for each point try 12 positions around it and keep the
    first whose box overlaps no marker and no label already placed; draws a leader line when moved away."""
    cand = [(0.22, 0.10), (0.22, -0.26), (-0.22, 0.10), (-0.22, -0.26), (0.0, 0.25), (0.0, -0.42),
            (0.45, 0.30), (0.45, -0.46), (-0.45, 0.30), (-0.45, -0.46), (0.0, 0.55), (0.0, -0.72)]
    boxes = []
    pts = np.c_[xs, ys]

    def free(b):
        x0, y0, x1, y1 = b
        if np.any((pts[:, 0] + r_pt > x0) & (pts[:, 0] - r_pt < x1) & (pts[:, 1] + r_pt > y0) & (pts[:, 1] - r_pt < y1)):
            return False
        return all(x1 <= a0 or x0 >= a1 or y1 <= b0 or y0 >= b1 for a0, b0, a1, b1 in boxes)
    order = np.argsort(-ys)                      # top to bottom
    for q in order:
        wdt = char_w * len(texts[q])
        for dx, dy in cand:
            left = xs[q] + dx if dx >= 0 else xs[q] + dx - wdt
            box = (left, ys[q] + dy, left + wdt, ys[q] + dy + h)
            if free(box):
                break
        boxes.append(box)
        far = abs(dx) > 0.3 or abs(dy) > 0.3
        ax.annotate(texts[q], (xs[q], ys[q]), xytext=(box[0], box[1]), textcoords="data", fontsize=7.5,
                    ha="left", va="bottom", bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85),
                    arrowprops=dict(arrowstyle="-", color="0.45", lw=0.6) if far else None, zorder=4)


def fig_lowo():
    r, base, label = lowo_results()
    if r is None:
        print("  skip lowo")
        return
    base = base or r
    fig, ax = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True, gridspec_kw={"width_ratios": [2, 1]})
    w = pd.Series(r["wells"]).sort_values()
    ax[0].barh(w.index, w.values, color="#0f6378")
    ax[0].axvline(float(np.median(w.values)), color="k", ls="--", lw=1, label=f"mediana {np.median(w.values):.2f}")
    ax[0].set_xlim(0, 1)
    ax[0].set_xlabel("acerto FAC4 no poço cego")
    ax[0].set_title("Teste de poço cego (LOWO): acerto por poço")
    ax[0].legend(fontsize=8)
    ax[0].grid(axis="x", alpha=0.3)
    ks = ["0", "1", "2", "3"]
    xb = np.arange(4)
    ax[1].bar(xb - 0.2, [base["recall4"].get(k, 0) for k in ks], 0.4, color="0.7", label="ensemble sem fluido")
    ax[1].bar(xb + 0.2, [r["recall4"].get(k, 0) for k in ks], 0.4, color=F4_COL, edgecolor="k", lw=0.6,
              label="adotado (com fluido, cores das fácies)")
    for x_, v in zip(xb + 0.2, [r["recall4"].get(k, 0) for k in ks]):
        ax[1].text(x_, v + 0.02, f"{v:.0%}", ha="center", fontsize=8)
    ax[1].set_xticks(xb, ["Não-res.", "Argiloso", "Água", "HC"])
    ax[1].set_ylim(0, 1.05)
    ax[1].set_title("Recall por classe (fração de cada fácies acertada)")
    ax[1].legend(fontsize=7, loc="upper left")
    fig.suptitle(f"Teste de poço cego - {label}", fontsize=10)
    save(fig, "lowo")

    # map of the blind-well accuracy at the well locations
    heads = pd.read_csv(C.WORK / "well_heads.csv").set_index("well")
    w = pd.Series(r["wells"])
    w = w[w.index.isin(heads.index)]
    fig, ax = plt.subplots(figsize=(7.5, 6))
    c0 = load_common()
    il_, xl_ = c0["ils"], c0["xls"]
    bx = R.ilxl_to_xy(np.array([il_[0], il_[0], il_[-1], il_[-1], il_[0]], float),
                      np.array([xl_[0], xl_[-1], xl_[-1], xl_[0], xl_[0]], float))
    ax.plot(np.asarray(bx[0]) / 1000, np.asarray(bx[1]) / 1000, color="#0f6378", lw=1.5, label="grade dos cubos")
    sc = ax.scatter(heads.loc[w.index, "x"] / 1000, heads.loc[w.index, "y"] / 1000, c=w.values, cmap="RdYlGn",
                    vmin=0.4, vmax=1.0, s=110, edgecolor="k", zorder=3)
    place_labels(ax, (heads.loc[w.index, "x"] / 1000).values, (heads.loc[w.index, "y"] / 1000).values,
                 [f"{n.replace('RO_', '')} {v:.2f}" for n, v in w.items()])
    fig.colorbar(sc, ax=ax, label="acerto FAC4 no poço cego")
    wx, wy = heads.loc[w.index, "x"] / 1000, heads.loc[w.index, "y"] / 1000
    ax.set_xlim(wx.min() - 1.2, wx.max() + 1.2)          # zoom on the tested wells (labels need room)
    ax.set_ylim(wy.min() - 0.8, wy.max() + 0.8)
    fig.set_size_inches(10, 6.5)
    ax.set_aspect("equal")
    ax.set_xlabel("X UTM (km)")
    ax.set_ylabel("Y UTM (km)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="lower left")
    ax.set_title(f"Acerto em poço cego no mapa ({label})")
    save(fig, "lowo_mapa")

    if "confusion" in r:
        cm = np.asarray(r["confusion"], float)
        rn = cm / np.clip(cm.sum(1, keepdims=True), 1, None)
        fig, ax = plt.subplots(figsize=(6.2, 5), constrained_layout=True)
        im = ax.imshow(rn, cmap="Blues", vmin=0, vmax=1)
        for (a_, b_), v in np.ndenumerate(rn):
            ax.text(b_, a_, f"{v:.0%}\n({int(cm[a_, b_])})", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.6 else "black")
        ax.set_xticks(range(4), F4_NAME, rotation=25, ha="right", fontsize=8)
        ax.set_yticks(range(4), F4_NAME, fontsize=8)
        ax.set_xlabel("previsto")
        ax.set_ylabel("observado no poço")
        fig.colorbar(im, ax=ax, label="fração da linha")
        ax.set_title(f"Matriz de confusão em poço cego ({label})")
        save(fig, "confusao")


def fig_probability(c, i):
    p = C.WORK / "time_FACP.npy"
    if not p.exists():
        return
    fp = np.asarray(np.load(p, mmap_mode="r")[i], np.float32) / 255.0
    classes = list(np.load(C.WORK / "facp_classes.npy"))
    hc = [classes.index(k) for k in (9, 10) if k in classes]
    k0, k1 = interval_window(c, i)
    ts, xls = c["ts"], c["xls"]
    ext = [xls[0], xls[-1], ts[k1], ts[k0]]
    zone, _ = zone_coords_cube(ts, c["hs"][:, i, :])
    top = c["hs"][c["names"].index(C.RESERVOIR_INTERVAL[0]), i][:, None]
    bot = c["hs"][c["names"].index(C.RESERVOIR_INTERVAL[1]), i][:, None]
    inside = (ts[None, :] > top) & (ts[None, :] <= bot)
    phc = np.where(inside, fp[..., hc].sum(-1), 0)
    unc = np.where(inside, 1 - fp.max(-1), np.nan)
    fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
    im = ax[0].imshow(phc[:, k0:k1].T, cmap="magma_r", vmin=0, vmax=1, aspect="auto", extent=ext)
    fig.colorbar(im, ax=ax[0], pad=0.01, label="P(arenito com HC)")
    ax[0].set_title("Cubo de probabilidade: arenito com HC (prob_arenito_hc)")
    im = ax[1].imshow(unc[:, k0:k1].T, cmap="viridis", vmin=0, vmax=0.7, aspect="auto", extent=ext)
    fig.colorbar(im, ax=ax[1], pad=0.01, label="1 − probabilidade máxima")
    ax[1].set_title("Incerteza: alta onde o modelo divide a probabilidade entre fácies (contatos, camadas finas)")
    for a in ax:
        a.set_ylabel("TWT interno (ms)")
    ax[1].set_xlabel("crossline (numeração interna)")
    save(fig, "probabilidade")


def fig_grid(c):
    """Petrel grid geometry (corners in both numberings, axis directions) and the vertical windows."""
    P = C.PETREL_GRID
    if not P:
        print("  skip grid (not the petrel profile)")
        return
    ils, xls, ts, hs, names = c["ils"], c["xls"], c["ts"], c["hs"], c["names"]
    pil = lambda il: P["il0"] + P["il_sign"] * (il - P["il_ref"])
    pxl = lambda xl: P["xl0"] + (xl - P["xl_ref"])
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1.25, 1]}, constrained_layout=True)
    a = ax[0]
    o = ORIG_SURVEY
    bx = R.ilxl_to_xy(np.array([o[0], o[0], o[1], o[1], o[0]], float), np.array([o[2], o[3], o[3], o[2], o[2]], float))
    a.plot(np.asarray(bx[0]) / 1000, np.asarray(bx[1]) / 1000, color="0.55", ls="--", lw=1.2, label="survey sísmico PSDM 2012")
    corners = [(ils[0], xls[0]), (ils[0], xls[-1]), (ils[-1], xls[-1]), (ils[-1], xls[0]), (ils[0], xls[0])]
    # exact Petrel node coordinates (as written in the SEG-Y headers)
    cx = np.array([P["x0"] + P["dx_per_xl"] * (pxl(xl) - P["xl0"]) for _, xl in corners]) / 1000
    cy = np.array([P["y0"] + P["dy_per_il"] * (pil(il) - P["il0"]) for il, _ in corners]) / 1000
    a.fill(cx, cy, color="#0f6378", alpha=0.12)
    a.plot(cx, cy, color="#0f6378", lw=2, label="grade dos cubos = survey do projeto Petrel")
    for (il, xl), x_, y_ in zip(corners[:4], cx[:4], cy[:4]):
        right = x_ > cx.mean()
        top = y_ > cy.mean()
        a.plot(x_, y_, "o", color="#0f6378")
        a.annotate(f"Petrel IL {pil(il)}, XL {pxl(xl)}\ninterna IL {il}, XL {xl}\nX {x_ * 1000:.1f}  Y {y_ * 1000:.0f}",
                   (x_, y_), xytext=(-8 if right else 8, 8 if top else -8), textcoords="offset points",
                   ha="right" if right else "left", va="bottom" if top else "top", fontsize=7.5,
                   bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#0f6378", lw=0.6))
    x0, y0 = cx.min() + 0.6, cy.min() + 0.9
    a.annotate("", (x0, y0 + 2.2), (x0, y0), arrowprops=dict(arrowstyle="-|>", color="#b8365a", lw=2))
    a.text(x0 + 0.15, y0 + 1.1, "inline Petrel cresce\n(interna diminui)", color="#b8365a", fontsize=8, va="center")
    a.annotate("", (x0 + 3.0, y0), (x0, y0), arrowprops=dict(arrowstyle="-|>", color="#1d4e89", lw=2))
    a.text(x0 + 1.5, y0 - 0.25, "crossline cresce (passo 2)", color="#1d4e89", fontsize=8, ha="center", va="top")
    a.set_aspect("equal")
    a.set_xlabel("X UTM (km) · SIRGAS2000 / UTM 24S")
    a.set_ylabel("Y UTM (km)")
    a.grid(alpha=0.3)
    a.legend(fontsize=7.5, loc="upper left")
    a.set_title(f"Grade: {len(ils)} inlines × {len(xls)} crosslines, nós a 12,5 m, sem rotação")

    a = ax[1]
    sh = P["twt_shift_ms"]
    fdm = hs[names.index("FDM")]
    top = hs[names.index(C.RESERVOIR_INTERVAL[0])]
    bot = hs[names.index(C.RESERVOIR_INTERVAL[1])]
    t0e, t1e = P["twt"]
    bars = [("Modelagem (TWT interno)", ts[0], ts[-1], "0.6"),
            ("Fundo do mar (FDM)", np.nanmin(fdm), np.nanmax(fdm), "#5b6b73"),
            (f"Intervalo {C.RESERVOIR_INTERVAL[0]}–{C.RESERVOIR_INTERVAL[1]}", np.nanmin(top), np.nanmax(bot), "#b8365a"),
            ("Exportado, TWT interno", t0e - sh, t1e - sh, "#2f7d8f"),
            (f"Exportado, TWT Petrel ({sh:+g} ms)", t0e, t1e, "#0f6378")]
    for n, (lab, s0, s1, col) in enumerate(bars):
        a.barh(n, s1 - s0, left=s0, color=col, height=0.55)
        a.text(s1 + 30, n, f"{s0:.0f}–{s1:.0f} ms", va="center", fontsize=8)
    a.set_yticks(range(len(bars)), [b[0] for b in bars], fontsize=8)
    a.invert_yaxis()
    a.set_xlim(ts[0] - 100, ts[-1] + 700)
    a.set_xlabel("TWT (ms)")
    a.grid(axis="x", alpha=0.3)
    sub = ""
    try:
        zw = json.loads((C.OUT / "geometry.json").read_text())["z_tvdss_m"]
        zmax_axis = zw["start"] + zw["step"] * (zw["n"] - 1)
        Z = np.load(C.WORK / "depth_of_time.npy", mmap_mode="r")
        dt = ts[1] - ts[0]
        k0 = int(round((t0e - sh - ts[0]) / dt))
        z0 = float(np.nanmin(Z[:, :, k0]))
        # deepest Macae (base of the interval) in depth
        zb = 0.0
        for a_ in range(0, Z.shape[0], 4):
            row = np.asarray(Z[a_])
            q = np.clip(np.rint((bot[a_] - ts[0]) / dt), 0, len(ts) - 1)
            okq = np.isfinite(bot[a_])
            if okq.any():
                zb = max(zb, float(np.nanmax(row[np.arange(row.shape[0])[okq], q[okq].astype(int)])))
        sub = (f"\nProfundidade exportada: TVDSS {np.floor(z0 / 5) * 5:.0f}–{zmax_axis:.0f} m a {zw['step']:g} m "
               f"(fim do eixo dos cubos);\nbase do {C.RESERVOIR_INTERVAL[1]} até {zb:.0f} m"
               + (" - intervalo inteiro coberto" if zb <= zmax_axis else " - ATENÇÃO: parte do intervalo fica abaixo"))
    except Exception as e:  # noqa: BLE001
        print("  grid depth note failed:", e)
    a.set_title("Janelas verticais" + sub, fontsize=9)
    save(fig, "grade_petrel")


def fig_section_and_maps(c):
    g = c["geom"]
    il, xl = np.array(g["il"]), np.array(g["xl"])
    zz = g["z_tvdss_m"]
    z = zz["start"] + zz["step"] * np.arange(zz["n"])
    fac = np.load(C.OUT / "cubes" / "fac4.npy", mmap_mode="r")
    seis = np.load(C.OUT / "cubes" / "seismic.npy", mmap_mode="r")
    vp = np.load(C.OUT / "cubes" / "vp.npy", mmap_mode="r")
    i = len(il) // 2
    f = np.asarray(fac[i], float)
    res = np.nonzero((f >= 1).any(0))[0]                     # depth samples with reservoir facies on the section
    q0, q1 = (max(0, res.min() - 30), min(len(z) - 1, res.max() + 30)) if len(res) else (
        np.searchsorted(z, 2600), np.searchsorted(z, 3400))
    ext = [xl[0], xl[-1], z[q1], z[q0]]
    fig, ax = plt.subplots(3, 1, figsize=(11, 9), sharex=True, constrained_layout=True)
    s = np.asarray(seis[i], float)[:, q0:q1].T
    v = np.nanpercentile(np.abs(s), 98)
    ax[0].imshow(s, cmap="gray_r", vmin=-v, vmax=v, aspect="auto", extent=ext)
    ax[0].set_title(f"Sísmica (full stack) - inline interna {il[i]}")
    im = ax[1].imshow(np.asarray(vp[i], float)[:, q0:q1].T, cmap="viridis", aspect="auto", extent=ext)
    fig.colorbar(im, ax=ax[1], label="VP (km/s)", pad=0.01)
    ax[1].set_title("VP modelado")
    ax[2].imshow(np.ma.masked_less(f[:, q0:q1].T, 0), cmap=F4_CM, vmin=-0.5, vmax=3.5, aspect="auto", extent=ext,
                 interpolation="nearest")
    ax[2].set_title("Fácies FAC4 (ensemble + fluido + Markov)")
    f4_legend(ax[2])
    for a in ax:
        a.set_ylabel("TVDSS (m)")
    ax[2].set_xlabel("crossline (numeração interna)")
    save(fig, "secao_inline")
    dz = float(zz["step"])
    hc = np.zeros(fac.shape[:2], np.float32)
    br = np.zeros(fac.shape[:2], np.float32)
    for a in range(fac.shape[0]):
        row = np.asarray(fac[a])
        hc[a] = (row == 3).sum(1) * dz
        br[a] = (row == 2).sum(1) * dz
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    for a_, m, t, cm in ((ax[0], hc, "Espessura de arenito com HC (m)", "Reds"),
                         (ax[1], br, "Espessura de arenito com água (m)", "Blues")):
        im = a_.imshow(m, origin="lower", cmap=cm, aspect="auto", extent=[xl[0], xl[-1], il[0], il[-1]],
                       vmax=np.percentile(m, 99))
        fig.colorbar(im, ax=a_, pad=0.01)
        a_.set_title(t)
        a_.set_xlabel("crossline (numeração interna)")
        a_.set_ylabel("inline (numeração interna)")
    save(fig, "mapas_espessura")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    c = load_common()
    i = len(c["ils"]) // 2
    d = ensemble_npz()
    if d is not None:
        i = int(d["i"])
    print(f"documentation figures -> {FIG} (inline index {i})", flush=True)
    steps = [("mapa_base", lambda: fig_base_map(c)), ("arcabouco", lambda: fig_framework(c, i)),
             ("arcabouco_pocos", lambda: fig_framework_wells(c)), ("pocos_fac4", lambda: fig_wells_fac4(c)),
             ("camadas", lambda: fig_model_layers(c)), ("tempo_profundidade", lambda: fig_time_depth(c, i)),
             ("inversao", lambda: fig_inversion(c)), ("lowo", fig_lowo),
             ("probabilidade", lambda: fig_probability(c, i)), ("secao_mapas", lambda: fig_section_and_maps(c)),
             ("ensemble_etapas", fig_ensemble_steps), ("grade", lambda: fig_grid(c))]
    if d is not None:
        steps += [("ensemble", lambda: fig_ensemble(c, d)), ("markov", lambda: fig_markov(c, d)),
                  ("fluido", lambda: fig_fluid(c, d)), ("transicao", lambda: fig_transition(d)),
                  ("exemplo", lambda: fig_cell_example(c, d))]
    else:
        print("  WORK/doc_ensemble_section.npz missing: run s11 --dump-section first for the ensemble figures")
    for name, f in steps:
        try:
            f()
        except Exception as e:  # noqa: BLE001 - one broken figure must not stop the others
            print(f"  FAILED {name}: {type(e).__name__}: {e}", flush=True)
    q = C.OUT / "qc_wells"
    for name, src in (("overview.png", q / "overview.png"), ("RO_047.png", q / "dentro_da_grade" / "RO_047.png"),
                      ("RO_030.png", q / "dentro_da_grade" / "RO_030.png")):
        src = src if src.exists() else q / name                  # flat layout of earlier runs
        if src.exists():
            shutil.copy2(src, FIG / f"qc_{name}")
    print("done")


if __name__ == "__main__":
    main()
