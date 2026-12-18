"""FAC7 figures and numbers for docs/apresentacao.html (the presentation uses the 7 Ji-Fi template classes):
section on the central inline (seismic, VP, FAC7), thickness maps of oil / gas / brine sand, FAC7 proportions
inside the modelled interval, and the blind-well (LOWO) FAC7 scores stored by s12 in WORK/experiments.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from faciesgan_export import config as C
from faciesgan_export import s03_model as M
from faciesgan_export.s08_plot3d import F7_CODES, F7_DISPLAY

DOCS = Path(__file__).resolve().parents[1] / "docs" / "apresentacao"
SHORT = {2: "Conglomerática", 7: "Argiloso", 8: "Água (brine)", 9: "Óleo", 10: "Gás", 12: "LNR", 13: "UNR"}
COL = [F7_DISPLAY[c][1] for c in F7_CODES]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})


def save(fig, name):
    fig.savefig(DOCS / f"{name}.png", dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def f7_index(f):
    """FAC7 codes -> 0..6 (index in F7_CODES), -1 elsewhere."""
    out = np.full(f.shape, -1, np.int8)
    for q, c in enumerate(F7_CODES):
        out[f == c] = q
    return out


def legend(ax, codes=F7_CODES):
    ax.legend(handles=[Patch(color=F7_DISPLAY[c][1], label=SHORT[c]) for c in codes], ncol=len(codes),
              fontsize=8, loc="lower center", bbox_to_anchor=(0.5, -0.32), frameon=False)


def proportions():
    ax = np.load(C.WORK / "axes.npy", allow_pickle=True).item()
    hs = np.load(C.WORK / "framework.npz")["horizons"]
    f7c = np.load(C.WORK / "time_FAC7.npy", mmap_mode="r")
    top, base = (C.FRAMEWORK.index(n) for n in C.RESERVOIR_INTERVAL)
    cnt = np.zeros(len(F7_CODES), np.int64)
    for i in range(f7c.shape[0]):
        z, _ = M.zone_coords_cube(ax["t"], hs[:, i, :])
        inside = (z > top) & (z <= base)
        q = f7_index(np.asarray(f7c[i]))[inside]
        cnt += np.bincount(q[q >= 0], minlength=len(F7_CODES))
    p = cnt / cnt.sum()
    out = {SHORT[c]: round(float(v) * 100, 1) for c, v in zip(F7_CODES, p)}
    print("FAC7 % inside", C.RESERVOIR_INTERVAL, out)
    return out


def section_and_maps():
    g = json.loads((C.OUT / "geometry.json").read_text())
    il, xl = np.array(g["il"]), np.array(g["xl"])
    zz = g["z_tvdss_m"]
    z = zz["start"] + zz["step"] * np.arange(zz["n"])
    cubes = C.OUT / "cubes"
    fac = np.load(cubes / "fac7.npy", mmap_mode="r")
    seis = np.load(cubes / "seismic.npy", mmap_mode="r")
    vp = np.load(cubes / "vp.npy", mmap_mode="r")
    i = len(il) // 2
    f = np.asarray(fac[i])
    res = np.nonzero(np.isin(f, [2, 7, 8, 9, 10]).any(0))[0]
    q0, q1 = max(0, res.min() - 30), min(len(z) - 1, res.max() + 30)
    ext = [xl[0], xl[-1], z[q1], z[q0]]
    fig, ax = plt.subplots(3, 1, figsize=(11, 9.4), sharex=True, constrained_layout=True)
    s = np.asarray(seis[i], float)[:, q0:q1].T
    v = np.nanpercentile(np.abs(s), 98)
    ax[0].imshow(s, cmap="gray_r", vmin=-v, vmax=v, aspect="auto", extent=ext)
    ax[0].set_title(f"Sísmica (full stack) – inline interna {il[i]}")
    im = ax[1].imshow(np.asarray(vp[i], float)[:, q0:q1].T, cmap="viridis", aspect="auto", extent=ext)
    fig.colorbar(im, ax=ax[1], label="VP (km/s)", pad=0.01)
    ax[1].set_title("VP modelado")
    fi = f7_index(f[:, q0:q1].T)
    ax[2].imshow(np.ma.masked_less(fi, 0), cmap=ListedColormap(COL), vmin=-0.5, vmax=len(COL) - 0.5,
                 aspect="auto", extent=ext, interpolation="nearest")
    ax[2].set_title("Fácies FAC7 (ensemble + fluido + Markov)")
    legend(ax[2])
    for a in ax:
        a.set_ylabel("TVDSS (m)")
    ax[2].set_xlabel("crossline (numeração interna)")
    save(fig, "secao_inline7")

    dz = float(zz["step"])
    th = {c: np.zeros(fac.shape[:2], np.float32) for c in (9, 10, 8)}
    for a in range(fac.shape[0]):
        row = np.asarray(fac[a])
        for c in th:
            th[c][a] = (row == c).sum(1) * dz
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True)
    for a_, c, cm in ((ax[0], 9, "Greens"), (ax[1], 10, "Reds"), (ax[2], 8, "YlOrBr")):
        m = th[c]
        im = a_.imshow(m, origin="lower", cmap=cm, aspect="auto", extent=[xl[0], xl[-1], il[0], il[-1]],
                       vmax=max(np.percentile(m, 99), 1))
        fig.colorbar(im, ax=a_, pad=0.01)
        a_.set_title(f"Espessura de {F7_DISPLAY[c][0].lower()} (m)")
        a_.set_xlabel("crossline (numeração interna)")
    ax[0].set_ylabel("inline (numeração interna)")
    save(fig, "mapas_espessura7")


def lowo():
    d = json.loads((C.WORK / "experiments.json").read_text())
    r = d.get("s11cfg|fluidHOA_g3.0_zp0.5", {})
    if "acc7" not in r:
        print("no FAC7 LOWO scores yet")
        return None
    w = pd.Series(r["wells7"]).sort_values()
    rec = r["recall7"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True, gridspec_kw={"width_ratios": [1.6, 1]})
    ax[0].barh(w.index, w.values, color="#1f3a5a")
    ax[0].axvline(float(np.median(w.values)), color="k", ls="--", lw=1, label=f"mediana {np.median(w.values):.2f}")
    ax[0].set_xlim(0, 1)
    ax[0].set_xlabel("acerto FAC7 no poço cego")
    ax[0].set_title("Acerto por poço (cada poço previsto sem ele no treino)")
    ax[0].legend(fontsize=8)
    ax[0].grid(axis="x", alpha=0.3)
    codes = [c for c in F7_CODES if str(c) in rec]
    vals = [rec[str(c)] for c in codes]
    ax[1].bar(range(len(codes)), vals, color=[F7_DISPLAY[c][1] for c in codes], edgecolor="k", lw=0.6)
    for x_, v in enumerate(vals):
        ax[1].text(x_, v + 0.02, f"{v:.0%}", ha="center", fontsize=8)
    ax[1].set_xticks(range(len(codes)), [SHORT[c] for c in codes], rotation=30, ha="right")
    ax[1].set_ylim(0, 1.08)
    ax[1].set_title("Recall por fácies (fração acertada)")
    save(fig, "lowo7")

    cm = np.asarray(r["confusion7"]["counts"], float)
    cl = r["confusion7"]["classes"]
    keep = cm.sum(1) > 0
    cm, cl = cm[keep][:, keep], [c for c, k in zip(cl, keep) if k]
    rn = cm / np.clip(cm.sum(1, keepdims=True), 1, None)
    fig, ax = plt.subplots(figsize=(7, 5.8), constrained_layout=True)
    im = ax.imshow(rn, cmap="Blues", vmin=0, vmax=1)
    for (a_, b_), v in np.ndenumerate(rn):
        ax.text(b_, a_, f"{v:.0%}", ha="center", va="center", fontsize=8, color="white" if v > 0.6 else "black")
    names = [SHORT[c] for c in cl]
    ax.set_xticks(range(len(cl)), names, rotation=30, ha="right")
    ax.set_yticks(range(len(cl)), [f"{n} ({int(t)})" for n, t in zip(names, cm.sum(1))])
    ax.set_xlabel("previsto")
    ax.set_ylabel("observado no poço (n.º de células)")
    fig.colorbar(im, ax=ax, label="fração da linha")
    ax.set_title("Matriz de confusão FAC7 em poço cego")
    save(fig, "confusao7")

    heads = pd.read_csv(C.WORK / "well_heads.csv").set_index("well")
    w = pd.Series(r["wells7"])
    w = w[w.index.isin(heads.index)]
    x, y = heads.loc[w.index, "x"] / 1000, heads.loc[w.index, "y"] / 1000
    fig, ax = plt.subplots(figsize=(8.5, 6))
    sc = ax.scatter(x, y, c=w.values, cmap="RdYlGn", vmin=0.3, vmax=1.0, s=120, edgecolor="k", zorder=3)
    from faciesgan_export.s15_doc_figures import place_labels
    place_labels(ax, x.values, y.values, [f"{n.replace('RO_', '')} {v:.2f}" for n, v in w.items()])
    fig.colorbar(sc, ax=ax, label="acerto FAC7 no poço cego")
    ax.set_aspect("equal")
    ax.set_xlim(x.min() - 1.2, x.max() + 1.6)
    ax.set_ylim(y.min() - 0.8, y.max() + 0.8)
    ax.set_xlabel("X UTM (km)")
    ax.set_ylabel("Y UTM (km)")
    ax.grid(alpha=0.3)
    ax.set_title("Acerto FAC7 em poço cego no mapa")
    save(fig, "lowo_mapa7")
    out = {k: r[k] for k in ("acc7", "bal7", "well_median7", "recall7")}
    print("LOWO FAC7", out)
    return out


if __name__ == "__main__":
    import sys
    what = sys.argv[1:] or ["prop", "sec", "lowo"]
    if "prop" in what:
        proportions()
    if "sec" in what:
        section_and_maps()
    if "lowo" in what:
        lowo()


def insample():
    """FAC7 well log x FAC7 cube (time domain, cell of each log sample), inside the modelled interval."""
    ax = np.load(C.WORK / "axes.npy", allow_pickle=True).item()
    il, xl, t = (np.asarray(ax[k], float) for k in ("il", "xl", "t"))
    hs = np.load(C.WORK / "framework.npz")["horizons"]
    f7 = np.load(C.WORK / "time_FAC7.npy", mmap_mode="r")
    top, base = (C.FRAMEWORK.index(n) for n in C.RESERVOIR_INTERVAL)
    w = pd.read_parquet(C.WORK / "wells.parquet", columns=["WELL", "IL", "XL", "TWT", "FAC7"]).dropna()
    i = np.rint((w.IL.values - il[0]) / (il[1] - il[0])).astype(int)
    j = np.rint((w.XL.values - xl[0]) / (xl[1] - xl[0])).astype(int)
    k = np.rint((w.TWT.values - t[0]) / (t[1] - t[0])).astype(int)
    ok = (i >= 0) & (i < len(il)) & (j >= 0) & (j < len(xl)) & (k >= 0) & (k < len(t))
    w, i, j, k = w[ok], i[ok], j[ok], k[ok]
    tw = w.TWT.values
    inside = (tw > hs[top, i, j]) & (tw <= hs[base, i, j])
    w, i, j, k = w[inside], i[inside], j[inside], k[inside]
    cube = np.array([f7[a, b, c] for a, b, c in zip(i, j, k)])
    acc = pd.Series(cube == w.FAC7.values.astype(int)).groupby(w.WELL.values).agg(["mean", "size"])
    acc = acc[acc["size"] >= 30].sort_values("mean")
    print(acc.round(3).to_string())
    print("in-sample FAC7 median", round(float(acc["mean"].median()), 3), "pooled",
          round(float((cube == w.FAC7.values.astype(int)).mean()), 3), "wells", len(acc))
    return acc


if __name__ == "__main__" and "ins" in __import__("sys").argv[1:]:
    insample()
