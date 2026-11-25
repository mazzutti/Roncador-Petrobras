"""Step 7 - well QC: compare the exported depth cubes with the well logs.

For each well: raw log (grey), log smoothed to the cube resolution (black; harmonic mean for
velocities, arithmetic for the rest, ~10 m window) and the cube trace at the well column (red),
plus framework horizons converted to depth. Facies track: well FAC4 vs cube FAC4.

Note: all wells conditioned the model (trend + ML), so these comparisons are in-sample.
Blind-well (leave-one-well-out) scores are in faciesgan_data/validation.json.

Outputs: faciesgan_data/qc_wells/dentro_da_grade/<well>.png and qc_wells/fora_da_grade/<well>.png (wells with
< 50 % of the logged path inside the grid), qc_wells/summary.csv, fora_da_grade.csv, overview.png
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from faciesgan_export import config as C  # noqa: E402
from faciesgan_export import readers as R  # noqa: E402

PROPS = [("VP", "km/s", (1.5, 5.5)), ("VS", "km/s", (0.0, 3.0)), ("RHO", "g/cm³", (1.8, 2.7)),
         ("PHI", "frac", (0.0, 0.4)), ("SW", "frac", (0.0, 1.0)), ("VSH", "frac", (0.0, 1.0))]
WIN_M = 10.0


def smooth(z, v, harmonic, step=0.5):
    ok = np.isfinite(v)
    if ok.sum() < 5:
        return z, np.full_like(z, np.nan)
    zg = np.arange(z[ok].min(), z[ok].max(), step)
    vg = np.interp(zg, z[ok], v[ok])
    w = max(int(WIN_M / step), 1)
    s = pd.Series(1.0 / vg if harmonic else vg).rolling(w, center=True, min_periods=w // 2).mean().values
    return zg, (1.0 / s if harmonic else s)


def facies_track(ax, x0, x1, z, f, max_gap):
    """Facies column as continuous filled intervals (cell boundaries halfway between samples)."""
    ok = np.isfinite(f)
    z, f = np.asarray(z, float)[ok], np.asarray(f)[ok].astype(int)
    if len(z) == 0:
        return
    mid = (z[1:] + z[:-1]) / 2.0
    gap = np.diff(z) > max_gap
    half = np.median(np.diff(z)) / 2.0 if len(z) > 1 else max_gap / 2.0
    top = np.concatenate([[z[0] - half], np.where(gap, z[1:] - half, mid)])
    bot = np.concatenate([np.where(gap, z[:-1] + half, mid), [z[-1] + half]])
    s = 0
    for k in range(1, len(z) + 1):                      # merge runs of equal facies
        if k == len(z) or f[k] != f[s] or gap[k - 1]:
            ax.fill_betweenx([top[s], bot[k - 1]], x0, x1, color=C.FACIES4_DISPLAY[f[s]][1], linewidth=0)
            s = k


def main():
    out = C.OUT / "qc_wells"
    out.mkdir(parents=True, exist_ok=True)
    for d in ("dentro_da_grade", "fora_da_grade"):
        (out / d).mkdir(exist_ok=True)
    for old in out.glob("*.png"):                      # per-well plots of earlier runs (flat layout)
        if old.name != "overview.png":
            old.unlink()
    geom = json.loads((C.OUT / "geometry.json").read_text())
    il, xl = np.array(geom["il"]), np.array(geom["xl"])
    zax = geom["z_tvdss_m"]
    zg = zax["start"] + zax["step"] * np.arange(zax["n"])
    cubes = {p: np.load(C.OUT / "cubes" / f"{p.lower()}.npy", mmap_mode="r") for p, _, _ in PROPS}
    fac_cube = np.load(C.OUT / "cubes" / "fac4.npy", mmap_mode="r")
    Z = np.load(C.WORK / "depth_of_time.npy", mmap_mode="r")
    ax_t = np.load(C.WORK / "axes.npy", allow_pickle=True).item()["t"]
    hs = np.load(C.WORK / "framework.npz")["horizons"]
    wells = pd.read_parquet(C.WORK / "wells.parquet")
    heads = pd.read_csv(C.WORK / "well_heads.csv")

    fcmap = ListedColormap([C.FACIES4_DISPLAY[k][1] for k in range(4)])
    rows = []
    outside = []                         # wells whose path is outside the cube grid (compared with the nearest
                                         # edge column; shown flagged, kept out of the medians)
    half_i, half_j = 0.5 * C.IL_STEP, 0.5 * C.XL_STEP
    for _, h in heads.iterrows():
        w = wells[wells.WELL == h.well].sort_values("TVDSS")
        if w.empty:
            continue
        # fraction of the well path (log samples) inside the cube grid; < 50 % -> 'fora da grade'
        pil = w.IL.values.astype(float)
        pxl = w.XL.values.astype(float)
        ing = ((pil >= il[0] - half_i) & (pil <= il[-1] + half_i)
               & (pxl >= xl[0] - half_j) & (pxl <= xl[-1] + half_j))
        frac_in = float(np.mean(ing)) if len(ing) else 0.0
        is_out = bool(("inside" in heads and not h.inside) or frac_in < 0.5)
        if is_out:
            d_il = max(il[0] - h.il_res, h.il_res - il[-1], 0.0)
            d_xl = max(xl[0] - h.xl_res, h.xl_res - xl[-1], 0.0)
            dist = float(np.hypot(d_il * abs(R.DY), d_xl * R.DX))
            outside.append(dict(well=h.well, il=round(float(h.il_res), 1), xl=round(float(h.xl_res), 1),
                                frac_path_inside=round(frac_in, 2), dist_m=round(dist)))
            print(f"fora da grade: {h.well} (il {h.il_res:.0f}, xl {h.xl_res:.0f}, ~{dist:.0f} m da borda)", flush=True)
        i = int(np.clip(np.rint((h.il_res - il[0]) / C.IL_STEP), 0, len(il) - 1))
        j = int(np.clip(np.rint((h.xl_res - xl[0]) / C.XL_STEP), 0, len(xl) - 1))
        z = w.TVDSS.values
        zmin, zmax = np.nanmin(z) - 50, np.nanmax(z) + 50
        sel = (zg >= zmin) & (zg <= zmax)
        # cube cells along the real well path (deviated wells)
        ip = np.clip(np.rint((np.interp(zg[sel], z, w.IL.values) - il[0]) / C.IL_STEP).astype(int), 0, len(il) - 1)
        jp = np.clip(np.rint((np.interp(zg[sel], z, w.XL.values) - xl[0]) / C.XL_STEP).astype(int), 0, len(xl) - 1)
        kp = np.nonzero(sel)[0]

        def along(cube):
            out_ = np.full(len(zg), np.nan)
            out_[sel] = np.asarray(cube[ip, jp, kp], dtype=float)
            return out_
        orig = h.source == "wells_jifi"
        fsrc = h.get("facies", "")
        hz = {n: float(np.interp(hs[k, i, j], ax_t, Z[i, j])) for k, n in enumerate(C.FRAMEWORK)}

        fig, axs = plt.subplots(1, len(PROPS) + 1, figsize=(17, 11), sharey=True)
        for a, (p, unit, xr) in zip(axs, PROPS):
            v = w[p].values.astype(float)
            a.plot(v, z, color="0.75", lw=0.5, label="perfil")
            zs, vs = smooth(z, v, harmonic=p in ("VP", "VS"))
            a.plot(vs, zs, color="k", lw=1.2, label=f"perfil ~{WIN_M:.0f} m")
            ct = along(cubes[p])
            a.plot(ct[sel], zg[sel], color="tab:red", lw=1.5, label="cubo")
            cz = np.interp(zs, zg, ct)
            ok = np.isfinite(vs) & np.isfinite(cz)
            if ok.sum() > 20:
                r = float(np.corrcoef(vs[ok], cz[ok])[0, 1])
                rmse = float(np.sqrt(np.mean((vs[ok] - cz[ok]) ** 2)))
                bias = float(np.mean(cz[ok] - vs[ok]))
                rows.append(dict(well=h.well, prop=p, n=int(ok.sum()), r=r, rmse=rmse, bias=bias, orig=orig,
                                 outside=is_out))
                a.set_title(f"{p} [{unit}]\nr={r:.2f} rmse={rmse:.3g}", fontsize=9)
            else:
                a.set_title(f"{p} [{unit}]\n(sem dados)", fontsize=9)
            a.set_xlim(*xr)
            a.grid(alpha=0.3)
        # facies track: well (left half) vs cube (right half)
        a = axs[-1]
        f4 = C.facies7_to_4(w.FAC7.fillna(-1).values, w.SW.values).astype(float)
        f4[f4 < 0] = np.nan
        if np.isfinite(f4).any():
            facies_track(a, -0.25, 0.25, z, f4, max_gap=2.0)
        fc = along(fac_cube)[sel]
        facies_track(a, 0.75, 1.25, zg[sel], fc, max_gap=1.5 * C.DZ)
        a.set_xticks([0, 1], ["poço", "cubo"])
        a.set_xlim(-0.6, 1.6)
        a.set_title("FAC4", fontsize=9)
        from matplotlib.patches import Patch
        a.legend(handles=[Patch(color=C.FACIES4_DISPLAY[k][1], label=C.FACIES4_DISPLAY[k][0]) for k in range(4)],
                 loc="lower center", fontsize=6, framealpha=0.9)
        # facies agreement at cube sampling
        okf = np.isfinite(f4)
        if okf.sum() > 20:
            # nearest well sample (interpolating class codes would invent classes at contacts)
            zo, fo = z[okf], f4[okf]
            kn = np.clip(np.searchsorted(zo, zg[sel]), 1, len(zo) - 1)
            kn -= (zg[sel] - zo[kn - 1]) < (zo[kn] - zg[sel])
            fw = np.where((zg[sel] >= zo[0]) & (zg[sel] <= zo[-1]) & (np.abs(zo[kn] - zg[sel]) <= C.DZ), fo[kn], np.nan)
            m = np.isfinite(fw)
            if C.RESERVOIR_INTERVAL:
                # only inside the modelled interval (outside it the cube is non-reservoir by definition);
                # horizon depths along the well path
                kt, kb = (C.FRAMEWORK.index(n) for n in C.RESERVOIR_INTERVAL)
                ztop = np.array([np.interp(hs[kt, a, b], ax_t, Z[a, b]) for a, b in zip(ip, jp)])
                zbot = np.array([np.interp(hs[kb, a, b], ax_t, Z[a, b]) for a, b in zip(ip, jp)])
                m &= (zg[sel] > ztop) & (zg[sel] <= zbot)
            rows.append(dict(well=h.well, prop="FAC4" if fsrc == "jifi" else "FAC4_derived", n=int(m.sum()),
                             r=float(np.mean(fw[m] == fc[m])) if m.any() else np.nan, rmse=np.nan, bias=np.nan,
                             orig=orig, outside=is_out))
        for a in axs:
            for n, d in hz.items():
                if zmin <= d <= zmax:
                    a.axhline(d, color="tab:blue", lw=0.7, ls="--")
                    if a is axs[0]:
                        a.text(PROPS[0][2][0], d, f" {n}", color="tab:blue", fontsize=7, va="bottom")
        axs[0].set_ylim(zmax, zmin)
        axs[0].set_ylabel("TVDss (m)")
        axs[0].legend(loc="lower left", fontsize=7)
        title = f"{h.well}  (IL {il[i]}, XL {xl[j]})  -  QC perfis x cubos FaciesGAN (in-sample)"
        if is_out:
            title += (f"\nPOÇO FORA DA GRADE (~{dist:.0f} m da borda): comparado com a coluna mais próxima da borda "
                      f"do cubo, não com a sua posição")
        fig.suptitle(title, fontsize=12, color="firebrick" if is_out else "black")
        fig.tight_layout()
        fig.savefig(out / ("fora_da_grade" if is_out else "dentro_da_grade") / f"{h.well}.png", dpi=110)
        plt.close(fig)
        print("plot", h.well, flush=True)

    s = pd.DataFrame(rows)
    s.to_csv(out / "summary.csv", index=False)
    sin, sout = s[~s.outside], s[s.outside]
    piv = sin.pivot_table(index="well", columns="prop", values="r")
    print("\nCorrelação perfil suavizado x cubo (FAC4 = fração de acerto), poços dentro da grade:")
    print(piv.round(2).to_string())
    print("\nMediana por propriedade (poços dentro da grade):\n", piv.median().round(2).to_string())
    po = sin[sin.orig].pivot_table(index="well", columns="prop", values="r")
    print("\nMediana nos 23 poços originais:\n", po.median().round(2).to_string())
    od = pd.DataFrame(outside, columns=["well", "il", "xl", "frac_path_inside", "dist_m"])
    od.to_csv(out / "fora_da_grade.csv", index=False)
    if len(od):
        print("\nPoços fora da grade (comparados com a borda do cubo, fora das medianas):\n", od.to_string(index=False))

    # overview: wells inside the grid, then the 'fora da grade' wells (values shown, hatched, out of the medians)
    pout = sout.pivot_table(index="well", columns="prop", values="r").reindex(columns=piv.columns)
    dist = od.set_index("well").dist_m
    pout = pout.loc[[w for w in od.well if w in pout.index]]
    labels = list(piv.index) + [f"{n} (fora da grade, {dist[n] / 1000:.1f} km)" for n in pout.index]
    vals = np.vstack([piv.values, pout.values]) if len(pout) else piv.values
    n_in = piv.shape[0]
    fig, a = plt.subplots(figsize=(10, 7 + 0.22 * len(pout)))
    a.set_facecolor("white")
    im = a.imshow(vals, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    if len(pout):
        from matplotlib.patches import Rectangle
        a.add_patch(Rectangle((-0.5, n_in - 0.5), piv.shape[1], len(pout), fill=False, hatch="///",
                              edgecolor="0.35", lw=0, zorder=2))
        a.axhline(n_in - 0.5, color="k", lw=2.5, zorder=3)
        a.text(piv.shape[1] - 0.45, n_in - 0.5 + len(pout) / 2,
               "FORA DA GRADE\ncomparados com a\nborda do cubo, não\ncom a posição do poço\n(fora das medianas)",
               ha="left", va="center", fontsize=8, color="firebrick", fontweight="bold")
    a.set_xticks(range(piv.shape[1]), piv.columns, rotation=30, ha="right")
    a.set_yticks(range(len(labels)), labels)
    for t_ in a.get_yticklabels()[n_in:]:
        t_.set_color("firebrick")
    for (r_, c_), v in np.ndenumerate(vals):
        if np.isfinite(v):
            a.text(c_, r_, f"{v:.2f}", ha="center", va="center", fontsize=7,
                   bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.7) if r_ >= n_in else None)
    fig.colorbar(im, label="correlação (FAC4: acerto)", pad=0.2 if len(pout) else 0.05)
    a.set_title(f"QC poços x cubos (in-sample) - {n_in} poços dentro da grade"
                + (f", {len(pout)} fora (hachurados)" if len(pout) else ""))
    fig.tight_layout()
    fig.savefig(out / "overview.png", dpi=110)
    print("saved", out)


if __name__ == "__main__":
    main()
