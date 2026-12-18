"""Step 18 - facies proportion maps from stochastic realisations of the s11 posterior (Ji-Fi 'Proportion' maps).

The s11 cubes give, per cell, the most probable facies (time_FAC7) and the posterior marginals (time_FACP). A map of
the most probable facies keeps a minority facies only where it dominates; the Ji-Fi maps (official presentation
p. 42-44) are proportions over many realisations. Here each realisation draws the facies of every cell from its
marginals with a spatially correlated uniform field (probability-field simulation): Gaussian white noise smoothed
on a coarse grid (FIELD_STEP), back-transformed by the normal CDF, class = first k with cumulative P_k > u. The
realisations keep the marginals (their average converges to the mean posterior) and show the texture of a single
outcome. Cells outside the model (time_FAC7 <= 0) are left out of every proportion.

Per framework zone between Ksis and Macae and for the whole interval, per FAC7 class:
    proportion = (cells of the class) / (modelled cells of the zone in the column), mean over the realisations
    (and realisation 1, P10 / P90 of the realisations).
Outputs <OUT>/maps/proportion/:
    proportion_maps.npz    mean / real1 / p10 / p90 (zone, class, il, xl) float16, zones, classes, il, xl
    irap/<zone>__<facies>_mean.irap   IRAP classic grid (ASCII), Petrel survey coordinates (import as surface:
                                      'IRAP classic grid (ASCII)'); undefined 9999900
    png/<zone>.png         quick look: mean and realisation 1 of every class (Ji-Fi scales for cong. / brine)
    README.txt
Usage: python -m faciesgan_export.s18_proportion_maps [--nreal 50] [--seed 1] [--every 1]
"""
from __future__ import annotations

import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.special import ndtr

from faciesgan_export import config as C
from faciesgan_export.s14_segy_export import out_grid

FIELD_STEP = (4, 4, 2)          # coarse grid of the noise: every 4 inlines / 4 crosslines (50 m), 2 samples (8 ms)
FIELD_SIGMA = (3.0, 3.0, 1.0)   # smoothing on the coarse grid: ~150 m laterally, ~8 ms vertically
NAMES = {2: "areia_conglomeratica", 7: "arenito_argiloso", 8: "arenito_agua_brine", 9: "arenito_oleo",
         10: "arenito_gas", 12: "nao_reservatorio_inferior", 13: "nao_reservatorio_superior"}
VMAX = {2: 0.10, 8: 0.06}       # colour scales of the Ji-Fi maps (p. 42, 44); other classes 0-1
UNDEF = 9999900.0


def write_irap(path, x, y, grid):
    """IRAP classic ASCII grid; x (nx,) and y (ny,) increasing regular node coordinates, grid (ny, nx)."""
    ny, nx = grid.shape
    g = np.where(np.isfinite(grid), grid, UNDEF).astype(np.float64).ravel()
    with open(path, "w") as f:
        f.write(f"-996 {ny} {x[1] - x[0]:.4f} {y[1] - y[0]:.4f}\n")
        f.write(f"{x[0]:.4f} {x[-1]:.4f} {y[0]:.4f} {y[-1]:.4f}\n")
        f.write(f"{nx} 0.000000 {x[0]:.4f} {y[0]:.4f}\n")
        f.write("0 0 0 0 0 0 0\n")
        for a in range(0, len(g), 6):
            f.write(" ".join(f"{v:.6f}" for v in g[a:a + 6]) + "\n")


def main(nreal=50, seed=1, every=1):
    W = C.WORK
    ax = np.load(W / "axes.npy", allow_pickle=True).item()
    ils, xls, ts = np.asarray(ax["il"]), np.asarray(ax["xl"]), np.asarray(ax["t"], float)
    nil, nxl, nt = len(ils), len(xls), len(ts)
    fw = np.load(W / "framework.npz")
    hnames, hs = [str(n) for n in fw["names"]], fw["horizons"]
    a, b = C.RESERVOIR_INTERVAL
    h0, h1 = hnames.index(a), hnames.index(b)
    zones = [f"{hnames[k]}-{hnames[k + 1]}" for k in range(h0, h1)] + [f"{a}-{b}"]
    nzn = len(zones)
    F7 = np.load(W / "time_FAC7.npy", mmap_mode="r")
    FP = np.load(W / "time_FACP.npy", mmap_mode="r")
    classes = [int(c) for c in np.load(W / "facp_classes.npy")]
    nc = len(classes)
    out = C.OUT / "maps" / "proportion"
    (out / "irap").mkdir(parents=True, exist_ok=True)
    (out / "png").mkdir(exist_ok=True)

    shp = tuple(n // s + 2 for n, s in zip((nil, nxl, nt), FIELD_STEP))
    rng = np.random.default_rng(seed)
    fields = []
    for _ in range(nreal):
        z = gaussian_filter(rng.standard_normal(shp).astype(np.float32), sigma=FIELD_SIGMA, mode="wrap")
        fields.append((z / z.std()).astype(np.float16))
    JJ, KK = np.meshgrid(np.arange(nxl) / FIELD_STEP[1], np.arange(nt) / FIELD_STEP[2], indexing="ij")
    print(f"{nreal} realisations, noise grid {shp}, zones {zones}, classes {classes}", flush=True)

    # per realisation proportions of the current section, then mean / p10 / p90 / realisation 1 kept
    stats = {k: np.full((nzn, nc, nil, nxl), np.nan, np.float16) for k in ("mean", "real1", "p10", "p90")}
    t0 = time.time()
    for i in range(0, nil, every):
        f7 = np.asarray(F7[i])
        p = np.asarray(FP[i]).astype(np.float32)
        p /= np.maximum(p.sum(-1, keepdims=True), 1e-6)
        cum = np.cumsum(p, -1)
        zid = np.full((nxl, nt), -1, np.int64)            # zone of every cell (index into zones[:-1])
        for k in range(h0, h1):
            m = (ts[None] >= hs[k][i][:, None]) & (ts[None] < hs[k + 1][i][:, None]) & (f7 > 0)
            zid[m] = k - h0
        inz = zid >= 0
        ncell = np.stack([(zid == z).sum(1) for z in range(nzn - 1)] + [inz.sum(1)])      # (zone, xl)
        jj = np.broadcast_to(np.arange(nxl)[:, None], (nxl, nt))
        ic, w1 = divmod(i / FIELD_STEP[0], 1.0)
        ic = int(ic)
        R = np.empty((nreal, nzn, nc, nxl), np.float32)
        for r in range(nreal):
            sl = (1 - w1) * fields[r][ic].astype(np.float32) + w1 * fields[r][ic + 1].astype(np.float32)
            u = ndtr(map_coordinates(sl, [JJ, KK], order=1, mode="nearest"))
            k = np.minimum((cum < u[..., None]).sum(-1), nc - 1)
            key = (zid[inz] * nc + k[inz]) * nxl + jj[inz]
            cnt = np.bincount(key, minlength=(nzn - 1) * nc * nxl).reshape(nzn - 1, nc, nxl).astype(np.float32)
            R[r, :-1] = cnt
            R[r, -1] = cnt.sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            R /= np.where(ncell > 0, ncell, np.nan)[None, :, None, :]
        stats["mean"][:, :, i] = R.mean(0)
        stats["real1"][:, :, i] = R[0]
        q = np.quantile(R, [0.1, 0.9], axis=0)
        stats["p10"][:, :, i], stats["p90"][:, :, i] = q[0], q[1]
        if i % 50 == 0:
            print(f"section {i}/{nil}  {time.time() - t0:.0f} s", flush=True)

    np.savez_compressed(out / "proportion_maps.npz", zones=np.array(zones), classes=np.array(classes),
                        il=ils, xl=xls, nreal=nreal, **stats)
    geom = json.loads((C.OUT / "geometry.json").read_text())
    _, _, gx, gy, order = out_grid(geom)
    gx, gy = np.asarray(gx, float), np.asarray(gy, float)
    if gx[0] > gx[-1]:
        raise RuntimeError("x must increase with the crossline")
    rows = np.asarray(order)
    if gy[0] > gy[-1]:
        gy, rows = gy[::-1], rows[::-1]
    for zi, zn in enumerate(zones):
        for ci_, c in enumerate(classes):
            write_irap(out / "irap" / f"{zn}__{NAMES.get(c, c)}_mean.irap", gx, gy,
                       stats["mean"][zi, ci_][rows].astype(np.float32))
        fig, axs = plt.subplots(2, nc, figsize=(4.2 * nc, 7.4))
        ext = [gx[0] / 1000, gx[-1] / 1000, gy[0] / 1000, gy[-1] / 1000]      # km
        for ci_, c in enumerate(classes):
            for r_, (key, ttl) in enumerate((("mean", f"média de {nreal} realizações"), ("real1", "realização 1"))):
                arr = stats[key][zi, ci_][rows].astype(np.float32)
                a_ = axs[r_, ci_]
                im = a_.imshow(np.nan_to_num(arr), origin="lower", extent=ext, cmap="jet", vmin=0,
                               vmax=VMAX.get(c, 1.0), aspect="equal", interpolation="nearest")
                a_.set_title(f"{NAMES.get(c, c)}\n{ttl} (área {np.nanmean(arr):.3f})", fontsize=9)
                a_.tick_params(labelsize=7)
                a_.ticklabel_format(useOffset=False)
                plt.colorbar(im, ax=a_, fraction=0.04)
        fig.suptitle(f"Proporção de fácies por realizações (PFS) – zona {zn}", fontsize=12)
        fig.tight_layout()
        fig.savefig(out / "png" / f"{zn}.png", dpi=70)
        plt.close(fig)
    (out / "README.txt").write_text(
        f"Facies proportion maps (s18) from {nreal} stochastic realisations of the s11 posterior (time_FACP)\n"
        f"zones: {', '.join(zones)}\nclasses: {', '.join(f'{c} {NAMES.get(c, c)}' for c in classes)}\n"
        "proportion = cells of the class / modelled cells of the zone in the column (0-1)\n"
        "irap/<zone>__<facies>_mean.irap: mean over the realisations, IRAP classic grid (ASCII), CRS SIRGAS2000 /\n"
        "  UTM 24S (EPSG:31984), Petrel survey node coordinates; import in Petrel as a surface, file type\n"
        "  'IRAP classic grid (ASCII)'; undefined value 9999900. Ji-Fi colour scales: conglomerate 0-0.10, brine 0-0.06\n"
        "proportion_maps.npz: mean, real1 (realisation 1), p10, p90 (zone, class, il, xl), internal il / xl\n"
        f"noise: coarse grid every {FIELD_STEP} (il, xl, sample), smoothing sigma {FIELD_SIGMA} coarse cells, seed {seed}\n",
        encoding="utf-8")
    print(f"done {time.time() - t0:.0f} s -> {out}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nreal", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--every", type=int, default=1, help="every n-th inline only (quick look; others undefined)")
    args = ap.parse_args()
    main(args.nreal, args.seed, args.every)
