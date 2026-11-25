"""Step 10r - resample an existing Bayesian inversion (s10, inversion grid) to the current modelling grid.

Same rule as the end of s10 (nearest inversion inline/crossline, 1-sample Gaussian smoothing along
crossline, linear interpolation in time), so the inversion does not have to be re-run when only the
modelling grid changes (e.g. FACIESGAN_GRID=petrel).
Input : <INV_DIR>/grid.json, INV_{AI,VPVS,RHO}.f32 (default: ROOT/faciesgan_work/inversion)
Output: WORK/time_INV_{AI,VPVS,RHO}.npy on WORK/axes.npy, NaN outside the inversion window
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from scipy import ndimage

from faciesgan_export import config as C

INV_DIR = Path(os.environ.get("FACIESGAN_INV_DIR", C.ROOT / "faciesgan_work" / "inversion"))


def main():
    g = json.loads((INV_DIR / "grid.json").read_text())
    ils, xls, ts = np.array(g["il"]), np.array(g["xl"]), np.array(g["t"], float)
    ni, nj, nt = len(ils), len(xls), len(ts)
    dt = float(ts[1] - ts[0])
    ax = np.load(C.WORK / "axes.npy", allow_pickle=True).item()
    il4, xl4, t4 = ax["il"], ax["xl"], ax["t"]
    fi = np.rint((il4 - ils[0]) / (ils[1] - ils[0])).astype(int)
    fj = np.rint((xl4 - xls[0]) / (xls[1] - xls[0])).astype(int)
    fk = (t4 - ts[0]) / dt
    okk = (fk >= 0) & (fk <= nt - 1)
    print(f"inversion grid {ni}x{nj}x{nt} ({INV_DIR}) -> modelling grid {len(il4)}x{len(xl4)}x{len(t4)}", flush=True)
    for n in ("AI", "VPVS", "RHO"):
        o = np.memmap(INV_DIR / f"INV_{n}.f32", dtype="<f4", mode="r", shape=(ni, nj, nt))
        res = np.lib.format.open_memmap(C.WORK / f"time_INV_{n}.npy", "w+", np.float32, (len(il4), len(xl4), len(t4)))
        for a, i in enumerate(fi):
            out = np.full((len(xl4), len(t4)), np.nan, np.float32)
            if 0 <= i < ni:
                tr = ndimage.gaussian_filter1d(np.asarray(o[i][np.clip(fj, 0, nj - 1)], float), 1.0, axis=1)
                q = fk[okk]
                k0 = np.clip(np.floor(q).astype(int), 0, nt - 2)
                w = q - k0
                out[:, okk] = tr[:, k0] * (1 - w) + tr[:, k0 + 1] * w
                out[(fj < 0) | (fj >= nj)] = np.nan
            res[a] = out
        res.flush()
        print("saved", C.WORK / f"time_INV_{n}.npy", flush=True)
    print("done")


if __name__ == "__main__":
    main()
