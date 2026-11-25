"""Which seismic vintage are our angle stacks? Correlates our full stack in TWT (OUT/segy_twt/seismic_twt.sgy,
Petrel numbering, -12 ms as in the Petrel project) with crops of the Petrel project volumes exported as SEG-Y
(e.g. FULL_2005.sgy, FULL_2012.sgy in E:/Roncador_FaciesGAN_petrelgrid/compare).

For every common trace (inline, crossline): normalised cross-correlation in a time window, at the best lag within
+-MAX_LAG ms (reports the lag too: a constant lag means a static shift, not a different vintage). The vintage of
our data is the one with clearly higher correlation; 4D differences only lower it locally (reservoir), so the
correlation is also reported separately above and inside the reservoir interval window.
Usage: python -m faciesgan_export.s16_vintage_check [folder]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import segyio

from faciesgan_export import config as C

MAX_LAG = 12.0                      # ms
WINDOWS = {"acima do reservatório (2850-3150 ms)": (2850.0, 3150.0),
           "reservatório (3200-4000 ms)": (3200.0, 4000.0),
           "janela toda (2850-4450 ms)": (2850.0, 4450.0)}


def read(path):
    """{(il, xl): trace}, sample times (ms). Tries the Petrel default byte locations."""
    with segyio.open(str(path), ignore_geometry=True) as f:
        il = f.attributes(189)[:]
        xl = f.attributes(193)[:]
        if np.all(il == 0):                     # fall back to bytes 9 / 21 (some exports)
            il, xl = f.attributes(9)[:], f.attributes(21)[:]
        t = np.asarray(f.samples, float)
        data = segyio.tools.collect(f.trace[:]).astype(np.float32)
    return {(int(a), int(b)): data[k] for k, (a, b) in enumerate(zip(il, xl))}, t


def best_corr(a, b, dt):
    """max normalised correlation of b shifted by up to MAX_LAG ms against a; (corr, lag ms)."""
    nl = int(round(MAX_LAG / dt))
    best = (-2.0, 0.0)
    for L in range(-nl, nl + 1):
        if L >= 0:
            x, y = a[L:], b[:len(b) - L]
        else:
            x, y = a[:L], b[-L:]
        x = x - x.mean()
        y = y - y.mean()
        d = np.sqrt((x * x).sum() * (y * y).sum())
        if d > 0:
            c = float((x * y).sum() / d)
            if c > best[0]:
                best = (c, L * dt)
    return best


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"E:\Roncador_FaciesGAN_petrelgrid\compare")
    ours, t_o = read(C.OUT / "segy_twt" / "seismic_twt.sgy")
    dt = float(t_o[1] - t_o[0])
    files = sorted(folder.glob("*.sgy")) + sorted(folder.glob("*.segy"))
    if not files:
        print("no SEG-Y in", folder)
        return
    print(f"ours: {len(ours)} traces, {t_o[0]:.0f}-{t_o[-1]:.0f} ms at {dt:g} ms")
    for fp in files:
        ref, t_r = read(fp)
        common = sorted(set(ours) & set(ref))
        print(f"\n=== {fp.name}: {len(ref)} traces, {t_r[0]:.0f}-{t_r[-1]:.0f} ms at {t_r[1] - t_r[0]:g} ms; "
              f"{len(common)} traces in common")
        if not common:
            print("  no common (inline, crossline): check the byte locations / numbering of the export")
            continue
        sel = common[:: max(1, len(common) // 3000)]
        for wname, (w0, w1) in WINDOWS.items():
            tt = np.arange(w0, w1 + 1e-6, dt)
            cs, lags = [], []
            for key in sel:
                a = np.interp(tt, t_o, ours[key])
                b = np.interp(tt, t_r, ref[key])
                if not (np.any(a) and np.any(b)):
                    continue
                c, L = best_corr(a, b, dt)
                cs.append(c)
                lags.append(L)
            cs, lags = np.array(cs), np.array(lags)
            if len(cs):
                print(f"  {wname:38s} corr median {np.median(cs):.3f} (p10 {np.percentile(cs, 10):.3f}, "
                      f"p90 {np.percentile(cs, 90):.3f}), lag median {np.median(lags):+.1f} ms, n={len(cs)}")


if __name__ == "__main__":
    main()
