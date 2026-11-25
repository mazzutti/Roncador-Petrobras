"""Step 2 - decimated angle-stack cubes on the output grid (time domain).

Seismic source = config.SEISMIC (config.SEISMIC_SOURCE):
  ava2005      AVA_BF001B_2005 9-18 / 18-27 / 27-36 deg stacks exported from the Petrel project: Petrel
               numbering in bytes 189/193 (converted to the internal numbering), 2800-4500 ms at 4 ms,
               file TWT = internal TWT + twt_shift_ms. Outside the file window the cubes are 0.
  qmarine2012  (legacy) QMarine2012 NEAR11/MID22/FAR33: inline bytes 1-4, CMP bytes 21-24, int32,
               1500-5000 ms @ 2 ms; ~0.3 % corrupted headers are discarded (filled by interpolation).
Traces are resampled to the target axis with an exact (FFT) fractional shift and, when decimating, the
same box anti-alias filter as before.

Output: WORK/seis_<stack>.npy  float32 (nil, nxl, nt) on IL/XL step grid, DT ms
        WORK/seis_mask.npy     bool (nil, nxl) live traces
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import segyio
from scipy import ndimage

from faciesgan_export import config as C
from faciesgan_export import readers as R


def grid_axes():
    ils = np.arange(C.IL_MIN, C.IL_MAX + 1, C.IL_STEP)
    xls = np.arange(C.XL_MIN, C.XL_MAX + 1, C.XL_STEP)
    ts = np.arange(C.T_MIN, C.T_MAX + 1e-6, C.DT)
    return ils, xls, ts


def trace_index(path):
    """Map (il, xl) -> trace number using validated headers."""
    with segyio.open(path, ignore_geometry=True) as s:
        il = s.attributes(1)[:]
        xl = s.attributes(21)[:]
        x = s.attributes(73)[:]
        y = s.attributes(77)[:]
        ns = s.attributes(115)[:]
    ex, ey = R.ilxl_to_xy(il, xl)
    ok = ((il >= C.IL_MIN) & (il <= C.IL_MAX) & (xl >= C.XL_MIN) & (xl <= C.XL_MAX)
          & (np.abs(x - ex) < 2) & (np.abs(y - ey) < 2) & (ns == 1751))
    print(f"  {path.name}: {ok.sum()}/{len(ok)} valid headers")
    return il[ok], xl[ok], np.flatnonzero(ok)


def inpaint(cube, mask):
    """Fill dead traces with the nearest live trace."""
    if mask.all():
        return cube
    idx = ndimage.distance_transform_edt(~mask, return_distances=False, return_indices=True)
    return cube[idx[0], idx[1]]


def stack_geometry(path):
    """Valid traces of a stack of the configured source: internal (il, xl), trace numbers and the
    file sample times converted to internal TWT (ms)."""
    S = C.SEISMIC
    if S["numbering"] == "internal":
        il, xl, tn = trace_index(path)
        t_int = C.T_MIN + C.T_SI * np.arange(1751) - S["twt_shift_ms"]
        return il, xl, tn, t_int
    with segyio.open(str(path), ignore_geometry=True) as s:
        pil = s.attributes(S["il_byte"])[:].astype(np.int64)
        pxl = s.attributes(S["xl_byte"])[:].astype(np.int64)
        x = s.attributes(181)[:].astype(float)
        y = s.attributes(185)[:].astype(float)
        sc = float(s.header[0][71])                     # coordinate scalar (byte 71)
        t_file = np.asarray(s.samples, float)
    if sc:
        f = 1.0 / abs(sc) if sc < 0 else sc
        x, y = x * f, y * f
    il = C.PETREL_IL_REF - (pil - C.PETREL_IL0)          # Petrel -> internal numbering
    xl = C.PETREL_XL_REF + (pxl - C.PETREL_XL0)
    ex, ey = R.ilxl_to_xy(il, xl)
    ok = (np.abs(x - ex) < 3) & (np.abs(y - ey) < 3)
    print(f"  {Path(path).name}: {ok.sum()}/{len(ok)} traces consistent with the survey geometry, "
          f"file TWT {t_file[0]:.0f}-{t_file[-1]:.0f} ms -> internal {t_file[0] - S['twt_shift_ms']:.0f}-"
          f"{t_file[-1] - S['twt_shift_ms']:.0f} ms")
    return il[ok], xl[ok], np.flatnonzero(ok), t_file - S["twt_shift_ms"]


def resampler(t_in, t_out):
    """Function (ntr, n_in) -> (ntr, len(t_out)): exact fractional shift (FFT) onto the t_out phase, box
    anti-alias + decimation when t_out is coarser (integer ratio), 0 outside t_in."""
    dti, dto = float(t_in[1] - t_in[0]), float(t_out[1] - t_out[0])
    step = dto / dti
    if abs(step - round(step)) > 1e-6 or round(step) < 1:
        raise ValueError(f"output step {dto} ms is not an integer multiple of the input step {dti} ms")
    step = int(round(step))
    q0 = (t_out[0] - t_in[0]) / dti
    base = int(np.floor(q0 + 1e-9))
    phi = q0 - base
    if phi > 1 - 1e-6:
        base, phi = base + 1, 0.0
    idx = base + step * np.arange(len(t_out))
    valid = (idx >= 0) & (idx < len(t_in))

    def f(T):
        T = np.asarray(T, np.float64)
        if phi > 1e-6:                                    # y[n] = x[n + phi]
            pad = 32
            Tp = np.pad(T, ((0, 0), (pad, pad)))
            n = Tp.shape[1]
            F = np.fft.rfft(Tp, axis=1) * np.exp(2j * np.pi * np.fft.rfftfreq(n) * phi)
            T = np.fft.irfft(F, n, axis=1)[:, pad:pad + T.shape[1]]
        if step > 1:
            T = ndimage.uniform_filter1d(T, step, axis=1)
        out = np.zeros((T.shape[0], len(t_out)), np.float32)
        out[:, valid] = T[:, idx[valid]]
        return out
    return f


def load_stack(path, ils, xls, ts, label=""):
    """Stack of the configured source on the grid (ils, xls, ts internal): cube float32, live mask.
    Dead / absurd-amplitude traces are filled with the nearest live trace."""
    il, xl, tn, t_int = stack_geometry(path)
    dil = int(ils[1] - ils[0]) if len(ils) > 1 else 1
    dxl = int(xls[1] - xls[0]) if len(xls) > 1 else 1
    sel = ((il - ils[0]) % dil == 0) & ((xl - xls[0]) % dxl == 0)
    sel &= (il >= ils[0]) & (il <= ils[-1]) & (xl >= xls[0]) & (xl <= xls[-1])
    il, xl, tn = il[sel], xl[sel], tn[sel]
    ii, jj = (il - ils[0]) // dil, (xl - xls[0]) // dxl
    rs = resampler(t_int, ts)
    cube = np.zeros((len(ils), len(xls), len(ts)), np.float32)
    mask = np.zeros((len(ils), len(xls)), bool)
    order = np.argsort(tn)                                # sequential file access
    with segyio.open(str(path), ignore_geometry=True) as s:
        for b0 in range(0, len(order), 4096):
            blk = order[b0:b0 + 4096]
            T = np.stack([s.trace[int(tn[k])] for k in blk])
            cube[ii[blk], jj[blk]] = rs(T)
            mask[ii[blk], jj[blk]] = True
            if b0 % (4096 * 25) == 0:
                print(f"  {label or Path(path).name}: {b0}/{len(order)}", flush=True)
    rms = np.sqrt((cube ** 2).mean(-1))                   # amplitude QC (corrupted payload)
    med = np.median(rms[mask])
    bad = mask & ((rms > 20 * med) | (rms == 0))
    mask &= ~bad
    print(f"  {label}: live={mask.sum()}/{mask.size} bad-amplitude={bad.sum()}", flush=True)
    return inpaint(cube, mask), mask


def main():
    C.WORK.mkdir(parents=True, exist_ok=True)
    ils, xls, ts = grid_axes()
    nil, nxl, nt = len(ils), len(xls), len(ts)
    print("grid", nil, nxl, nt, "| seismic source", C.SEISMIC_SOURCE, C.ANGLES,
          f"twt shift {C.SEISMIC['twt_shift_ms']:+g} ms")
    masks = []
    for name, path in C.ANGLE_STACKS.items():
        cube, mask = load_stack(path, ils, xls, ts, name)
        np.save(C.WORK / f"seis_{name}.npy", cube)
        masks.append(mask)
    np.save(C.WORK / "seis_mask.npy", np.logical_and.reduce(masks))
    np.save(C.WORK / "axes.npy", dict(il=ils, xl=xls, t=ts), allow_pickle=True)


if __name__ == "__main__":
    main()
