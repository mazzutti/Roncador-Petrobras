"""Step 2b - well-to-seismic tie by synthetic seismogram cross-correlation.

For each well with VP and RHO: acoustic impedance in TWT (current time-depth), blocked to the cube
sampling (DT), reflectivity, convolution with a Ricker wavelet whose peak frequency is estimated from
the seismic at the wells, and normalised cross-correlation with the full stack (mean of near/mid/far,
3x3 traces around the well). The best bulk shift within +-MAX_SHIFT ms is kept when the correlation is
good enough; polarity is chosen globally (median over wells).

Output: WORK/well_ties.csv (well, shift_ms, corr, corr_zero, accepted). s03 applies shift_ms to the
well TWT before upscaling.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from faciesgan_export import config as C

MAX_SHIFT = 24.0        # ms
MIN_CORR = 0.30
MIN_GAIN = 0.03         # correlation gain over zero shift required to move a well


def ricker(f, dt, n=None):
    n = n or int(0.2 / (dt / 1000.0)) | 1
    t = (np.arange(n) - n // 2) * dt / 1000.0
    a = (np.pi * f * t) ** 2
    return (1 - 2 * a) * np.exp(-a)


def ncc(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 30:
        return np.nan
    a, b = a[m] - a[m].mean(), b[m] - b[m].mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else np.nan


def main():
    ax = np.load(C.WORK / "axes.npy", allow_pickle=True).item()
    ils, xls, ts = ax["il"], ax["xl"], ax["t"]
    nt = len(ts)
    stacks = [np.load(C.WORK / f"seis_{s}.npy", mmap_mode="r") for s in ("near", "mid", "far")]
    wells = pd.read_parquet(C.WORK / "wells.parquet")
    heads = pd.read_csv(C.WORK / "well_heads.csv")
    # wells without their own time-depth (nearest checkshot): the tie shift is applied to the logs,
    # searched around the offset predicted by the velocity model. TWT_RAW keeps s01's TWT (idempotent).
    if "TWT_RAW" not in wells:
        wells["TWT_RAW"] = wells.TWT
    # wells already tied to horizon markers keep that tie (treated as wells with their own time-depth)
    borrowed = set(heads.loc[heads.td_source.astype(str).str.startswith("checkshot:")
                             & ~heads.td_source.astype(str).str.contains("horizon_tie")
                             & (heads.n_ties.fillna(0) == 0), "well"])
    prior = {}
    for name in borrowed:
        d = wells[(wells.WELL == name) & wells.TVDSS.between(2400, 3500)]
        dm = (d.TWT_MODEL - d.TWT_RAW) if "TWT_MODEL" in d else pd.Series(dtype=float)
        prior[name] = int(np.rint(np.nanmedian(dm) / C.DT)) if dm.notna().any() else 0

    def trace(i, j):
        i0, i1 = max(i - 1, 0), min(i + 2, len(ils))
        j0, j1 = max(j - 1, 0), min(j + 2, len(xls))
        return np.mean([np.asarray(s[i0:i1, j0:j1]).mean((0, 1)) for s in stacks], 0)

    # dominant frequency from the seismic at the wells
    spec, cols = [], []
    for _, h in heads[heads.inside].iterrows():
        i = int(np.clip(np.rint((h.il_res - ils[0]) / C.IL_STEP), 0, len(ils) - 1))
        j = int(np.clip(np.rint((h.xl_res - xls[0]) / C.XL_STEP), 0, len(xls) - 1))
        cols.append((h.well, i, j))
        tr = trace(i, j)
        spec.append(np.abs(np.fft.rfft(tr * np.hanning(nt))))
    freqs = np.fft.rfftfreq(nt, d=C.DT / 1000.0)
    fpk = float(freqs[np.argmax(np.mean(spec, 0)[1:]) + 1])
    w = ricker(fpk, C.DT)
    print(f"dominant frequency {fpk:.1f} Hz (Ricker wavelet)")

    lags = np.arange(-int(MAX_SHIFT / C.DT), int(MAX_SHIFT / C.DT) + 1)
    rows = []
    for (name, i, j) in cols:
        d = wells[(wells.WELL == name) & wells.VP.notna() & wells.RHO.notna()]
        if len(d) < 200:
            continue
        k = np.rint((d.TWT_RAW.values - ts[0]) / C.DT).astype(int)
        ok = (k >= 0) & (k < nt)
        ai = pd.Series(d.VP.values[ok] * d.RHO.values[ok]).groupby(k[ok]).mean()
        AI = np.full(nt, np.nan)
        AI[ai.index.values] = ai.values
        rc = np.zeros(nt)
        rc[1:] = np.nan_to_num((AI[1:] - AI[:-1]) / (AI[1:] + AI[:-1]))
        syn = np.convolve(rc, w, mode="same")
        valid = np.isfinite(AI)
        valid[1:] &= np.isfinite(AI[:-1])
        syn[~valid] = np.nan
        # seismic along the real well path (deviated wells): position of the well at each time sample
        tr = trace(i, j)
        pth = pd.DataFrame({"k": k[ok], "il": d.IL.values[ok], "xl": d.XL.values[ok]}).groupby("k").mean()
        if len(pth) > 1:
            kk = np.arange(nt)
            pi = np.clip(np.rint((np.interp(kk, pth.index, pth.il) - ils[0]) / C.IL_STEP).astype(int), 0, len(ils) - 1)
            pj = np.clip(np.rint((np.interp(kk, pth.index, pth.xl) - xls[0]) / C.XL_STEP).astype(int), 0, len(xls) - 1)
            for (a, b), grp in pd.Series(kk).groupby([pi, pj]):
                if (a, b) != (i, j):
                    tr[grp.values] = trace(a, b)[grp.values]
        cc = {}
        p0 = prior.get(name, 0)
        for lag in lags + p0:                             # synthetic shifted by `lag` samples
            s = np.full(nt, np.nan)
            if lag >= 0:
                s[lag:] = syn[:nt - lag]
            else:
                s[:lag] = syn[-lag:]
            cc[int(lag)] = ncc(s, tr)
        rows.append(dict(well=name, cc=cc, p0=p0))
    # global polarity: sign of the median zero-lag correlation of the best |cc|
    best_signed = [max(r["cc"].values(), key=lambda v: abs(v) if np.isfinite(v) else -1) for r in rows]
    pol = 1.0 if np.nanmedian(best_signed) >= 0 else -1.0
    print("polarity:", "normal" if pol > 0 else "reversed")
    out = []
    for r in rows:
        cc = {k: pol * v for k, v in r["cc"].items()}
        lag = max(cc, key=lambda k: cc[k] if np.isfinite(cc[k]) else -9)
        p0 = r["p0"]
        c0 = cc.get(p0, np.nan)
        acc = bool(cc[lag] >= MIN_CORR and (cc[lag] - c0) >= MIN_GAIN)
        shift = float(lag * C.DT) if acc else float(p0 * C.DT)
        if r["well"] in borrowed:              # moved logs: the seismic window needs no extra shift
            out.append(dict(well=r["well"], shift_ms=0.0, applied_to_logs_ms=shift, prior_ms=float(p0 * C.DT),
                            best_shift_ms=float(lag * C.DT), corr=round(cc[lag], 3), corr_zero=round(c0, 3),
                            accepted=acc))
        else:
            out.append(dict(well=r["well"], shift_ms=shift if acc else 0.0, applied_to_logs_ms=0.0, prior_ms=0.0,
                            best_shift_ms=float(lag * C.DT), corr=round(cc[lag], 3), corr_zero=round(c0, 3),
                            accepted=acc))
    df = pd.DataFrame(out)
    # borrowed-checkshot wells without enough logs for a synthetic: velocity-model prior only
    for name in sorted(borrowed - set(df.well)):
        df.loc[len(df)] = dict(well=name, shift_ms=0.0, applied_to_logs_ms=float(prior[name] * C.DT),
                               prior_ms=float(prior[name] * C.DT), best_shift_ms=np.nan, corr=np.nan,
                               corr_zero=np.nan, accepted=False)
    applied = dict(zip(df.well, df.applied_to_logs_ms))
    wells["TWT"] = wells.TWT_RAW + wells.WELL.map(applied).fillna(0.0)
    wells.to_parquet(C.WORK / "wells.parquet")
    df.to_csv(C.WORK / "well_ties.csv", index=False)
    print(df.to_string(index=False))
    print(f"median corr: zero shift {df['corr_zero'].median():.2f} -> tied {df['corr'].median():.2f}")


if __name__ == "__main__":
    main()
