"""Step 10 - Bayesian linearised simultaneous (AVO) inversion of the near/mid/far stacks (Python,
replaces the Petrel QI case, which has no public API and must be set up in the Petrel UI).

Method (Buland & Omre 2003, Geophysics 68:185):
    m(t) = [ln VP, ln VS, ln RHO]; reflectivity of stack i  r_i(t) = a_i . (m(t) - m(t-1))
    a_i = [1/(2 cos^2 th), -4 k^2 sin^2 th, (1 - 4 k^2 sin^2 th)/2]   (Aki-Richards, k = VS/VP)
    d_i = w_i * r_i + e_i
    prior  m ~ N(mu_LFM, Sigma_m (x) C(tau)),  noise e_i ~ N(0, s_i^2) white
The forward operator is stationary, so the posterior mean is solved exactly per frequency with a
3x3 gain matrix that is the same for every trace (fast; whole cube in minutes).

Inputs (from s09, inversion grid; sampling and angles of config.SEISMIC, file names in grid.json):
    faciesgan_work/inversion/FaciesGAN_{NEAR,MID,FAR}_<angle>deg.f32, FaciesGAN_LFM_{AI,VPVS,RHO}.f32
Wells (wells.parquet, tied TWT) give: the wavelet of each stack (least squares, pooled over wells),
the noise level (wavelet-fit residual), Sigma_m and the temporal correlation (high-pass log residuals).
Outputs:
    faciesgan_work/inversion/INV_{AI,VPVS,RHO}.f32          inversion grid
    faciesgan_work/time_INV_{AI,VPVS,RHO}.npy               modelling time grid (axes.npy), NaN outside
    faciesgan_work/inversion/inversion_qc.json, wavelets.npz
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import ndimage

from faciesgan_export import config as C

INV = C.WORK / "inversion"
STACK_FILES = {"near": "FaciesGAN_NEAR_11deg", "mid": "FaciesGAN_MID_22deg", "far": "FaciesGAN_FAR_33deg"}
WAV_MS = 120.0          # wavelet length
WAV_DAMP = 0.05         # relative damping of the least-squares wavelet
HP_SIGMA_MS = 30.0      # same low-pass as the LFM: log residuals above it define the prior
NFFT = 1024
# CLI: s10_inversion [noise_scale] [suffix] - scales the noise variance estimated at the wells (it
# includes residual tie errors, so it is pessimistic); suffix names the output files
import sys as _sys
NOISE_SCALE = float(_sys.argv[1]) if len(_sys.argv) > 1 else 1.0
SUFFIX = _sys.argv[2] if len(_sys.argv) > 2 else ""


def load_grid():
    g = json.loads((INV / "grid.json").read_text())
    ils, xls, ts = np.array(g["il"]), np.array(g["xl"]), np.array(g["t"])
    shape = (len(ils), len(xls), len(ts))
    mm = lambda n: np.memmap(INV / f"{n}.f32", dtype="<f4", mode="r", shape=shape)
    stacks = {s: mm(f) for s, f in g.get("stack_files", STACK_FILES).items()}   # written by s09
    lfm = {n: mm(f"FaciesGAN_LFM_{n}") for n in ("AI", "VPVS", "RHO")}
    return ils, xls, ts, g["angles"], stacks, lfm


def lfm_m(lfm, i):
    """Prior mean [ln VP, ln VS, ln RHO] of inline i, shape (nxl, nt, 3)."""
    ai, vpvs, rho = (np.asarray(lfm[n][i], float) for n in ("AI", "VPVS", "RHO"))
    lvp = np.log(ai / rho)
    return np.stack([lvp, lvp - np.log(vpvs), np.log(rho)], -1)


def well_series(wells, heads, ils, xls, ts, dt):
    """Per well: blocked logs on the inversion time axis and the trace index along the path."""
    out = []
    inside = set(heads.loc[heads.inside, "well"])
    for name, d in wells[wells.WELL.isin(inside) & wells.VP.notna() & wells.VS.notna() & wells.RHO.notna()
                         & (wells.VS > 0.3)].groupby("WELL"):
        k = np.rint((d.TWT.values - ts[0]) / dt).astype(int)
        ok = (k >= 0) & (k < len(ts))
        if ok.sum() < 300:
            continue
        g = pd.DataFrame({"k": k[ok], "lvp": np.log(d.VP.values[ok]), "lvs": np.log(d.VS.values[ok]),
                          "lrho": np.log(d.RHO.values[ok]), "il": d.IL.values[ok], "xl": d.XL.values[ok]}
                         ).groupby("k").mean()
        if len(g) < 80:
            continue
        kk = np.arange(g.index.min(), g.index.max() + 1)
        g = g.reindex(kk).interpolate(limit=3)
        ii = np.clip(np.rint((g.il.values - ils[0]) / (ils[1] - ils[0])), 0, len(ils) - 1)
        jj = np.clip(np.rint((g.xl.values - xls[0]) / (xls[1] - xls[0])), 0, len(xls) - 1)
        out.append(dict(well=name, k=kk, m=g[["lvp", "lvs", "lrho"]].values, i=ii, j=jj))
    return out


def gather(cube, ws):
    """Seismic along the well path (NaN where the well has no index)."""
    i = np.nan_to_num(ws["i"], nan=0).astype(int)
    j = np.nan_to_num(ws["j"], nan=0).astype(int)
    v = np.asarray(cube[i, j, ws["k"]], float)
    v[~np.isfinite(ws["i"]) | ~np.isfinite(ws["j"])] = np.nan
    return v


def coeffs(theta_deg, k):
    th = np.radians(theta_deg)
    s2 = np.sin(th) ** 2
    return np.array([0.5 / np.cos(th) ** 2, -4 * k * k * s2, 0.5 * (1 - 4 * k * k * s2)])


def refl(m, a):
    r = np.full(len(m), np.nan)
    r[1:] = (np.diff(m, axis=0) * a).sum(1)
    return r


def ls_wavelet(rs, ds, nw):
    """Least-squares wavelet (length nw, centred) pooled over wells: d = conv(r, w)."""
    h = nw // 2
    A, b = [], []
    for r, d in zip(rs, ds):
        n = len(r)
        for t in range(h, n - h):
            seg = r[t - h:t + h + 1][::-1]
            if np.isfinite(d[t]) and np.isfinite(seg).all():
                A.append(seg)
                b.append(d[t])
    A, b = np.asarray(A), np.asarray(b)
    lam = WAV_DAMP * np.trace(A.T @ A) / nw
    w = np.linalg.solve(A.T @ A + lam * np.eye(nw), A.T @ b)
    w *= np.hanning(nw + 2)[1:-1] ** 0.5
    res = b - A @ w
    return w, float(np.var(res)), float(np.corrcoef(A @ w, b)[0, 1]), len(b)


def wavelet_phase(w, dt):
    W = np.fft.rfft(np.roll(np.pad(w, (0, NFFT - len(w))), -(len(w) // 2)))
    f = np.fft.rfftfreq(NFFT, dt / 1000)
    amp = np.abs(W)
    band = amp > 0.5 * amp.max()
    ph = np.degrees(np.angle(np.sum(W[band] * amp[band])))
    return float(ph), float(f[np.argmax(amp)])


def main():
    ils, xls, ts, angles, stacks, lfm = load_grid()
    dt = float(ts[1] - ts[0])
    ni, nj, nt = len(ils), len(xls), len(ts)
    wells = pd.read_parquet(C.WORK / "wells.parquet")
    heads = pd.read_csv(C.WORK / "well_heads.csv")
    W = well_series(wells, heads, ils, xls, ts, dt)
    print(f"wells with VP, VS, RHO in the window: {len(W)}", flush=True)

    # --- prior: covariance and temporal correlation of the high-pass log residuals
    sig = HP_SIGMA_MS / dt
    res, acf = [], []
    for ws in W:
        m = pd.DataFrame(ws["m"]).interpolate(limit_direction="both").values
        r = m - ndimage.gaussian_filter1d(m, sig, axis=0, mode="nearest")
        ws["mfull"] = m
        res.append(r)
        x = r - r.mean(0)
        a = np.array([np.mean([np.corrcoef(x[:-L or None, c], x[L:, c])[0, 1] if L else 1.0
                               for c in range(3)]) for L in range(40)])
        acf.append(a)
    R = np.concatenate(res)
    Sm = np.cov(R.T)
    acf = np.nanmean(acf, 0)
    L_e = float(np.interp(np.exp(-1), acf[::-1], np.arange(len(acf))[::-1]))   # samples
    vpvs_w = float(np.exp(np.median(np.concatenate([ws["mfull"][:, 0] - ws["mfull"][:, 1] for ws in W]))))
    k = 1.0 / vpvs_w
    print(f"prior std ln(VP,VS,RHO) {np.sqrt(np.diag(Sm)).round(3)}, corr\n{np.corrcoef(R.T).round(2)}\n"
          f"temporal correlation length {L_e * dt:.1f} ms, median VP/VS {vpvs_w:.2f}", flush=True)

    # --- wavelets (least squares at the wells) and noise
    nw = int(WAV_MS / dt) | 1
    A = {s: coeffs(angles[s], k) for s in stacks}
    wav, noise, qc = {}, {}, {"wavelets": {}}
    for s in stacks:
        rs = [refl(ws["mfull"], A[s]) for ws in W]
        ds = [gather(stacks[s], ws) for ws in W]
        w, nv, cc, n = ls_wavelet(rs, ds, nw)
        wav[s], noise[s] = w, nv * NOISE_SCALE
        ph, fpk = wavelet_phase(w, dt)
        qc["wavelets"][s] = dict(corr_fit=round(cc, 3), n=n, phase_deg=round(ph, 1), peak_hz=round(fpk, 1),
                                 snr=round(float(np.var(np.concatenate(ds)[np.isfinite(np.concatenate(ds))])) / nv, 2))
        print(f"wavelet {s} ({angles[s]} deg): fit corr {cc:.2f}, phase {ph:.0f} deg, peak {fpk:.0f} Hz, "
              f"S/N {qc['wavelets'][s]['snr']}", flush=True)
    np.savez(INV / f"wavelets{SUFFIX}.npz", dt=dt, **wav)

    # --- frequency-domain gain K(f) (3 params x 3 stacks), same for all traces
    om = 2 * np.pi * np.fft.rfftfreq(NFFT)                    # rad / sample
    lag = np.minimum(np.arange(NFFT), NFFT - np.arange(NFFT))
    Sf = np.maximum(np.fft.rfft(np.exp(-(lag / max(L_e, 0.5)) ** 2)).real, 1e-6)   # Gaussian correlation
    D = 1 - np.exp(-1j * om)                                  # first difference
    sn = list(stacks)
    Wf = {s: np.fft.rfft(np.roll(np.pad(wav[s], (0, NFFT - nw)), -(nw // 2))) for s in sn}
    G = np.stack([np.stack([Wf[s] * A[s][c] * D for c in range(3)], -1) for s in sn], 1)   # (nf, 3s, 3p)
    Sig = Sf[:, None, None] * Sm[None]                                                   # (nf, 3p, 3p)
    GH = np.conj(np.transpose(G, (0, 2, 1)))
    Cd = G @ Sig @ GH + np.diag([noise[s] for s in sn])[None]
    K = Sig @ GH @ np.linalg.inv(Cd)                                                     # (nf, 3p, 3s)

    taper = np.ones(nt)
    nb = 20
    taper[:nb] = taper[-nb:][::-1] = np.hanning(2 * nb)[:nb]
    outs = {n: np.memmap(INV / f"INV_{n}{SUFFIX}.f32", dtype="<f4", mode="w+", shape=(ni, nj, nt))
            for n in ("AI", "VPVS", "RHO")}
    for i in range(ni):
        mu = lfm_m(lfm, i)                                                   # (nj, nt, 3)
        d = np.stack([np.asarray(stacks[s][i], float) for s in sn], -1)      # (nj, nt, 3)
        Mu = np.fft.rfft(mu - mu.mean(1, keepdims=True), NFFT, axis=1)
        dm = d - np.fft.irfft(np.einsum("fsp,jfp->jfs", G, Mu), NFFT, axis=1)[:, :nt]
        Dd = np.fft.rfft(dm * taper[None, :, None], NFFT, axis=1)
        m = mu + np.fft.irfft(np.einsum("fps,jfs->jfp", K, Dd), NFFT, axis=1)[:, :nt]
        outs["AI"][i] = np.exp(m[..., 0] + m[..., 2])
        outs["VPVS"][i] = np.exp(m[..., 0] - m[..., 1])
        outs["RHO"][i] = np.exp(m[..., 2])
        if i % 50 == 0:
            print(f"inline {i}/{ni}", flush=True)
    for o in outs.values():
        o.flush()

    # --- QC at the wells: correlation with the logs (band-limited to the seismic band)
    qc["wells"] = {}
    for ws in W:
        m = ws["mfull"]
        logs = {"AI": np.exp(m[:, 0] + m[:, 2]), "VPVS": np.exp(m[:, 0] - m[:, 1]), "RHO": np.exp(m[:, 2])}
        row = {}
        for n in outs:
            inv = gather(outs[n], ws)
            lf = gather(np.memmap(INV / f"FaciesGAN_LFM_{n}.f32", dtype="<f4", mode="r", shape=(ni, nj, nt)), ws)
            lg = ndimage.gaussian_filter1d(logs[n], 1.5)
            ok = np.isfinite(inv) & np.isfinite(lg) & np.isfinite(lf)
            if ok.sum() > 50:
                row[n] = dict(r_inv=round(float(np.corrcoef(inv[ok], lg[ok])[0, 1]), 3),
                              r_lfm=round(float(np.corrcoef(lf[ok], lg[ok])[0, 1]), 3))
        qc["wells"][ws["well"]] = row
    for n in outs:
        a = [v[n]["r_inv"] for v in qc["wells"].values() if n in v]
        b = [v[n]["r_lfm"] for v in qc["wells"].values() if n in v]
        qc[f"median_r_{n}"] = dict(inversion=float(np.median(a)), lfm_only=float(np.median(b)))
        print(f"{n}: median corr with logs - inversion {np.median(a):.2f}, LFM only {np.median(b):.2f}")
    qc.update(prior_std=np.sqrt(np.diag(Sm)).tolist(), corr_len_ms=L_e * dt, vpvs=vpvs_w,
              noise={s: noise[s] for s in sn})
    (INV / f"inversion_qc{SUFFIX}.json").write_text(json.dumps(qc, indent=1))

    # --- resample to the modelling time grid (axes.npy) for the facies classifier
    ax = np.load(C.WORK / "axes.npy", allow_pickle=True).item()
    il4, xl4, t4 = ax["il"], ax["xl"], ax["t"]
    fi = np.rint((il4 - ils[0]) / (ils[1] - ils[0])).astype(int)
    fj = np.rint((xl4 - xls[0]) / (xls[1] - xls[0])).astype(int)
    fk = (t4 - ts[0]) / dt
    okk = (fk >= 0) & (fk <= nt - 1)
    for n, o in outs.items():
        res = np.full((len(il4), len(xl4), len(t4)), np.nan, np.float32)
        for a, i in enumerate(fi):
            if 0 <= i < ni:
                tr = ndimage.gaussian_filter1d(np.asarray(o[i][np.clip(fj, 0, nj - 1)], float), 1.0, axis=1)
                v = np.stack([np.interp(fk[okk], np.arange(nt), x) for x in tr])
                v[(fj < 0) | (fj >= nj)] = np.nan
                res[a][:, okk] = v
        np.save(C.WORK / f"time_INV_{n}{SUFFIX}.npy", res)
        print("saved", C.WORK / f"time_INV_{n}{SUFFIX}.npy", flush=True)
    print("done")


if __name__ == "__main__":
    main()
