"""Improvement experiments for the facies ensemble (3 members + vertical Markov), blind-well (LOWO).

Baseline = s11 configuration (alpha 0.5, equal weights, global transition matrix).
Experiments (CLI flags, any combination; every run also reports the baseline):
    ties     1. re-tie the wells: angle synthetics with the s10 wavelets, target window (Ksis-60 ms ..
                Macae+40 ms), bulk shift + linear stretch -> WORK/well_ties_v2.csv; models trained/tested
                with the new seismic alignment (TIEK per sample)
    fluid    2. fluid model p(HC | X, Y, TVDSS, zone) on the training sand cells (learns the contacts of
                each area) re-weighting the brine/HC split of the ensemble, strength gamma
    gassmann 4. Gassmann fluid substitution: brine copies of the HC sand cells and oil copies of the brine
                sand cells, inverted properties shifted by the (smoothed) log change, added to the
                impedance likelihood (KDE) only
    metrics  5. alternative scores: shaly sand merged into non-reservoir (3 classes, also retrained),
                seismic-scale labels (3-cell mode filter on truth and prediction)
    recal    A. decision recalibration: class weights on the FAC4 posterior maximising the balanced accuracy
                (nested LOWO; variants with at most 2 / 5 points loss of overall accuracy)
    ntg      B. seismic-scale labels: cells with 30-70 % (and 20-80 %) sand samples -> shaly/heterolithic;
                scored on the new labels and on the original ones, alone and with A
    (recal / ntg also test two smooth fluid models against the tree model, whose X/Y splits create
     straight-edged steps: fluidJ = tree model averaged over positions shifted up to 400 m, fluidI = kernel
     interpolation of the wells' HC fraction per zone, 1.5 km horizontally and 40 m in depth)
(3. near/mid/far alignment was checked separately: residual lags are spatially incoherent noise.)
Output: WORK/experiments.json (merged with earlier runs)
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.stats import gaussian_kde
from sklearn.ensemble import HistGradientBoostingClassifier

from faciesgan_export import config as C
from faciesgan_export import s03_model as M
from faciesgan_export.s03_model import DERIVED_WEIGHT, NZONE, PROPS, STACKS, Trend, build_X, gbc, seismic_features
from faciesgan_export.s10c_bayes_facies import INV_PROPS, ei_log, forward_backward

OUT = C.WORK / "experiments.json"


def coeffs(theta_deg, k):
    """Aki-Richards coefficients for [ln VP, ln VS, ln RHO] (as in s10_inversion)."""
    th = np.radians(theta_deg)
    s2 = np.sin(th) ** 2
    return np.array([0.5 / np.cos(th) ** 2, -4 * k * k * s2, 0.5 * (1 - 4 * k * k * s2)])
SAND = (2, 8, 9, 10)
HC = (9, 10)

# ---------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------
SPEC_HZ = (15.0, 25.0, 35.0)


def trace_attributes(tr, dt_ms):
    """Thin-bed sensitive attributes of one trace (nt,): Hilbert envelope, instantaneous frequency (Hz) and
    spectral-decomposition amplitudes at SPEC_HZ (Morlet, 3 cycles) -> (nt, 2 + len(SPEC_HZ))."""
    from scipy.signal import fftconvolve, hilbert
    tr = np.nan_to_num(np.asarray(tr, float))
    a = hilbert(tr)
    env = np.abs(a)
    ph = np.unwrap(np.angle(a))
    f = np.gradient(ph) / (2 * np.pi * dt_ms * 1e-3)
    w = np.convolve(env ** 2, np.ones(5), "same") + 1e-12
    f = np.convolve(f * env ** 2, np.ones(5), "same") / w        # envelope-weighted, smoothed
    out = [env, np.clip(f, 0, 80)]
    tt = np.arange(-40, 41) * dt_ms * 1e-3
    for fc in SPEC_HZ:
        s = 3.0 / (2 * np.pi * fc)
        wav = np.exp(2j * np.pi * fc * tt) * np.exp(-0.5 * (tt / s) ** 2)
        out.append(np.abs(fftconvolve(tr, wav / np.abs(wav).sum(), "same")))
    return np.stack(out, 1)


def load(ties_v2=None, seis_dir=None, attrs=False):
    """Well cells with seismic features (at K + TIEK), inverted features and TVDSS.
    ties_v2: {well: (shift_samples, stretch, kc)} replaces the s02b tie (TIEK varies along the well).
    seis_dir: read the seis_*.npy stacks from this folder instead of WORK (e.g. QMarine2012 on the same grid)."""
    ax = np.load(C.WORK / "axes.npy", allow_pickle=True).item()
    ils, xls, ts = ax["il"], ax["xl"], ax["t"]
    hs = np.load(C.WORK / "framework.npz")["horizons"]
    wells = pd.read_parquet(C.WORK / "wells.parquet")
    heads = pd.read_csv(C.WORK / "well_heads.csv")
    S = M.upscale_wells(wells, heads, ils, xls, ts, hs)
    kw = np.rint((wells.TWT.values - ts[0]) / C.DT).astype(int)
    tvd = pd.DataFrame({"WELL": wells.WELL.values, "K": kw, "TVDSS": wells.TVDSS.values}).groupby(["WELL", "K"]).TVDSS.mean()
    S = S.join(tvd, on=["WELL", "K"])
    if ties_v2:
        for w, (sh, st, kc) in ties_v2.items():
            m = S.WELL == w
            S.loc[m, "TIEK"] = np.rint(sh + (st - 1.0) * (S.K[m] - kc)).astype(int)
    inv = {p: np.load(C.WORK / f"time_INV_{p}.npy", mmap_mode="r") for p in INV_PROPS}
    cubes = {s: np.load((seis_dir or C.WORK) / f"seis_{s}.npy", mmap_mode="r") for s in STACKS}
    scale = {s: float(np.std(cubes[s][::8, ::8, :])) for s in STACKS}
    rows, feats, seis, att = [], [], [], []
    for (i, j), g in S.groupby(["I", "J"], sort=False):
        k = np.clip(g.K.values + g.TIEK.values, 0, len(ts) - 1)
        seis.append(seismic_features(cubes, scale, i, np.array([j]), k))
        if attrs:                                   # attributes of the 3 stacks at the cell (normalised)
            att.append(np.hstack([trace_attributes(np.asarray(cubes[s][i, j], float), C.DT)[k] /
                                  np.array([scale[s], 40.0] + [scale[s]] * len(SPEC_HZ)) for s in STACKS]))
        kk = np.clip(k[:, None] + np.array([-1, 0, 1])[None], 0, len(ts) - 1)
        with np.errstate(all="ignore"):
            feats.append(np.stack([np.nanmean(np.log(np.asarray(inv[p][i, j])[kk]), 1) for p in INV_PROPS], 1))
        rows.append(g.assign(KT=k))
    S = pd.concat(rows, ignore_index=True)
    F = np.concatenate(feats)
    jz = set(np.unique(S.ZONE[S.FAC7.notna() & S.JIFI]))
    S.loc[S.FAC7.notna() & ~S.JIFI & ~S.ZONE.isin(jz), "FAC7"] = np.nan
    if attrs:
        return S, F, np.concatenate(seis), np.concatenate(att).astype(np.float32)
    return S, F, np.concatenate(seis)


def thin_sand_mask(S, y, max_cells=2):
    """Cells of sand beds (FAC4 >= 1) at most max_cells thick along each well column (consecutive KT)."""
    y4 = np.where(np.isfinite(y), C.facies7_to_4(np.nan_to_num(y, nan=-1), S.SW.values), -1)
    thin = np.zeros(len(S), bool)
    for _, g in S.groupby("WELL"):
        o = g.index.values[np.argsort(g.KT.values)]
        kt, sand = S.KT.values[o], y4[o] >= 1
        n, a = len(o), 0
        while a < n:
            if not sand[a]:
                a += 1
                continue
            b = a
            while b + 1 < n and sand[b + 1] and kt[b + 1] - kt[b] == 1:
                b += 1
            if b - a + 1 <= max_cells:
                thin[o[a:b + 1]] = True
            a = b + 1
    return thin, y4


# ---------------------------------------------------------------------------------------------
# 1. well ties
# ---------------------------------------------------------------------------------------------
def new_ties():
    ax = np.load(C.WORK / "axes.npy", allow_pickle=True).item()
    ils, xls, ts = ax["il"], ax["xl"], ax["t"]
    nt = len(ts)
    hs = np.load(C.WORK / "framework.npz")["horizons"]
    wells = pd.read_parquet(C.WORK / "wells.parquet")
    heads = pd.read_csv(C.WORK / "well_heads.csv")
    old = M.load_ties()
    cubes = {s: np.load(C.WORK / f"seis_{s}.npy", mmap_mode="r") for s in STACKS}
    wz = np.load(C.WORK / "inversion" / "wavelets.npz")
    step = int(round(C.DT / float(wz["dt"])))
    wav = {s: wz[s][::step] for s in STACKS}
    ang = C.ANGLES                               # angles of the configured seismic source
    a = {s: coeffs(ang[s], 1 / 2.31) for s in STACKS}
    iK, iM = (C.FRAMEWORK.index(n) for n in C.RESERVOIR_INTERVAL)   # tie window: interval top - base
    dshifts = np.arange(-5, 5.01, 0.25)          # samples around the current tie (+-20 ms, no cycle skips)
    stretches = np.linspace(0.98, 1.02, 5)
    rows = []
    for name in heads.loc[heads.inside, "well"]:
        d = wells[(wells.WELL == name) & wells.VP.notna() & wells.RHO.notna()]
        if len(d) < 200:
            continue
        k = np.rint((d.TWT.values - ts[0]) / C.DT).astype(int)
        ok = (k >= 0) & (k < nt)
        vs = np.where(d.VS.values > 0.3, d.VS.values, d.VP.values / 2.31)
        g = pd.DataFrame({"k": k[ok], "lvp": np.log(d.VP.values[ok]), "lvs": np.log(vs[ok]),
                          "lrho": np.log(d.RHO.values[ok]), "il": d.IL.values[ok], "xl": d.XL.values[ok]}).groupby("k").mean()
        kk = np.arange(g.index.min(), g.index.max() + 1)
        g = g.reindex(kk).interpolate(limit=3)
        ii = np.clip(np.rint((g.il.values - ils[0]) / C.IL_STEP), 0, len(ils) - 1)
        jj = np.clip(np.rint((g.xl.values - xls[0]) / C.XL_STEP), 0, len(xls) - 1)
        ii = pd.Series(ii).ffill().bfill().values.astype(int)
        jj = pd.Series(jj).ffill().bfill().values.astype(int)
        im, jm = int(np.median(ii)), int(np.median(jj))
        t0, t1 = hs[iK, im, jm] - 60.0, hs[iM, im, jm] + 40.0
        if not (np.isfinite(t0) and np.isfinite(t1)):
            continue
        win = (ts[kk] >= t0) & (ts[kk] <= t1)
        m = g[["lvp", "lvs", "lrho"]].values
        syn = {}
        for s in STACKS:
            r = np.full(len(kk), np.nan)
            r[1:] = (np.diff(m, axis=0) * a[s]).sum(1)
            fin = np.isfinite(r)
            sy = np.convolve(np.nan_to_num(r), wav[s], mode="same")
            sy[~ndimage.binary_erosion(fin, iterations=2)] = np.nan
            syn[s] = sy
        # seismic traces (3x3 mean) along the path, full time axis
        tr = {s: np.zeros((len(kk), nt)) for s in STACKS}
        for (pi, pj), grp in pd.Series(np.arange(len(kk))).groupby([ii, jj]):
            for s in STACKS:
                c = np.asarray(cubes[s][max(pi - 1, 0):pi + 2, max(pj - 1, 0):pj + 2]).mean((0, 1))
                tr[s][grp.values] = c
        base = kk.astype(float)
        kc = float(np.median(kk[win])) if win.any() else float(np.median(kk))

        def score(sh, st):
            kq = np.clip(kc + st * (base - kc) + sh, 0, nt - 1.001)
            q0 = np.floor(kq).astype(int)
            fr = kq - q0
            n_ = np.arange(len(kq))
            cs = []
            for s in STACKS:
                x, y = syn[s], tr[s][n_, q0] * (1 - fr) + tr[s][n_, q0 + 1] * fr
                mm = win & np.isfinite(x) & np.isfinite(y)
                if mm.sum() < 25:
                    return np.nan
                xa, ya = x[mm] - x[mm].mean(), y[mm] - y[mm].mean()
                cs.append((xa * ya).sum() / np.sqrt((xa * xa).sum() * (ya * ya).sum() + 1e-12))
            return float(np.mean(cs))
        cur = old.get(name, 0.0) / C.DT
        c_cur = score(cur, 1.0)
        if not np.isfinite(c_cur):
            continue
        best = (c_cur, cur, 1.0)
        for st in stretches:
            for sh in cur + dshifts:
                c = score(sh, st)
                if np.isfinite(c) and c > best[0]:
                    best = (c, sh, st)
        acc = best[0] >= 0.30 and best[0] - c_cur >= 0.05
        rows.append(dict(well=name, kc=kc, cur_shift=cur, corr_cur=round(c_cur, 3), best_shift=best[1],
                         best_stretch=round(best[2], 3), corr_best=round(best[0], 3), accepted=acc,
                         n_win=int(win.sum())))
        print(f"  {name:13s} cur {cur:+.2f} smp corr {c_cur:+.3f} -> shift {best[1]:+.2f} stretch {best[2]:.3f} "
              f"corr {best[0]:+.3f} {'ACCEPT' if acc else ''}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(C.WORK / "well_ties_v2.csv", index=False)
    return df


def ties_dict(df):
    return {r.well: (r.best_shift, r.best_stretch, r.kc) for r in df.itertuples() if r.accepted}


# ---------------------------------------------------------------------------------------------
# 4. Gassmann
# ---------------------------------------------------------------------------------------------
K_QZ, MU_QZ, K_CL, MU_CL = 37.0, 44.0, 21.0, 7.0
K_BR, RHO_BR, K_OIL, RHO_OIL = 2.8, 1.05, 1.1, 0.80
SW_IRR = 0.2


def gassmann(vp, vs, rho, phi, sw, vsh, sw_new):
    vsh = np.clip(np.nan_to_num(vsh), 0, 1)
    kv = (1 - vsh) * K_QZ + vsh * K_CL
    kr = 1 / ((1 - vsh) / K_QZ + vsh / K_CL)
    kmin = 0.5 * (kv + kr)
    phi = np.clip(phi, 0.03, 0.4)

    def fl(s):
        return 1 / (s / K_BR + (1 - s) / K_OIL), s * RHO_BR + (1 - s) * RHO_OIL
    kf1, rf1 = fl(sw)
    kf2, rf2 = fl(sw_new)
    mu = rho * vs ** 2
    ksat = rho * vp ** 2 - 4 / 3 * mu
    # inverse Gassmann for the dry modulus
    a = ksat * (phi * kmin / kf1 + 1 - phi) - kmin
    b = phi * kmin / kf1 + ksat / kmin - 1 - phi
    kdry = np.clip(a / b, 0.5, kmin * 0.99)
    k2 = kdry + (1 - kdry / kmin) ** 2 / (phi / kf2 + (1 - phi) / kmin - kdry / kmin ** 2)
    rho2 = rho + phi * (rf2 - rf1)
    vp2 = np.sqrt((k2 + 4 / 3 * mu) / rho2)
    vs2 = np.sqrt(mu / rho2)
    return vp2, vs2, rho2


def gassmann_aug(S, F, y, keep_cong=False):
    """Fluid-substituted copies: rows (index into S, new class, dF (n,3)). keep_cong: the substituted copies of the
    conglomerate stay conglomerate (class 2; lithology, any fluid) instead of becoming brine / oil sand."""
    vp, vs, rho, phi, sw, vsh = (S[c].values.astype(float) for c in ("VP", "VS", "RHO", "PHI", "SW", "VSH"))
    good = np.isfinite(vp) & np.isfinite(vs) & (vs > 0.3) & np.isfinite(rho) & np.isfinite(phi) & np.isfinite(sw)
    hc = good & (np.isin(y, HC) | ((y == 2) & (sw < 0.5)))
    br = good & ((y == 8) | ((y == 2) & (sw >= 0.5)))
    out_i, out_c, out_d = [], [], []
    for mask, swn, cnew in ((hc, 1.0, 8), (br, SW_IRR, 9)):
        idx = np.nonzero(mask)[0]
        vp2, vs2, rho2 = gassmann(vp[idx], vs[idx], rho[idx], phi[idx], sw[idx], vsh[idx], swn)
        d = np.stack([np.log(vp2 * rho2) - np.log(vp[idx] * rho[idx]),
                      np.log(vp2 / vs2) - np.log(vp[idx] / vs[idx]),
                      np.log(rho2) - np.log(rho[idx])], 1)
        ok = np.isfinite(d).all(1)
        cc = np.where((y[idx] == 2) & keep_cong, 2, cnew)
        out_i.append(idx[ok]); out_c.append(cc[ok]); out_d.append(d[ok])
    idx, cn, d = np.concatenate(out_i), np.concatenate(out_c), np.concatenate(out_d)
    # band-limit the change like the inversion (3-sample mean along each well column)
    key = S.WELL.values[idx]
    dd = d.copy()
    for w in np.unique(key):
        m = np.nonzero(key == w)[0]
        o = m[np.argsort(S.KT.values[idx[m]])]
        kt = S.KT.values[idx[o]]
        for c in range(3):
            v = pd.Series(d[o, c]).groupby(kt).mean().reindex(np.arange(kt.min(), kt.max() + 1)).fillna(0.0)
            dd[o, c] = v.rolling(3, center=True, min_periods=1).mean().loc[kt].values
    return idx, cn, dd


# ---------------------------------------------------------------------------------------------
# ensemble LOWO
# ---------------------------------------------------------------------------------------------
JITTER_KM = [(0, 0), (0.4, 0), (-0.4, 0), (0, 0.4), (0, -0.4), (0.28, 0.28), (-0.28, 0.28), (0.28, -0.28),
             (-0.28, -0.28)]
IDW_L_KM, IDW_H_M, IDW_PRIOR = 1.5, 40.0, 2.0


def fluid_idw(FXtr, hc_tr, w_tr, FXte, q):
    """Smooth spatial fluid model: Gaussian-kernel weighted HC fraction of the training sand cells of the same
    zone; distance = horizontal / IDW_L_KM (+) TVDSS difference / IDW_H_M; IDW_PRIOR pseudo-weight at q."""
    out = np.full(len(FXte), q)
    for zz in np.unique(FXte[:, 3]):
        te = FXte[:, 3] == zz
        trm = FXtr[:, 3] == zz
        if trm.sum() < 10:
            trm = np.ones(len(FXtr), bool)
        dx = FXte[te, 0][:, None] - FXtr[trm, 0][None]
        dy = FXte[te, 1][:, None] - FXtr[trm, 1][None]
        dz = (FXte[te, 2][:, None] - FXtr[trm, 2][None]) * 50.0          # TVDSS / 50 -> m
        k = np.exp(-0.5 * ((dx * dx + dy * dy) / IDW_L_KM ** 2 + (dz / IDW_H_M) ** 2)) * w_tr[trm][None]
        out[te] = (k @ hc_tr[trm].astype(float) + IDW_PRIOR * q) / (k.sum(1) + IDW_PRIOR)
    return out


from faciesgan_export.s11_facies_ensemble import OA_MIN_W, fluid_contact, oa_contacts  # noqa: E402


def ffbs(psi, P, n, rng):
    """Forward filtering, backward sampling: n realizations (n, len) of the vertical Markov chain with local
    evidence psi (len, c) and transitions P (c, c) - the joint posterior, not the per-sample marginals."""
    L, c = psi.shape
    a = np.zeros((L, c))
    a[0] = psi[0] / psi[0].sum()
    for t in range(1, L):
        a[t] = psi[t] * (a[t - 1] @ P)
        a[t] /= a[t].sum()
    out = np.zeros((n, L), int)
    cum = np.cumsum(a[-1])
    out[:, -1] = np.minimum(np.searchsorted(cum / cum[-1], rng.random(n)), c - 1)
    for t in range(L - 2, -1, -1):
        p = a[t][None, :] * P[:, out[:, t + 1]].T          # (n, c)
        cp = np.cumsum(p, 1)
        out[:, t] = np.minimum((cp / cp[:, -1:] < rng.random(n)[:, None]).sum(1), c - 1)
    return out


def score_realizations(R_, y, sw, wn, kt, tag):
    """Realizations (len, n) of FAC7 codes vs the well labels: mean accuracy / recall per realization, FAC4
    proportions and vertical facies changes per 100 samples (truth, realizations)."""
    m = np.isfinite(R_[:, 0])
    y4 = C.facies7_to_4(y[m], sw[m])
    accs, recs, props = [], [], []
    for r in range(R_.shape[1]):
        p4 = C.facies7_to_4(R_[m, r], sw[m])
        accs.append((p4 == y4).mean())
        recs.append([(p4[y4 == c] == c).mean() for c in range(4)])
        props.append(np.bincount(p4, minlength=4)[:4] / len(p4))

    def changes(lab):
        n = s = 0
        for w in np.unique(wn[m]):
            o = np.nonzero(wn[m] == w)[0]
            o = o[np.argsort(kt[m][o])]
            l = lab[o]
            s += (np.diff(l) != 0).sum()
            n += len(l) - 1
        return 100.0 * s / max(n, 1)
    rr = np.mean(recs, 0)
    d = dict(acc4=round(float(np.mean(accs)), 4), bal4=round(float(rr.mean()), 4),
             recall4={c: round(float(v), 3) for c, v in enumerate(rr)},
             prop_true=[round(float(v), 3) for v in np.bincount(y4, minlength=4)[:4] / len(y4)],
             prop_real=[round(float(v), 3) for v in np.mean(props, 0)],
             changes_true=round(changes(y4), 2),
             changes_real=round(float(np.mean([changes(C.facies7_to_4(R_[m, r], sw[m])) for r in range(R_.shape[1])])), 2))
    print(f"{tag:34s} FAC4 {d['acc4']:.3f} bal {d['bal4']:.3f} recall {d['recall4']} | prop true {d['prop_true']} "
          f"real {d['prop_real']} | changes/100 true {d['changes_true']} real {d['changes_real']}", flush=True)
    return d


def fit_trend(Z, d, w):
    """Weighted linear trend of each column of Z (n, 2) against d (n,) -> coefficients (2, 2) [intercept, slope]."""
    A = np.stack([np.ones_like(d), d], 1) * np.sqrt(w)[:, None]
    return np.linalg.lstsq(A, Z * np.sqrt(w)[:, None], rcond=None)[0]


def compaction_slope(Z, d, y, w, m):
    """Slope (2,) of Z (n, 2) vs d shared by all classes (pooled within-class weighted regression on mask m) and
    the reference depth (weighted median of d on m)."""
    m = m & np.isfinite(d) & np.isfinite(y)
    num, den = np.zeros(Z.shape[1]), 0.0
    for c in np.unique(y[m]):
        k = m & (y == c)
        if k.sum() < 5:
            continue
        ww = w[k]
        dc = d[k] - np.average(d[k], weights=ww)
        num += (ww[:, None] * dc[:, None] * (Z[k] - np.average(Z[k], 0, weights=ww))).sum(0)
        den += (ww * dc ** 2).sum()
    o = np.argsort(d[m])
    cw = np.cumsum(w[m][o])
    return num / max(den, 1e-9), float(d[m][o][np.searchsorted(cw, cw[-1] / 2)])


def detrend(Z, d, sl, d0):
    dd = np.where(np.isfinite(d), d - d0, 0.0)
    return Z - dd[:, None] * sl[None]


def local_rms(sf):
    """local seismic RMS of the cells: amplitudes of the near / mid / far lag windows (+-16 ms, cube-std units)"""
    na = len(STACKS) * len(M.LAGS)
    return np.sqrt(np.mean(np.asarray(sf[:, :na], float) ** 2, 1))


def smooth_time(r, win):
    """moving mean along the last axis (2 * win + 1 samples, NaN-aware, shortened at the ends)"""
    v = np.where(np.isfinite(r), r, 0.0)
    n = np.isfinite(r).astype(float)
    k = np.ones(2 * win + 1)
    f = lambda a: np.apply_along_axis(lambda x: np.convolve(x, k, "same"), -1, a)
    return f(v) / np.maximum(f(n), 1e-9)


def signal_weight(r, ab):
    """signal reliability w in [0, 1]: linear ramp of the smoothed local RMS between ab = (a, b)"""
    return np.clip((r - ab[0]) / (ab[1] - ab[0]), 0.0, 1.0)


# Ji-Fi SW conglomerate band (apresentacao_roncador_oficial.pdf p. 42), UTM m
SW_BAND = np.array([(412800, 7565150), (412800, 7566500), (414800, 7567250), (416800, 7567900), (418600, 7568300),
                    (419400, 7567600), (418300, 7566900), (416300, 7566100), (414600, 7565150)], float)


def band_weight(x, y, taper=500.0):
    """1 inside the SW band, linear to 0 at `taper` m outside it"""
    import shapely
    poly = shapely.Polygon(SW_BAND)
    d = shapely.distance(poly, shapely.points(np.asarray(x, float), np.asarray(y, float)))
    return np.clip(1.0 - np.nan_to_num(d, nan=1e9) / taper, 0.0, 1.0)


def band_prior(pz, classes, zb, target):
    """zone proportions with the conglomerate of zone zb raised to `target` (others rescaled) - imposed SW prior"""
    q = pz.copy()
    ci = list(classes).index(2)
    rest = q[zb].sum() - q[zb, ci]
    q[zb] *= (1.0 - target) / max(rest, 1e-9)
    q[zb, ci] = target
    return q


def band_mix(pz, pzb, zone, bw):
    """per-cell prior: pzb blended in with band weight bw (only zones where pzb differs, i.e. the basal zone)"""
    return (1.0 - bw[:, None]) * pz[zone] + bw[:, None] * pzb[zone]


def well_signal(SE, wn, kt, win):
    """smoothed local RMS of the well cells (moving mean along each well's time samples)"""
    r0, out = local_rms(SE), np.full(len(SE), np.nan)
    for w in np.unique(wn):
        ix = np.nonzero(wn == w)[0]
        k = kt[ix] - kt[ix].min()
        a = np.full(k.max() + 1, np.nan)
        a[k] = r0[ix]
        out[ix] = smooth_time(a, win)[k]
    return out


def run(S, F, SE, tag, gassmann_w=0.0, fluid_gammas=(), merge_shaly=False, extra_scores=False, y_train=None,
        return_post=False, fluid_modes=("hgb",), contacts=None, n_real=0, facies_trend=None,
        cong_betas=(), cong_th=None, cong_zone=None, trend_dvar=None, zone_prior=None, zp_betas=(),
        litho_split=False, keep_cong=False, elastic_detrend=False, kde_rho=False, gbc_inv=False, signal_w=None,
        signal_win=10, sw_cong=None, sw_taper=500.0):
    """y_train: training/test labels replacing S.FAC7 (experiment B); return_post: also return the posterior
    marginals (len(S), nc) of every variant and the class list (experiment A); fluid_modes: fluid models tested
    ('hgb' current trees on X, Y, TVDSS, zone -> variant fluid_g*; 'jit' the same averaged over positions shifted
    up to 400 m -> fluidJ_g*; 'idw' smooth kernel interpolation of the wells' HC fraction -> fluidI_g*).
    facies_trend: depth trend per facies removed before the (AI, EI) KDE of the Bayesian member, as the
    per-facies depth trends of the Ji-Fi inversion: 'tvd' linear in TVDss per facies, 'tvdz' per facies and
    zone, 'tbs' linear in the time below the seabed per facies.
    elastic_detrend: compaction trend of (AI, EI30) vs TVDSS removed before every KDE (Bayesian members of production
    and litho split): ONE slope shared by all classes (pooled within-class regression on the training wells of the
    fold, intercepts per class), referred to the training median TVDSS; cells without TVDSS are left unchanged.
    kde_rho: the KDE likelihoods are 3-D (log AI, log EI30, log RHO of the inversion) instead of (AI, EI30).
    signal_w (a, b): Ji-Fi-like fallback to the prior where the seismic is weak. w = ramp of the local seismic RMS
    (smoothed over +-signal_win samples) between a and b; the GBC and context members are mixed with the zone's
    well proportions, w * p + (1 - w) * p_zone, and the KDE likelihood is tempered to L ** (0.5 * w), so w = 0 gives
    the zone proportions (before the Markov chain, fluid and zone prior).
    gbc_inv: the inverted log AI / VpVs / RHO are added to the features of the seismic GBC members (pg and the
    depth-free lithology pgn)."""
    zone, r, tbs = S.ZONE.values, S.R.values.astype(np.float32), S.TBS.values.astype(np.float32)
    # litho_split: lithology (conglomerate / clean sand / shaly / non-reservoir) from members WITHOUT absolute
    # depth (time below seabed) or the zone / lateral trends, then the clean-sand mass split into brine / oil /
    # gas by the production (depth-, fluid- and contact-aware) posterior -> variant *_lf
    trends = {p: Trend(S, p) for p in PROPS}
    T = np.stack([trends[p](zone, r, tbs, S.X.values, S.Y.values) for p in PROPS], 1)
    XG = build_X(SE, zone, r, tbs, T)
    if gbc_inv:
        XG = np.hstack([XG, F.astype(np.float32)])
    CTX = np.hstack([np.eye(NZONE)[zone], r[:, None], tbs[:, None] / 1000.0, T]).astype(np.float32)
    y = S.FAC7.values.copy() if y_train is None else np.asarray(y_train, float).copy()
    if merge_shaly:
        y[y == 7] = 12
    S = S.assign(YL=y)
    ok = np.isfinite(y) & np.isfinite(F).all(1)
    jifi = S.JIFI.values.astype(bool)
    wgt = np.where(jifi, 1.0, DERIVED_WEIGHT)
    wn, sw, kt = S.WELL.values, S.SW.values, S.KT.values
    vpvs_med = float(np.exp(np.nanmedian(F[ok, 1])))
    Zf = np.stack([F[:, 0], ei_log(F, vpvs_med)] + ([F[:, 2]] if kde_rho else []), 1)
    classes = np.unique(y[ok]).astype(int)
    ci = {c: n for n, c in enumerate(classes)}
    nc = len(classes)
    Zraw = Zf.copy()
    dtv = S.TVDSS.values.astype(float)
    if gassmann_w > 0:
        gi, gc, gd = gassmann_aug(S, F, y, keep_cong=keep_cong)
        gi_ok = ok[gi]
        gi, gc, gd = gi[gi_ok], gc[gi_ok], gd[gi_ok]
        Fa = F[gi] + gd
        Za = np.stack([Fa[:, 0], ei_log(Fa, vpvs_med)] + ([Fa[:, 2]] if kde_rho else []), 1)
        Zaraw = Za.copy()
        print(f"  gassmann copies: {np.bincount(gc, minlength=10)[[2, 8, 9]]} (conglomerate, brine, oil)", flush=True)
        gl = np.where(np.isin(gc, (9, 10)), 8, gc)                         # lithology label of the copies
    FX = np.stack([S.X.values / 1000.0, S.Y.values / 1000.0, S.TVDSS.values / 50.0, zone], 1)
    sand_hc = np.isin(y, HC) | ((y == 2) & (sw < 0.5))
    sand = np.isin(y, SAND)
    prefix = {"hgb": "fluid", "jit": "fluidJ", "idw": "fluidI", "oa": "fluidOA", "hoa": "fluidHOA",
              "jhoa": "fluidJHOA", "j2hoa": "fluidJ2HOA", "ihoa": "fluidIHOA"}
    variants = ["ens3_markov"] + [f"{prefix[md]}_g{g}" for md in fluid_modes for g in fluid_gammas]
    variants += [f"{prefix[md]}_g{g}_cb{b}" for md in fluid_modes for g in fluid_gammas for b in cong_betas]
    variants += [f"{prefix[md]}_g{g}_zp{b}" for md in fluid_modes for g in fluid_gammas for b in zp_betas]
    if litho_split:
        variants += [f"{prefix[md]}_g{g}_lf" for md in fluid_modes for g in fluid_gammas]
        variants += [f"{prefix[md]}_g{g}_lf_zp{b}" for md in fluid_modes for g in fluid_gammas for b in zp_betas]
        # *_lfs: only the conglomerate share of the sand comes from the depth-free lithology; sand vs the other
        # classes and the brine / oil / gas split stay as in production
        variants += [f"{prefix[md]}_g{g}_lfs{z}" for md in fluid_modes for g in fluid_gammas
                     for z in [""] + [f"_zp{b}" for b in zp_betas]]
        yl = np.where(np.isin(y, (9, 10)), 8.0, y)                       # clean sand = brine + oil + gas
        lcl = [c for c in classes if c not in (9, 10)]
        XGn = build_X(SE, zone, r, np.zeros_like(tbs), np.zeros_like(T))
        if gbc_inv:
            XGn = np.hstack([XGn, F.astype(np.float32)])
        CTXn = np.hstack([np.eye(NZONE)[zone], r[:, None]]).astype(np.float32)
    preds = {v: np.full(len(S), np.nan) for v in variants}
    posts = {v: np.full((len(S), nc), np.nan) for v in variants} if return_post else None
    reals = {v: np.full((len(S), n_real), np.nan) for v in variants} if n_real else None
    rng = np.random.default_rng(0)
    wsig_all = signal_weight(well_signal(SE, wn, kt, signal_win), signal_w) if signal_w else None
    bw_all = band_weight(S.X.values, S.Y.values, sw_taper) if sw_cong is not None else None
    if bw_all is not None:
        print("  SW band weight > 0 at wells: " + ", ".join(f"{w_} {bw_all[wn == w_].max():.2f}" for w_ in np.unique(wn)
                                                           if bw_all[wn == w_].max() > 0), flush=True)
    if wsig_all is not None:
        m_ = ok & jifi
        print(f"  signal weight at the labelled well cells: mean {np.nanmean(wsig_all[m_]):.2f}, "
              f"share < 0.5 {np.mean(wsig_all[m_] < 0.5):.2f}", flush=True)
    for w in np.unique(wn[ok & jifi]):
        te = ok & jifi & (wn == w)
        if te.sum() < 20:
            continue
        tr = ok & (wn != w)
        order = np.nonzero(te)[0][np.argsort(kt[te])]
        if elastic_detrend:
            sl, d0 = compaction_slope(Zraw, dtv, y, wgt, tr & np.isfinite(Zraw).all(1))
            Zf = detrend(Zraw, dtv, sl, d0)
            if gassmann_w > 0:
                Za = detrend(Zaraw, dtv[gi], sl, d0)
        hgb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                             min_samples_leaf=40, l2_regularization=1.0, random_state=0)
        hgb.fit(CTX[tr], y[tr].astype(int), sample_weight=wgt[tr])
        pc = np.zeros((len(order), nc))
        pc[:, [ci[c] for c in hgb.classes_]] = hgb.predict_proba(CTX[order])
        mg = gbc().fit(XG[tr], y[tr].astype(int), sample_weight=wgt[tr])
        pg = np.zeros((len(order), nc))
        pg[:, [ci[c] for c in mg.classes_]] = mg.predict_proba(XG[order])
        L = np.full((len(order), nc), 1e-12)
        zo = zone[order]
        if facies_trend:
            dvar = (tbs.astype(float) if facies_trend == "tbs" else S.TVDSS.values.astype(float))
            if trend_dvar is not None:              # e.g. time below Ksis (Ji-Fi trend datum)
                dvar = np.asarray(trend_dvar, float)
            dvar = np.where(np.isfinite(dvar), dvar, np.nanmedian(dvar[tr]))
            coef = {}
            for c in classes:
                mc = tr & (y == c) & np.isfinite(Zf).all(1)
                coef[(c, None)] = fit_trend(Zf[mc], dvar[mc], wgt[mc]) if mc.sum() >= 20 else None
                if facies_trend == "tvdz":
                    for zz in np.unique(zone[mc]):
                        mz = mc & (zone == zz)
                        if mz.sum() >= 40:
                            coef[(c, zz)] = fit_trend(Zf[mz], dvar[mz], wgt[mz])

            def resid(idx, c, zz):
                k = coef.get((c, zz)) if facies_trend == "tvdz" else None
                k = k if k is not None else coef[(c, None)]
                if k is None:
                    return Zf[idx]
                return Zf[idx] - (k[0][None] + dvar[idx][:, None] * k[1][None])
        for zz in np.unique(zo):
            ez = zo == zz
            for c in classes:
                m = tr & (zone == zz) & (y == c)
                if m.sum() < 10:
                    m = tr & (y == c)
                pts, ww = Zf[m], wgt[m]
                if facies_trend:
                    pts = resid(np.nonzero(m)[0], c, zz)
                    q = resid(order[ez], c, zz)
                    if len(pts) >= 10:
                        L[ez, ci[c]] = gaussian_kde(pts.T, weights=ww)(q.T) + 1e-12
                    continue
                if gassmann_w > 0:
                    ga = (gc == c) & (wn[gi] != w) & ((zone[gi] == zz) if (tr & (zone == zz) & (y == c)).sum() >= 10 else True)
                    pts = np.vstack([pts, Za[ga]])
                    ww = np.concatenate([ww, gassmann_w * wgt[gi][ga]])
                if len(pts) >= 10:
                    L[ez, ci[c]] = gaussian_kde(pts.T, weights=ww)(Zf[order][ez].T) + 1e-12
        if wsig_all is not None:                  # weak seismic -> zone proportions (Ji-Fi-like prior fallback)
            pz = np.zeros((NZONE, nc))
            for zz in range(NZONE):
                mz = tr & (zone == zz)
                mz = mz if wgt[mz].sum() > 0 else tr
                pz[zz] = [wgt[mz & (y == c)].sum() + 1e-3 for c in classes]
                pz[zz] /= pz[zz].sum()
            wo = np.nan_to_num(wsig_all[order], nan=1.0)[:, None]
            pzo = pz[zone[order]]
            if sw_cong is not None:                # imposed conglomerate prior in the Ji-Fi SW band (basal zone)
                zb_ = list(C.FRAMEWORK).index("RO330sA_b") + 1
                pzo = band_mix(pz, band_prior(pz, classes, zb_, sw_cong), zone[order], bw_all[order])
            pg = wo * pg + (1 - wo) * pzo
            pc = wo * pc + (1 - wo) * pzo
            pb = (L ** (0.5 * wo)) * pc
        else:
            pb = (L ** 0.5) * pc
        pb /= pb.sum(1, keepdims=True)
        pbar = np.array([wgt[tr & (y == c)].sum() for c in classes]) + 1.0
        pbar /= pbar.sum()
        P = np.ones((nc, nc))
        for _, g in S[tr].groupby("WELL"):
            g = g.sort_values("KT")
            f, k = g.YL.values.copy(), g.KT.values
            fin = np.isfinite(f)
            for t in range(1, len(g)):
                if k[t] - k[t - 1] == 1 and fin[t] and fin[t - 1]:
                    P[ci[int(f[t - 1])], ci[int(f[t])]] += 1
        P /= P.sum(1, keepdims=True)
        seg = np.concatenate([[0], np.nonzero(np.diff(kt[order]) != 1)[0] + 1, [len(order)]])

        def markov(e):
            psi = e / pbar
            psi /= psi.sum(1, keepdims=True)
            out = np.zeros_like(psi)
            for a, b in zip(seg[:-1], seg[1:]):
                out[a:b] = forward_backward(psi[a:b], P)
            return out

        def sample(e, v):
            psi = e / pbar
            psi /= psi.sum(1, keepdims=True)
            for a, b in zip(seg[:-1], seg[1:]):
                reals[v][order[a:b]] = classes[ffbs(psi[a:b], P, n_real, rng)].T
        e = (pg + pb + pc) / 3
        if litho_split:
            hn = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                                min_samples_leaf=40, l2_regularization=1.0, random_state=0)
            hn.fit(CTXn[tr], yl[tr].astype(int), sample_weight=wgt[tr])
            pcn = np.zeros((len(order), nc))
            pcn[:, [ci[c] for c in hn.classes_]] = hn.predict_proba(CTXn[order])
            gn = gbc().fit(XGn[tr], yl[tr].astype(int), sample_weight=wgt[tr])
            pgn = np.zeros((len(order), nc))
            pgn[:, [ci[c] for c in gn.classes_]] = gn.predict_proba(XGn[order])
            Ln = np.full((len(order), nc), 1e-12)
            for zz in np.unique(zo):
                ez = zo == zz
                for c in lcl:
                    m = tr & (zone == zz) & (yl == c)
                    if m.sum() < 10:
                        m = tr & (yl == c)
                    pts, ww = Zf[m], wgt[m]
                    if gassmann_w > 0:                    # both fluids in every lithology cloud
                        ga = (gl == c) & (wn[gi] != w) & ((zone[gi] == zz) if (tr & (zone == zz) & (yl == c)).sum() >= 10 else True)
                        pts = np.vstack([pts, Za[ga]])
                        ww = np.concatenate([ww, gassmann_w * wgt[gi][ga]])
                    if len(pts) >= 10:
                        Ln[ez, ci[c]] = gaussian_kde(pts.T, weights=ww)(Zf[order][ez].T) + 1e-12
            pbn = (Ln ** 0.5) * pcn
            pbn[:, [ci[c] for c in classes if c in (9, 10)]] = 0.0
            pbn /= pbn.sum(1, keepdims=True)
            eL = (pgn + pbn + pcn) / 3                                    # columns 9, 10 empty, 8 = clean sand
        cfac = np.ones(len(order))
        if cong_betas:
            from sklearn.linear_model import LogisticRegression
            mz = tr & (zone == cong_zone) & np.isfinite(cong_th)
            lr = LogisticRegression(C=1.0).fit(cong_th[mz][:, None] / 50.0, (y[mz] == 2).astype(int), sample_weight=wgt[mz])
            pm = float(np.average(y[mz] == 2, weights=wgt[mz]))
            bz = (zone[order] == cong_zone) & np.isfinite(cong_th[order])
            if bz.any():
                cfac[bz] = np.clip(lr.predict_proba(cong_th[order][bz][:, None] / 50.0)[:, 1] / max(pm, 1e-6), 0.05, 20.0)
        po = markov(e)
        preds["ens3_markov"][order] = classes[po.argmax(1)]
        if n_real:
            sample(e, "ens3_markov")
        if return_post:
            posts["ens3_markov"][order] = po
        if fluid_gammas:
            ms = tr & sand & np.isfinite(FX).all(1)
            fm = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                                min_samples_leaf=20, l2_regularization=1.0, random_state=0,
                                                categorical_features=[3])
            fm.fit(FX[ms], sand_hc[ms].astype(int), sample_weight=wgt[ms])
            fxo = FX[order]
            okf = np.isfinite(fxo).all(1)
            q = np.average(sand_hc[ms], weights=wgt[ms])
            pfs = {}
            for md in fluid_modes:
                pf = np.full(len(order), np.nan)
                if md == "hgb":
                    pf[okf] = fm.predict_proba(fxo[okf])[:, 1]
                elif md == "jit":
                    acc = np.zeros(okf.sum())
                    for ox, oy in JITTER_KM:
                        xx = fxo[okf].copy()
                        xx[:, 0] += ox
                        xx[:, 1] += oy
                        acc += fm.predict_proba(xx)[:, 1]
                    pf[okf] = acc / len(JITTER_KM)
                elif md == "idw":
                    pf[okf] = fluid_idw(FX[ms], sand_hc[ms], wgt[ms], fxo[okf], q)
                elif md in ("oa", "hoa", "jhoa", "j2hoa", "ihoa"):
                    # O/A contact model where training contacts are near; elsewhere the tree model.
                    # 'oa': contact replaces the trees; 'hoa': logit average of contact and trees;
                    # 'jhoa' / 'j2hoa' / 'ihoa': the same with a smooth lateral fluid model instead of the bare trees
                    # (trees averaged over positions shifted up to 0.4 / 1.0 km, or kernel interpolation of the wells)
                    if md in ("jhoa", "j2hoa"):
                        sc = 1.0 if md == "jhoa" else 2.5
                        ph = np.mean([fm.predict_proba(fxo[okf] + np.array([ox * sc, oy * sc, 0, 0]))[:, 1]
                                      for ox, oy in JITTER_KM], 0)
                    elif md == "ihoa":
                        ph = fluid_idw(FX[ms], sand_hc[ms], wgt[ms], fxo[okf], q)
                    else:
                        ph = fm.predict_proba(fxo[okf])[:, 1]
                    pc_, ks = fluid_contact(contacts, w, fxo[okf])
                    near = ks >= OA_MIN_W
                    if md == "oa":
                        pf[okf] = np.where(near, pc_, ph)
                    else:
                        lg = lambda p: np.log(np.clip(p, 0.02, 0.98) / (1 - np.clip(p, 0.02, 0.98)))
                        pf[okf] = np.where(near, 1 / (1 + np.exp(-0.5 * (lg(pc_) + lg(ph)))), ph)
                pfs[md] = np.clip(np.nan_to_num(pf, nan=q), 0.02, 0.98)
            hcm = np.isin(classes, HC)
            brm = classes == 8
            for md, pf in pfs.items():
                for g_ in fluid_gammas:
                    # only the brine/HC split changes: their total mass (sand vs other classes) is kept
                    e2 = e.copy()
                    fl = hcm | brm
                    tot = e2[:, fl].sum(1, keepdims=True)
                    e2[:, hcm] *= ((pf / q) ** g_)[:, None]
                    e2[:, brm] *= (((1 - pf) / (1 - q)) ** g_)[:, None]
                    e2[:, fl] *= tot / e2[:, fl].sum(1, keepdims=True).clip(1e-12)
                    po = markov(e2)
                    v = f"{prefix[md]}_g{g_}"
                    preds[v][order] = classes[po.argmax(1)]
                    if n_real:
                        sample(e2, v)
                    if return_post:
                        posts[v][order] = po
                    if litho_split:
                        sh = e2[:, fl] / e2[:, fl].sum(1, keepdims=True).clip(1e-12)
                        e4 = eL.copy()
                        e4[:, fl] = eL[:, [ci[8]]] * sh
                        e4 /= e4.sum(1, keepdims=True)
                        po = markov(e4)
                        v = f"{prefix[md]}_g{g_}_lf"
                        preds[v][order] = classes[po.argmax(1)]
                        if return_post:
                            posts[v][order] = po
                        sdc = [ci[c] for c in SAND if c in ci]
                        tot_s = e2[:, sdc].sum(1)
                        cs = eL[:, ci[2]] / (eL[:, ci[2]] + eL[:, ci[8]]).clip(1e-12)
                        e6 = e2.copy()
                        e6[:, ci[2]] = tot_s * cs
                        e6[:, fl] = (tot_s * (1 - cs))[:, None] * sh
                        e6 /= e6.sum(1, keepdims=True)
                        for b_ in [None] + list(zp_betas):
                            e7 = e6.copy()
                            if b_ is not None:
                                for zz, tgt in zone_prior.items():
                                    mz_ = zone[order] == zz
                                    if not mz_.any():
                                        continue
                                    ptr = np.array([wgt[tr & (zone == zz) & (y == c)].sum() for c in classes]) + 1e-3
                                    ptr /= ptr.sum()
                                    tv = np.array([max(tgt.get(int(c), 0.0), 0.01) for c in classes])
                                    tv /= tv.sum()
                                    e7[mz_] *= (tv / ptr)[None] ** b_
                                e7 /= e7.sum(1, keepdims=True)
                            po = markov(e7)
                            v = f"{prefix[md]}_g{g_}_lfs" + ("" if b_ is None else f"_zp{b_}")
                            preds[v][order] = classes[po.argmax(1)]
                            if return_post:
                                posts[v][order] = po
                        for b_ in zp_betas:                           # + the RO200 zone prior (production)
                            e5 = e4.copy()
                            for zz, tgt in zone_prior.items():
                                mz_ = zone[order] == zz
                                if not mz_.any():
                                    continue
                                ptr = np.array([wgt[tr & (zone == zz) & (y == c)].sum() for c in classes]) + 1e-3
                                ptr /= ptr.sum()
                                tv = np.array([max(tgt.get(int(c), 0.0), 0.01) for c in classes])
                                tv /= tv.sum()
                                e5[mz_] *= (tv / ptr)[None] ** b_
                            e5 /= e5.sum(1, keepdims=True)
                            po = markov(e5)
                            v = f"{prefix[md]}_g{g_}_lf_zp{b_}"
                            preds[v][order] = classes[po.argmax(1)]
                            if return_post:
                                posts[v][order] = po
                    for b_ in zp_betas:
                        # fixed facies proportions per zone (Ji-Fi style): evidence x (target / training
                        # proportion of the zone) ** beta in the cells of that zone
                        e3 = e2.copy()
                        for zz, tgt in zone_prior.items():
                            mz_ = zone[order] == zz
                            if not mz_.any():
                                continue
                            ptr = np.array([wgt[tr & (zone == zz) & (y == c)].sum() for c in classes]) + 1e-3
                            ptr /= ptr.sum()
                            tv = np.array([max(tgt.get(int(c), 0.0), 0.01) for c in classes])
                            tv /= tv.sum()
                            e3[mz_] *= (tv / ptr)[None] ** b_
                        e3 /= e3.sum(1, keepdims=True)
                        po = markov(e3)
                        v = f"{prefix[md]}_g{g_}_zp{b_}"
                        preds[v][order] = classes[po.argmax(1)]
                        if return_post:
                            posts[v][order] = po
                    for b_ in cong_betas:
                        # conglomerate prior in the basal zone: (p(cong | zone thickness) / mean p) ** beta,
                        # p calibrated on the training wells only (logistic in thickness)
                        e3 = e2.copy()
                        e3[:, ci[2]] *= cfac ** b_
                        e3 /= e3.sum(1, keepdims=True)
                        po = markov(e3)
                        v = f"{prefix[md]}_g{g_}_cb{b_}"
                        preds[v][order] = classes[po.argmax(1)]
                        if return_post:
                            posts[v][order] = po
        print(f"  {w} done", flush=True)

    res = {}
    for v, pred in preds.items():
        m = np.isfinite(pred)
        p4, y4 = C.facies7_to_4(pred[m], sw[m]), C.facies7_to_4(y[m], sw[m])
        rec = {int(c): round(float((p4[y4 == c] == c).mean()), 3) for c in np.unique(y4)}
        d = dict(acc4=round(float((p4 == y4).mean()), 4), bal4=round(float(np.mean(list(rec.values()))), 4), recall4=rec)
        perwell = pd.Series(p4 == y4).groupby(wn[m]).mean()
        d["well_median"] = round(float(perwell.median()), 3)
        d["wells"] = {k: round(float(x), 3) for k, x in perwell.items()}
        d["confusion"] = confusion4(p4, y4)
        # FAC7 (Ji-Fi template codes) scores of the same predictions
        p7, y7 = pred[m].astype(int), y[m].astype(int)
        cl7 = sorted(C.FACIES7)
        rec7 = {int(c): round(float((p7[y7 == c] == c).mean()), 3) for c in cl7 if (y7 == c).any()}
        d["acc7"], d["bal7"], d["recall7"] = (round(float((p7 == y7).mean()), 4),
                                              round(float(np.mean(list(rec7.values()))), 4), rec7)
        pw7 = pd.Series(p7 == y7).groupby(wn[m]).mean()
        d["well_median7"], d["wells7"] = round(float(pw7.median()), 3), {k: round(float(x), 3) for k, x in pw7.items()}
        ok7 = np.isin(p7, cl7) & np.isin(y7, cl7)
        iy, ip = np.searchsorted(cl7, y7[ok7]), np.searchsorted(cl7, p7[ok7])
        d["confusion7"] = {"classes": cl7, "counts": np.bincount(iy * len(cl7) + ip, minlength=len(cl7) ** 2)
                           .reshape(len(cl7), len(cl7)).tolist()}
        print(f"{'':34s} FAC7 {d['acc7']:.3f} bal {d['bal7']:.3f} well-median {d['well_median7']:.3f} recall {rec7}", flush=True)
        thin, yy4 = thin_sand_mask(S, y)
        mm = np.nonzero(m)[0]
        th, sd = thin[mm] & (y4 >= 1), (y4 >= 1)
        d["thin_sand_cells"] = int(th.sum())
        d["thin_as_sand"] = round(float((p4[th] >= 1).mean()), 3) if th.any() else None
        d["thick_as_sand"] = round(float((p4[sd & ~thin[mm]] >= 1).mean()), 3)
        print(f"{'':34s} areia fina (<= 2 células, n={int(th.sum())}) prevista como areia {d['thin_as_sand']}; "
              f"areia espessa {d['thick_as_sand']}", flush=True)
        if extra_scores:
            # 3 classes (shaly -> non-reservoir)
            p3, y3 = np.where(p4 == 1, 0, p4), np.where(y4 == 1, 0, y4)
            r3 = {int(c): round(float((p3[y3 == c] == c).mean()), 3) for c in np.unique(y3)}
            d["acc3"], d["bal3"], d["recall3"] = round(float((p3 == y3).mean()), 4), round(float(np.mean(list(r3.values()))), 4), r3
            # seismic scale: 3-cell mode filter along each well column (truth and prediction)
            ps, ys = p3.copy(), y3.copy()
            idx = np.nonzero(m)[0]
            for wl in np.unique(wn[idx]):
                o = np.nonzero(wn[idx] == wl)[0]
                o = o[np.argsort(kt[idx][o])]
                for arr in (ps, ys):
                    a0 = arr[o].astype(int)
                    nb = np.stack([np.r_[a0[:1], a0[:-1]], a0, np.r_[a0[1:], a0[-1:]]], 1)
                    arr[o] = np.array([np.bincount(row, minlength=4).argmax() if len(set(row)) < 3 else row[1] for row in nb])
            rs = {int(c): round(float((ps[ys == c] == c).mean()), 3) for c in np.unique(ys)}
            d["acc3_seis"], d["bal3_seis"], d["recall3_seis"] = round(float((ps == ys).mean()), 4), round(float(np.mean(list(rs.values()))), 4), rs
        res[f"{tag}|{v}"] = d
        print(f"{tag+'|'+v:34s} FAC4 {d['acc4']:.3f} bal {d['bal4']:.3f} well-median {d['well_median']:.3f} recall {rec}"
              + (f"  | 3cl {d['acc3']:.3f}/{d['bal3']:.3f} seis {d['acc3_seis']:.3f}/{d['bal3_seis']:.3f}" if extra_scores else ""),
              flush=True)
        if n_real:
            p4m = C.facies7_to_4(pred[m], sw[m])
            d["prop_argmax"] = [round(float(x), 3) for x in np.bincount(p4m, minlength=4)[:4] / len(p4m)]
            res[f"{tag}|{v}|real{n_real}"] = score_realizations(reals[v], y, sw, wn, kt, f"{tag}|{v}|real{n_real}")
            res[f"{tag}|{v}|argmax"] = score_realizations(pred[:, None], y, sw, wn, kt, f"{tag}|{v}|argmax")
    if return_post:
        return res, preds, posts, classes
    return res


# ---------------------------------------------------------------------------------------------
# A. decision recalibration / B. seismic-scale (net-to-gross) labels
# ---------------------------------------------------------------------------------------------
def confusion4(p4, y4):
    """4x4 counts, rows = true FAC4 class, columns = predicted."""
    p4, y4 = np.asarray(p4, int), np.asarray(y4, int)
    ok = (p4 >= 0) & (y4 >= 0)
    return np.bincount(y4[ok] * 4 + p4[ok], minlength=16).reshape(4, 4).tolist()


def score4(p4, y4, wn):
    rec = {int(c): round(float((p4[y4 == c] == c).mean()), 3) for c in np.unique(y4)}
    pw = pd.Series(p4 == y4).groupby(wn).mean()
    return dict(acc4=round(float((p4 == y4).mean()), 4), bal4=round(float(np.mean(list(rec.values()))), 4),
                recall4=rec, well_median=round(float(pw.median()), 3), wells={k: round(float(x), 3) for k, x in pw.items()},
                confusion=confusion4(p4, y4))


def post_to4(post, classes, sw):
    """Ji-Fi posterior (n, nc) -> FAC4 probabilities (n, 4); conglomeratic sand by Sw."""
    out = np.zeros((len(post), 4))
    for n, c in enumerate(classes):
        if c == 2:
            br = sw >= 0.5
            out[:, 2] += np.where(br, post[:, n], 0)
            out[:, 3] += np.where(br, 0, post[:, n])
        else:
            out[:, int(C.facies7_to_4(np.array([c]))[0])] += post[:, n]
    return out


def tune_weights(p4, y4, base_acc=None, max_drop=None):
    """Class weights w (w0 = 1) maximising the balanced accuracy of argmax(w * p4); optional constraint
    acc4 >= base_acc - max_drop. Coordinate search on a log grid."""
    grid = np.exp(np.linspace(-1.5, 3.5, 26))
    w = np.ones(4)

    def obj(wt):
        p = (p4 * wt).argmax(1)
        rec = [(p[y4 == c] == c).mean() for c in range(4) if (y4 == c).any()]
        acc = (p == y4).mean()
        if max_drop is not None and acc < base_acc - max_drop:
            return -1.0 + acc * 1e-3
        return float(np.mean(rec))
    best = obj(w)
    for _ in range(4):
        for k in (1, 2, 3):
            for g in grid:
                wt = w.copy()
                wt[k] = g
                v = obj(wt)
                if v > best + 1e-6:
                    best, w = v, wt
    return w


def recalibration(post, classes, y, sw, wn, tag):
    """Experiment A: nested leave-one-well-out - the weights applied to a well are tuned on the LOWO
    posteriors of the other wells only."""
    m = np.isfinite(post).all(1) & np.isfinite(y)
    p4 = post_to4(post[m], classes, sw[m])
    y4 = C.facies7_to_4(y[m], sw[m]).astype(int)
    wm = wn[m]
    base = score4(p4.argmax(1), y4, wm)
    res = {f"{tag}|recal_none": base}
    print(f"{tag+'|recal_none':34s} FAC4 {base['acc4']:.3f} bal {base['bal4']:.3f} recall {base['recall4']}", flush=True)
    for name, drop in (("recal_bal", None), ("recal_bal_drop2", 0.02), ("recal_bal_drop5", 0.05)):
        pred = np.zeros(len(y4), int)
        ws = []
        for w in np.unique(wm):
            te = wm == w
            tr = ~te
            acc_tr = (p4[tr].argmax(1) == y4[tr]).mean()
            wt = tune_weights(p4[tr], y4[tr], acc_tr, drop)
            ws.append(wt)
            pred[te] = (p4[te] * wt).argmax(1)
        d = score4(pred, y4, wm)
        d["weights_median"] = np.median(ws, 0).round(3).tolist()
        d["weights_all_wells"] = tune_weights(p4, y4, base["acc4"], drop).round(3).tolist()
        res[f"{tag}|{name}"] = d
        print(f"{tag+'|'+name:34s} FAC4 {d['acc4']:.3f} bal {d['bal4']:.3f} recall {d['recall4']} "
              f"weights {d['weights_all_wells']}", flush=True)
    return res


def ntg_labels(S, lo=0.3, hi=0.7):
    """Experiment B: seismic-scale labels from the sand fraction of the log samples in each cell.
    ntg = (clean sand samples + 0.5 * shaly sand samples) / samples; lo <= ntg <= hi -> 7 (heterolithic),
    ntg > hi -> the most frequent clean-sand code, ntg < lo -> the most frequent non-reservoir code (12 if none)."""
    ax = np.load(C.WORK / "axes.npy", allow_pickle=True).item()
    ts = ax["t"]
    w = pd.read_parquet(C.WORK / "wells.parquet", columns=["WELL", "TWT", "FAC7"])
    w = w[w.FAC7.notna()]
    w["K"] = np.rint((w.TWT.values - ts[0]) / C.DT).astype(int)
    f = w.FAC7.values.astype(int)
    w["SAND"] = np.isin(f, SAND).astype(float) + 0.5 * (f == 7)
    g = w.groupby(["WELL", "K"])
    ntg = g.SAND.mean()

    def mode_of(codes):
        return g.FAC7.agg(lambda s: s[s.isin(codes)].mode().iloc[0] if s.isin(codes).any() else np.nan)
    msand, mnon = mode_of(list(SAND)), mode_of([12, 13])
    key = pd.MultiIndex.from_arrays([S.WELL.values, S.K.values])
    nt_, ms_, mn_ = (x.reindex(key).values for x in (ntg, msand, mnon))
    y = S.FAC7.values.astype(float).copy()
    lab = np.isfinite(y) & np.isfinite(nt_)
    het = lab & (nt_ >= lo) & (nt_ <= hi)
    clean = lab & (nt_ > hi) & np.isfinite(ms_)
    non = lab & (nt_ < lo)
    y2 = y.copy()
    y2[het] = 7
    y2[clean] = ms_[clean]
    y2[non] = np.where(np.isfinite(mn_[non]), mn_[non], 12)
    chg = lab & (y2 != y)
    print(f"  NTG labels [{lo}, {hi}]: {lab.sum()} cells, heterolithic {het.sum()} (was shaly {int((y[lab] == 7).sum())}), "
          f"changed {chg.sum()} ({chg.sum() / max(lab.sum(), 1):.1%})", flush=True)
    return y2


def main():
    args = set(sys.argv[1:])
    res = json.loads(OUT.read_text()) if OUT.exists() else {}

    def save(r):
        res.update(r)
        OUT.write_text(json.dumps(res, indent=2))
    S, F, SE = load()
    print(f"{len(S)} cells, {S.FAC7.notna().sum()} labelled", flush=True)
    if "q2012" in args:
        # lithology attributes from the QMarine2012 stacks (wider band), fluid information from 2005 (inversion,
        # Bayesian member, fluid model). Variants: 2012 stacks replace the 2005 ones in the seismic member and
        # the trends; both stack sets concatenated.
        import os
        from pathlib import Path
        d12 =Path(os.environ.get("FACIESGAN_SEIS2012_DIR", r"E:\Roncador_FaciesGAN_petrelgrid\exp_q2012"))
        S2, F2, SE12 = load(seis_dir=d12)
        assert len(S2) == len(S) and (S2.WELL.values == S.WELL.values).all() and (S2.KT.values == S.KT.values).all()
        kw = dict(fluid_gammas=(3.0,))
        if os.environ.get("FACIESGAN_OA_WELLS"):           # also the O/A contact fluid model (hoa)
            keep = os.environ["FACIESGAN_OA_WELLS"].split(",")
            kw.update(fluid_modes=("hgb", "hoa"), contacts={w: v for w, v in oa_contacts().items() if w in keep})
        save(run(S, F, SE12, "q2012_seis", **kw))
        save(run(S, F, np.hstack([SE, SE12]), "q2005+2012_seis", **kw))
        return
    if "real" in args:                         # 5. realizations (FFBS) instead of the most probable class
        save(run(S, F, SE, "real", fluid_gammas=(3.0,), n_real=30))
        return
    if "thin" in args:                         # thin-sand detection: seismic attributes and 2012 stacks
        import os
        from pathlib import Path
        from faciesgan_export.s11_facies_ensemble import OA_WELLS
        kw = dict(fluid_gammas=(3.0,), fluid_modes=("hoa",), contacts=oa_contacts(OA_WELLS))
        S1, F1, SE1, SA = load(attrs=True)
        save(run(S1, F1, SE1, "thin_base", **kw))
        save(run(S1, F1, np.hstack([SE1, SA]), "thin_attrs", **kw))
        d12 = Path(os.environ.get("FACIESGAN_SEIS2012_DIR", r"E:\Roncador_FaciesGAN_petrelgrid\exp_q2012"))
        if (d12 / "seis_near.npy").exists():
            S2, F2, SE12, SA12 = load(seis_dir=d12, attrs=True)
            save(run(S1, F1, np.hstack([SE1, SE12]), "thin_2005+2012", **kw))
            save(run(S1, F1, np.hstack([SE1, SA, SE12, SA12]), "thin_2005+2012+attrs", **kw))
        return
    if "ftrend" in args:                       # per-facies depth trends in the Bayesian member (Ji-Fi style)
        from faciesgan_export.s11_facies_ensemble import OA_WELLS
        ct = oa_contacts(OA_WELLS)
        kw = dict(fluid_gammas=(3.0,), fluid_modes=("hgb", "hoa"), contacts=ct)
        save(run(S, F, SE, "ftrend_none", **kw))
        for ft in ("tvd", "tvdz", "tbs"):
            save(run(S, F, SE, f"ftrend_{ft}", facies_trend=ft, **kw))
        return
    if "s11cfg" in args:                       # current s11 configuration only (e.g. on an experimental WORK)
        save(run(S, F, SE, "s11cfg", fluid_gammas=(3.0,)))
        return
    if "contacts" in args:
        from faciesgan_export.s11_facies_ensemble import OA_WELLS
        ct = oa_contacts(OA_WELLS)                           # s11 default wells, FACIESGAN_OA_WELLS overrides
        print(f"O/A contacts: {len(ct)} wells " + ", ".join(f"{w} {v[2]:.0f}" for w, v in ct.items()), flush=True)
        save(run(S, F, SE, "contacts", fluid_gammas=(3.0,), fluid_modes=("hgb", "oa", "hoa"), contacts=ct))
        return
    if "recal" in args or "ntg" in args:
        # current s11 configuration (fluid gamma 3) with posteriors
        sw, wn = S.SW.values, S.WELL.values
        y0 = S.FAC7.values.astype(float)
        # also the smooth fluid models (straight-edge artefact of the tree model): variants fluidJ_g3.0, fluidI_g3.0
        r0, pr0, po0, cl0 = run(S, F, SE, "s11cfg", fluid_gammas=(3.0,), return_post=True,
                                fluid_modes=("hgb", "jit", "idw"))
        save(r0)
        v = "fluid_g3.0"
        if "recal" in args:
            save(recalibration(po0[v], cl0, y0, sw, wn, "A"))
        if "ntg" in args:
            for lo, hi in ((0.3, 0.7), (0.2, 0.8)):
                tag = f"B_ntg{lo}-{hi}"
                y2 = ntg_labels(S, lo, hi)
                m = np.isfinite(pr0[v]) & np.isfinite(y2)
                d = score4(C.facies7_to_4(pr0[v][m], sw[m]), C.facies7_to_4(y2[m], sw[m]), wn[m])
                save({f"{tag}|current_model_vs_new_labels": d})
                print(f"{tag+'|current vs new labels':34s} FAC4 {d['acc4']:.3f} bal {d['bal4']:.3f} recall {d['recall4']}",
                      flush=True)
                r2, pr2, po2, cl2 = run(S, F, SE, tag, fluid_gammas=(3.0,), y_train=y2, return_post=True)
                save(r2)                                  # trained and scored on the new labels
                m = np.isfinite(pr2[v]) & np.isfinite(y0)
                d = score4(C.facies7_to_4(pr2[v][m], sw[m]), C.facies7_to_4(y0[m], sw[m]), wn[m])
                save({f"{tag}|vs_original_labels": d})
                print(f"{tag+'|vs original labels':34s} FAC4 {d['acc4']:.3f} bal {d['bal4']:.3f} recall {d['recall4']}",
                      flush=True)
                save(recalibration(po2[v], cl2, y2, sw, wn, f"{tag}+A"))
        return
    save(run(S, F, SE, "base", fluid_gammas=(0.5, 1.0, 2.0) if "fluid" in args else (),
             extra_scores="metrics" in args))
    if "gassmann" in args:
        for gw in (0.5, 1.0):
            save(run(S, F, SE, f"gassmann_w{gw}", gassmann_w=gw))
    if "metrics" in args:
        save(run(S, F, SE, "merge_shaly", merge_shaly=True, extra_scores=True))
    if "ties" in args:
        df = new_ties()
        td = ties_dict(df)
        after = np.where(df.accepted, df.corr_best, df.corr_cur)
        print(f"ties: {len(td)} of {len(df)} wells re-tied; median corr {df.corr_cur.median():.3f} -> "
              f"{np.median(after):.3f}", flush=True)
        S2, F2, SE2 = load(td)
        save(run(S2, F2, SE2, "ties_v2"))


if __name__ == "__main__":
    main()
