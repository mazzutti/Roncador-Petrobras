"""Step 11 - final facies cube: 3-member ensemble + vertical Markov chain (replaces the s03 facies).

Chosen in the blind-well tests (s10c/s10d/s10e/s10f): FAC4 76.0 %, balanced 54.3 % (s03 classifier
76.8 % / 48.8 %; brine sand recall 46 % vs 26 %, oil/gas sand 88 % vs 83 %).
Members, trained on all wells (derived labels at DERIVED_WEIGHT):
    pg  s03 seismic facies classifier (same features)
    pb  Bayesian: p(AI, EI30 | facies, zone)^0.5 * pc   (inverted AI, EI30 from s10; KDE tabulated)
    pc  context prior p(facies | zone, relative position, time below seabed, property trends)
e = (pg + pb + pc) / 3; Markov chain along each trace (time increasing downwards): local evidence
e / p(facies), transition matrix counted on consecutive well cells; posterior marginals by
forward-backward. Post-processing as s03: rule from VSH/PHI/SW in zones without well facies, water
column, hard well facies at the well cells, non-reservoir outside config.RESERVOIR_INTERVAL.
Run after s03 (needs time_VSH/PHI/SW) and s10; then s04, s07, s08.
Outputs (WORK): time_FAC7.npy, time_FAC4.npy (s03 versions kept as *_gbc.npy),
                time_FACP.npy uint8 (nil, nxl, nt, nclass) posterior x 255, facp_classes.npy
"""

from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from sklearn.ensemble import HistGradientBoostingClassifier

from faciesgan_export import config as C
from faciesgan_export import readers as R
from faciesgan_export.s03_model import (DERIVED_WEIGHT, NZONE, PROPS, STACKS, Trend, build_X, force_nonreservoir,
                                        gbc, seismic_features, upscale_wells, zone_coords_cube)
from faciesgan_export.s10c_bayes_facies import ei_log

ALPHA = 0.5
KDE_GRID = 160
FLUID_GAMMA = 3.0            # s12 test: brine recall 46 -> 54 %, FAC4 76.0 -> 76.5 %, balanced 54.3 -> 55.8 %
SAND = (2, 8, 9, 10)
HC = (9, 10)
# O/A contacts (marcadores/bloco_alto.csv) combined with the tree fluid model (logit mean) where a contact
# well is within ~OA_L_KM. Only contacts observed in the logs (sand above and below); RO_047, RO_64D and
# RO_78DA have no sand below their O/A pick. s12 test 25/11/2026 (with RO330sA_t/_b in the framework):
# FAC4 77.5 -> 77.6 %, balanced 59.4 -> 60.0 %, brine recall 62 -> 64 %. FACIESGAN_OA_WELLS overrides, "" = off.
import os as _os
OA_WELLS = tuple(w for w in _os.environ.get("FACIESGAN_OA_WELLS",
                                           "RO_020,RO_023,RO_030,RO_033,RO_06A,RO_090D").split(",") if w)
OA_L_KM, OA_H_M, OA_MIN_W = 1.5, 15.0, 0.2
# Fixed facies proportions per zone (Ji-Fi parametrisation, CENPES 2018 p. 38, Zone_2 Ksis -> RO300_t, mean of the
# gas and oil legs; brine / conglomerate / LNR 0 -> floor 0.01): evidence x (target / well proportion of the
# zone) ** ZONE_PRIOR_BETA before the Markov chain. s12 test 02/12/2026 (scripts/lowo_jifi_insights.py): RO200
# HC recall 0 -> 0.39, predicted sand 0 -> 3 % (wells 4 %), FAC4 77.2 -> 76.9 %. FACIESGAN_ZONE_PRIOR_BETA=0 = off.
ZONE_PRIOR = {"Ksis": {13: 0.755, 7: 0.12, 9: 0.073, 10: 0.05}}       # keyed by the zone's top horizon
ZONE_PRIOR_BETA = float(_os.environ.get("FACIESGAN_ZONE_PRIOR_BETA", "0.5"))
# lithology / fluid split (test, off by default): lithology (conglomerate / clean sand / shaly / non-reservoir)
# from members WITHOUT absolute depth or zone / lateral trends; the clean-sand mass split into brine / oil / gas
# by the depth-, fluid- and contact-aware posterior (see scripts/lowo_litho_split.py)
# FACIESGAN_LITHO_SPLIT: 0 off, 1 / full = all lithology classes, sand = only the conglomerate share of the sand
LITHO_MODE = {"1": "full", "full": "full", "sand": "sand"}.get(_os.environ.get("FACIESGAN_LITHO_SPLIT", "0"))
LITHO_SPLIT = LITHO_MODE is not None
# FACIESGAN_GASSMANN_CONG: weight of the Gassmann fluid-substituted copies of the training sands in the elastic KDE
# (0 off). The copies of the conglomerate stay conglomerate (the wells have almost only oil-bearing conglomerate)
GASSMANN_CONG = float(_os.environ.get("FACIESGAN_GASSMANN_CONG", "0"))
PREVIEW_DIR = _os.environ.get("FACIESGAN_PREVIEW_DIR", "preview_lf")
# FACIESGAN_FLUID_SMOOTH: lateral fluid model before the O/A contacts. "" bare trees (production); jit / jit2: trees
# averaged over 9 positions shifted up to 0.4 / 1.0 km; idw: kernel interpolation of the wells (s12 fluid_idw)
FLUID_SMOOTH = _os.environ.get("FACIESGAN_FLUID_SMOOTH", "")
# FACIESGAN_ELASTIC_DETREND=1: compaction trend of (AI, EI30) vs TVDSS (one slope shared by all classes, s12
# compaction_slope) removed from the wells and the cube before the KDE members
ELASTIC_DETREND = _os.environ.get("FACIESGAN_ELASTIC_DETREND", "0") == "1"
# FACIESGAN_KDE_RHO=1: 3-D KDE likelihood (log AI, log EI30, log RHO of the inversion) on a KDE_GRID3^3 table
# FACIESGAN_GBC_INV (default 1 since 03/12/2026, LOWO FAC4 0.769 -> 0.774, scripts/lowo_inv_density.py): inverted
# log AI / VpVs / RHO added to the features of the seismic GBC members (s12 gbc_inv); 0 = previous production
KDE_RHO = _os.environ.get("FACIESGAN_KDE_RHO", "0") == "1"
GBC_INV = _os.environ.get("FACIESGAN_GBC_INV", "1") == "1"
KDE_GRID3 = 48
KDE_ND, KDE_NG = (3, KDE_GRID3) if KDE_RHO else (2, KDE_GRID)
# FACIESGAN_FACIES_TREND=tvd (test, off by default): one linear trend of (log AI, log EI30) vs TVDSS PER FACIES
# (Ji-Fi style, CENPES 2018 p. 31; s12 facies_trend="tvd") removed before that facies' KDE, so each class is
# evaluated at the depth-corrected point of its own trend (scripts/lowo_facies_trend.py); =twt: the same vs the
# two-way time of the cell (the Ji-Fi trends are in TWT)
FACIES_TREND_MODE = _os.environ.get("FACIESGAN_FACIES_TREND", "")
# FACIESGAN_SIGNAL_W="a,b" (default 0.20,0.45 since 04/12/2026, "0" = off; scripts/lowo_signal_prior.py): Ji-Fi-like fallback to the prior where the seismic is weak (s12
# signal_w): w = ramp of the local seismic RMS smoothed over +-FACIESGAN_SIGNAL_WIN samples; GBC and context members
# mixed with the zone's well proportions, KDE tempered to L ** (ALPHA * w); w is saved in the previews
_sw = _os.environ.get("FACIESGAN_SIGNAL_W", "0.20,0.45")
SIGNAL_W = tuple(float(v) for v in _sw.split(",")) if _sw not in ("", "0") else None
SIGNAL_WIN = int(_os.environ.get("FACIESGAN_SIGNAL_WIN", "10"))
# FACIESGAN_SW_CONG=<fraction> (default 0.50 since 04/12/2026, "0" = off; needs SIGNAL_W; scripts/lowo_sw_cong.py):
# imposed prior - the basal-zone conglomerate proportion is raised
# to <fraction> inside the Ji-Fi SW band (p. 42; linear taper over FACIESGAN_SW_TAPER m outside it); it enters only
# through the weak-seismic fallback (1 - w), so cells with good signal (the wells) keep their seismic answer
_sc = _os.environ.get("FACIESGAN_SW_CONG", "0.50")
SW_CONG = float(_sc) if _sc not in ("", "0") and SIGNAL_W else None
SW_TAPER = float(_os.environ.get("FACIESGAN_SW_TAPER", "500"))
FACIES_TREND = FACIES_TREND_MODE in ("tvd", "twt")


def _kde_index(Z, lo, hi):
    """table indices (one array per dimension) of the points Z (n, KDE_ND), clipped to the table"""
    return tuple(np.nan_to_num(np.clip(np.rint((Z[:, d] - lo[d]) / (hi[d] - lo[d]) * (KDE_NG - 1)), 0, KDE_NG - 1))
                 .astype(int) for d in range(KDE_ND))


def zone_prior_factors(zone, y, wgt, okf, classes):
    """{zone index: (nc,) evidence factor} from ZONE_PRIOR and the weighted well proportions of each zone."""
    out = {}
    if ZONE_PRIOR_BETA <= 0:
        return out
    for top, tgt in ZONE_PRIOR.items():
        if top not in C.FRAMEWORK:
            continue
        zz = C.FRAMEWORK.index(top) + 1
        ptr = np.array([wgt[okf & (zone == zz) & (y == c)].sum() for c in classes]) + 1e-3
        ptr /= ptr.sum()
        tv = np.array([max(tgt.get(int(c), 0.0), 0.01) for c in classes])
        tv /= tv.sum()
        out[zz] = (tv / ptr) ** ZONE_PRIOR_BETA
        print(f"zone prior {top} (zone {zz}), beta {ZONE_PRIOR_BETA}: wells {dict(zip(classes.tolist(), ptr.round(3)))} "
              f"-> factor {dict(zip(classes.tolist(), out[zz].round(2)))}", flush=True)
    return out


def oa_contacts(wells_keep=None):
    """O/A (oil-water) contacts of bloco_alto.csv (MD) -> {WELL: (X km, Y km, TVDSS m)} at the contact point."""
    mk = R.read_markers()
    w = pd.read_parquet(C.WORK / "wells.parquet", columns=["WELL", "MD", "TVDSS", "X", "Y"])
    keys = {R.well_key(n): n for n in w.WELL.unique()}
    out = {}
    for name, md in mk["O/A"].dropna().items():
        wn = keys.get(R.well_key(name))
        if wn is None or name.endswith("cond20wat") or (wells_keep is not None and wn not in wells_keep):
            continue
        g = w[w.WELL == wn].sort_values("MD")
        if not (g.MD.min() <= md <= g.MD.max()):
            continue
        out[wn] = tuple(float(np.interp(md, g.MD, g[c])) / s for c, s in (("X", 1000.0), ("Y", 1000.0), ("TVDSS", 1.0)))
    return out


def fluid_contact(contacts, test_well, FXte):
    """p(HC) from the O/A contact depth interpolated (Gaussian kernel, OA_L_KM) between the contact wells
    (test_well excluded, for the blind-well test): logistic in (contact - TVDSS) / OA_H_M. FXte columns:
    X km, Y km, TVDSS / 50. Returns (p, kernel weight sum); weight < OA_MIN_W = no contact nearby."""
    c = np.array([v for w, v in contacts.items() if w != test_well])
    dx = FXte[:, 0][:, None] - c[None, :, 0]
    dy = FXte[:, 1][:, None] - c[None, :, 1]
    k = np.exp(-0.5 * (dx * dx + dy * dy) / OA_L_KM ** 2)
    ks = k.sum(1)
    zc = (k @ c[:, 2]) / np.maximum(ks, 1e-12)
    p = 1.0 / (1.0 + np.exp(-(zc - FXte[:, 2] * 50.0) / OA_H_M))
    return p, ks


def combine_contact(ph, contacts, FXte, test_well=None):
    """Tree fluid probability ph combined with the contact model: logit mean near a contact, ph elsewhere."""
    if not contacts:
        return ph
    pc_, ks = fluid_contact(contacts, test_well, FXte)
    lg = lambda p: np.log(np.clip(p, 0.02, 0.98) / (1 - np.clip(p, 0.02, 0.98)))
    return np.where(ks >= OA_MIN_W, 1 / (1 + np.exp(-0.5 * (lg(pc_) + lg(ph)))), ph)


def main(test=False, dump_section=None, preview=None):
    ax = np.load(C.WORK / "axes.npy", allow_pickle=True).item()
    ils, xls, ts = ax["il"], ax["xl"], ax["t"]
    nil, nxl, nt = len(ils), len(xls), len(ts)
    hs = np.load(C.WORK / "framework.npz")["horizons"]
    wells = pd.read_parquet(C.WORK / "wells.parquet")
    heads = pd.read_csv(C.WORK / "well_heads.csv")
    S = upscale_wells(wells, heads, ils, xls, ts, hs)
    kw = np.rint((wells.TWT.values - ts[0]) / C.DT).astype(int)
    S = S.join(pd.DataFrame({"WELL": wells.WELL.values, "K": kw, "TVDSS": wells.TVDSS.values})
               .groupby(["WELL", "K"]).TVDSS.mean(), on=["WELL", "K"])
    cubes = {s: np.load(C.WORK / f"seis_{s}.npy", mmap_mode="r") for s in STACKS}
    scale = {s: float(np.std(cubes[s][::8, ::8, :])) for s in STACKS}
    inv = {p: np.load(C.WORK / f"time_INV_{p}.npy", mmap_mode="r") for p in ("AI", "VPVS", "RHO")}

    def inv_feats(i, j, k):
        """well column (i, j): log inverted AI, VP/VS, RHO, mean of samples k-1..k+1 -> (n, 3)"""
        kk = np.clip(k[:, None] + np.array([-1, 0, 1])[None], 0, nt - 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.stack([np.nanmean(np.log(np.asarray(inv[p][i, j])[kk]), 1) for p in ("AI", "VPVS", "RHO")], 1)
    seis, F, rows = [], [], []
    for (i, j), g in S.groupby(["I", "J"], sort=False):
        k = g.K.values + g.TIEK.values
        seis.append(seismic_features(cubes, scale, i, np.array([j]), k))
        F.append(inv_feats(i, j, k))
        rows.append(g)
    seis, F = np.concatenate(seis), np.concatenate(F)
    S = pd.concat(rows, ignore_index=True)
    jz = set(np.unique(S.ZONE[S.FAC7.notna() & S.JIFI]))
    S.loc[S.FAC7.notna() & ~S.JIFI & ~S.ZONE.isin(jz), "FAC7"] = np.nan
    zone, r, tbs = S.ZONE.values, S.R.values.astype(np.float32), S.TBS.values.astype(np.float32)
    trends = {p: Trend(S, p) for p in PROPS}
    T = np.stack([trends[p](zone, r, tbs, S.X.values, S.Y.values) for p in PROPS], 1)
    X = build_X(seis, zone, r, tbs, T)
    if GBC_INV:
        X = np.hstack([X, F.astype(np.float32)])
    CTX = np.hstack([np.eye(NZONE)[zone], r[:, None], tbs[:, None] / 1000.0, T]).astype(np.float32)
    y = S.FAC7.values
    okf = np.isfinite(y)
    jifi = S.JIFI.values.astype(bool)
    wgt = np.where(jifi, 1.0, DERIVED_WEIGHT)
    vpvs_med = float(np.exp(np.nanmedian(F[okf, 1])))
    Zf = np.stack([F[:, 0], ei_log(F, vpvs_med)] + ([F[:, 2]] if KDE_RHO else []), 1)
    okz = okf & np.isfinite(Zf).all(1)
    detr = None
    if ELASTIC_DETREND:
        from faciesgan_export.s12_experiments import compaction_slope, detrend
        sl, d0 = compaction_slope(Zf, S.TVDSS.values.astype(float), y, wgt, okz)
        Zf = detrend(Zf, S.TVDSS.values.astype(float), sl, d0)
        detr = (sl, d0)
        print(f"elastic detrend ON: slope per 100 m {np.round(sl * 100, 4)} (log AI, log EI30), reference TVDSS {d0:.0f} m",
              flush=True)

    clf = gbc().fit(X[okf], y[okf].astype(int), sample_weight=wgt[okf])
    classes = clf.classes_
    nc = len(classes)
    ci = {c: n for n, c in enumerate(classes)}
    hgb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
                                         l2_regularization=1.0, random_state=0)
    hgb.fit(CTX[okf], y[okf].astype(int), sample_weight=wgt[okf])
    assert list(hgb.classes_) == list(classes)
    pbar = np.array([wgt[okf & (y == c)].sum() for c in classes]) + 1.0
    pbar /= pbar.sum()
    P = np.ones((nc, nc))
    for _, g in S[okf].groupby("WELL"):
        g = g.sort_values("K")
        f, k = g.FAC7.values.astype(int), (g.K + g.TIEK).values
        for t in range(1, len(g)):
            if k[t] - k[t - 1] == 1:
                P[ci[f[t - 1]], ci[f[t]]] += 1
    P /= P.sum(1, keepdims=True)
    # per-facies depth trends (FACIES_TREND): slope (nc, KDE_ND) vs TVDSS, reference = weighted median TVDSS
    ftr = None
    dtv = S.TVDSS.values.astype(float)
    if FACIES_TREND_MODE == "twt":          # TWT of the well cells on the cube time axis (same samples as the features)
        dtv = np.asarray(ts, float)[np.clip((S.K + S.TIEK).values.astype(int), 0, nt - 1)]
    if FACIES_TREND:
        assert detr is None and GASSMANN_CONG == 0, "FACIES_TREND excludes ELASTIC_DETREND / GASSMANN_CONG"
        from faciesgan_export.s12_experiments import detrend, fit_trend
        mk = okz & np.isfinite(dtv)
        o_ = np.argsort(dtv[mk])
        cw_ = np.cumsum(wgt[mk][o_])
        fd0 = float(dtv[mk][o_][np.searchsorted(cw_, cw_[-1] / 2)])
        fsl = np.zeros((nc, KDE_ND))
        for c in classes:
            mc = mk & (y == c)
            if mc.sum() >= 20:
                fsl[ci[c]] = fit_trend(Zf[mc], dtv[mc], wgt[mc])[1]
        ftr = (fsl, fd0)
        u_ = "ms" if FACIES_TREND_MODE == "twt" else "m"
        print(f"facies trends ON (vs {FACIES_TREND_MODE.upper()}, reference {fd0:.0f} {u_}), slope per 100 {u_} (log AI, log EI30): "
              + ", ".join(f"{int(c)} {np.round(fsl[ci[c]] * 100, 3).tolist()}" for c in classes), flush=True)
    # tabulated KDE likelihood p(AI, EI30 | class, zone) on a regular grid
    Zr = Zf[okz] if ftr is None else np.vstack([detrend(Zf[okz], dtv[okz], s_, ftr[1]) for s_ in ftr[0]])
    lo, hi = np.percentile(Zr, 0.5, 0) - 0.05, np.percentile(Zr, 99.5, 0) + 0.05
    GG = np.meshgrid(*[np.linspace(lo[d], hi[d], KDE_NG) for d in range(KDE_ND)], indexing="ij")
    pts = np.stack([g.ravel() for g in GG])
    tshape = (KDE_NG,) * KDE_ND
    if GASSMANN_CONG > 0:
        from faciesgan_export.s12_experiments import gassmann_aug
        gi, gc, gd = gassmann_aug(S.assign(KT=S.K + S.TIEK), F, y, keep_cong=True)
        Fa = F[gi] + gd
        Za = np.stack([Fa[:, 0], ei_log(Fa, vpvs_med)] + ([Fa[:, 2]] if KDE_RHO else []), 1)
        if detr is not None:
            Za = detrend(Za, S.TVDSS.values.astype(float)[gi], *detr)
        gk = okz[gi] & np.isfinite(Za).all(1)
        gi, gc, Za = gi[gk], gc[gk], Za[gk]
        print(f"gassmann copies (weight {GASSMANN_CONG}): conglomerate {(gc == 2).sum()}, brine {(gc == 8).sum()}, "
              f"oil {(gc == 9).sum()}", flush=True)

    def kde_pts(m, lab, labs, c, zz):          # training points of class c (+ the Gassmann copies)
        p_, w_ = Zf[m], wgt[m]
        if GASSMANN_CONG > 0:
            ga = labs == c
            if (okz & (zone == zz) & (lab == c)).sum() >= 10:
                ga &= zone[gi] == zz
            p_, w_ = np.vstack([p_, Za[ga]]), np.concatenate([w_, GASSMANN_CONG * wgt[gi][ga]])
        return p_, w_
    LT = np.ones((NZONE, nc) + tshape)
    for zz in range(NZONE):
        for c in classes:
            m = okz & (zone == zz) & (y == c)
            if m.sum() < 10:
                m = okz & (y == c)
            if m.sum() >= 10:
                p_, w_ = kde_pts(m, y, gc if GASSMANN_CONG > 0 else None, c, zz)
                if ftr is not None:                  # class c in the coordinates of its own depth trend
                    p_ = detrend(p_, dtv[m], ftr[0][ci[c]], ftr[1])
                LT[zz, ci[c]] = gaussian_kde(p_.T, weights=w_)(pts).reshape(tshape) + 1e-12
    lit = None
    if LITHO_SPLIT:
        yl = np.where(np.isin(y, HC), 8.0, y)
        Xn = build_X(seis, zone, r, np.zeros_like(tbs), np.zeros_like(T))
        if GBC_INV:
            Xn = np.hstack([Xn, F.astype(np.float32)])
        clf_n = gbc().fit(Xn[okf], yl[okf].astype(int), sample_weight=wgt[okf])
        CTXn = np.hstack([np.eye(NZONE)[zone], r[:, None]]).astype(np.float32)
        hgb_n = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
                                               l2_regularization=1.0, random_state=0).fit(CTXn[okf], yl[okf].astype(int),
                                                                                         sample_weight=wgt[okf])
        LTn = np.full((NZONE, nc) + tshape, 1e-12)
        for zz in range(NZONE):
            for c in classes:
                if c in HC:
                    continue
                m = okz & (zone == zz) & (yl == c)
                if m.sum() < 10:
                    m = okz & (yl == c)
                if m.sum() >= 10:
                    p_, w_ = kde_pts(m, yl, np.where(np.isin(gc, HC), 8, gc) if GASSMANN_CONG > 0 else None, c, zz)
                    LTn[zz, ci[c]] = gaussian_kde(p_.T, weights=w_)(pts).reshape(tshape) + 1e-12
        lit = dict(clf=clf_n, hgb=hgb_n, LT=LTn, gcols=[ci[c] for c in clf_n.classes_], hcols=[ci[c] for c in hgb_n.classes_])
        print(f"litho split ON ({LITHO_MODE}): lithology classes {list(clf_n.classes_)} without depth / trends", flush=True)
    # fluid model p(HC | X, Y, TVDSS, zone) on the sand cells: re-weights only the brine/HC split
    FX = np.stack([S.X.values / 1000.0, S.Y.values / 1000.0, S.TVDSS.values / 50.0, zone], 1)
    sw_w = S.SW.values
    sand_hc = np.isin(y, HC) | ((y == 2) & (sw_w < 0.5))
    ms = okf & np.isin(y, SAND) & np.isfinite(FX).all(1)
    fmod = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20,
                                          l2_regularization=1.0, random_state=0, categorical_features=[3])
    fmod.fit(FX[ms], sand_hc[ms].astype(int), sample_weight=wgt[ms])
    q_hc = float(np.average(sand_hc[ms], weights=wgt[ms]))
    fluid_train = (FX[ms], sand_hc[ms], wgt[ms]) if FLUID_SMOOTH == "idw" else None
    if FLUID_SMOOTH:
        print(f"fluid model smoothing: {FLUID_SMOOTH}", flush=True)
    hcm, brm = np.isin(classes, HC), classes == 8
    flm = hcm | brm
    dep = np.load(C.WORK / "depth_of_time.npy", mmap_mode="r")
    contacts = oa_contacts(OA_WELLS) if OA_WELLS else {}
    pz = np.zeros((NZONE, nc))                 # facies proportions of each zone at the wells (SIGNAL_W prior)
    for zz in range(NZONE):
        mz = okf & (zone == zz)
        mz = mz if wgt[mz].sum() > 0 else okf
        pz[zz] = [wgt[mz & (y == c)].sum() + 1e-3 for c in classes]
        pz[zz] /= pz[zz].sum()
    pzb = None
    if SW_CONG is not None:
        from faciesgan_export.s12_experiments import band_prior
        pzb = band_prior(pz, classes, list(C.FRAMEWORK).index("RO330sA_b") + 1, SW_CONG)
        print(f"SW band conglomerate prior {SW_CONG} (taper {SW_TAPER:.0f} m)", flush=True)
    if SIGNAL_W:
        print(f"signal weight ON: ramp of the local seismic RMS {SIGNAL_W}, smoothing +-{SIGNAL_WIN} samples", flush=True)
    print(f"fluid model: {ms.sum()} sand cells, HC share {q_hc:.2f}, gamma {FLUID_GAMMA}; O/A contacts: "
          + (", ".join(f"{w} {v[2]:.0f} m" for w, v in contacts.items()) or "off"), flush=True)
    fac_zones = set(np.unique(zone[okf]))
    print(f"classes {list(classes)}, VP/VS median {vpvs_med:.2f}, facies zones {sorted(fac_zones)}", flush=True)

    state = dict(nil=nil, ils=ils, xls=xls, ts=ts, hs=hs, scale=scale, trends=trends, clf=clf, hgb=hgb,
                 classes=classes, pbar=pbar, P=P, LT=LT, lo=lo, hi=hi, vpvs_med=vpvs_med, detr=detr, ftr=ftr, fmod=fmod, q_hc=q_hc, fluid_train=fluid_train,
                 contacts=contacts, zprior=zone_prior_factors(zone, y, wgt, okf, classes),
                 pz=pz, pzb=pzb, fac_zones=fac_zones, hard={i: g for i, g in S.groupby("I")}, test=test or dump_section is not None,
                 dump=dump_section is not None, lit=lit, preview=preview)
    if preview is not None:      # selected sections only, written to WORK/preview_lf (cubes untouched)
        a, b, st_ = preview
        (C.WORK / PREVIEW_DIR).mkdir(exist_ok=True)
        from faciesgan_export import parallel
        state["sections"] = list(range(a, min(b, nil), st_))
        parallel.run("faciesgan_export.s11_facies_ensemble", state, apply_sections, nil, sections=state["sections"])
        print("preview done", flush=True)
        return
    if state["test"]:            # one section, cubes not written (--dump-section: members saved for s15)
        apply_sections(state, [nil // 2 if dump_section is None else dump_section])
        return
    for f in ("FAC7", "FAC4"):
        if not (C.WORK / f"time_{f}_gbc.npy").exists():       # keep the original s03 classifier facies
            shutil.copy2(C.WORK / f"time_{f}.npy", C.WORK / f"time_{f}_gbc.npy")
    np.lib.format.open_memmap(C.WORK / "time_FACP.npy", "w+", np.uint8, (nil, nxl, nt, nc)).flush()
    np.save(C.WORK / "facp_classes.npy", classes)
    from faciesgan_export import parallel
    parallel.run("faciesgan_export.s11_facies_ensemble", state, apply_sections, nil)
    o7, g7 = (np.load(C.WORK / f, mmap_mode="r") for f in ("time_FAC7.npy", "time_FAC7_gbc.npy"))
    changed = sum(int((np.asarray(o7[i]) != np.asarray(g7[i])).sum()) for i in range(nil))
    o4 = np.load(C.WORK / "time_FAC4.npy", mmap_mode="r")
    print(f"cells changed vs s03 classifier: {changed / (nil * nxl * nt):.1%}")
    f4all = np.asarray(o4[::4, ::4])
    print("FAC4 proportions:", {int(k): round(float((f4all == k).mean()), 3) for k in range(4)})
    print("done")


def fluid_lateral(st, fx):
    """p(HC) of the lateral fluid model (before the O/A contacts) at the cells fx (n, 4: X km, Y km, TVDSS/50, zone)."""
    fmod = st["fmod"]
    if FLUID_SMOOTH in ("jit", "jit2"):
        from faciesgan_export.s12_experiments import JITTER_KM
        sc = 1.0 if FLUID_SMOOTH == "jit" else 2.5
        return np.mean([fmod.predict_proba(fx + np.array([ox * sc, oy * sc, 0, 0]))[:, 1] for ox, oy in JITTER_KM], 0)
    if FLUID_SMOOTH == "idw":
        from faciesgan_export.s12_experiments import fluid_idw
        ftr, htr, wtr = st["fluid_train"]
        out = np.empty(len(fx))
        for a in range(0, len(fx), 20000):
            out[a:a + 20000] = fluid_idw(ftr, htr, wtr, fx[a:a + 20000], st["q_hc"])
        return out
    return fmod.predict_proba(fx)[:, 1]


def apply_sections(st, sections):
    """Ensemble + Markov facies for the given inline sections (writes into the memmaps)."""
    ils, xls, ts, hs, scale, trends = st["ils"], st["xls"], st["ts"], st["hs"], st["scale"], st["trends"]
    clf, hgb, classes, pbar, P, LT = st["clf"], st["hgb"], st["classes"], st["pbar"], st["P"], st["LT"]
    lo, hi, vpvs_med, fmod, q_hc = st["lo"], st["hi"], st["vpvs_med"], st["fmod"], st["q_hc"]
    fac_zones, hard, test = st["fac_zones"], st["hard"], st["test"]
    nil, nxl, nt, nc = len(ils), len(xls), len(ts), len(classes)
    hcm, brm = np.isin(classes, HC), classes == 8
    flm = hcm | brm
    cubes = {s: np.load(C.WORK / f"seis_{s}.npy", mmap_mode="r") for s in STACKS}
    inv = {p: np.load(C.WORK / f"time_INV_{p}.npy", mmap_mode="r") for p in ("AI", "VPVS", "RHO")}
    dep = np.load(C.WORK / "depth_of_time.npy", mmap_mode="r")
    prev = st.get("preview") is not None
    o7 = np.load(C.WORK / "time_FAC7.npy", mmap_mode="r" if (test or prev) else "r+")
    if not test and not prev:
        o4 = np.load(C.WORK / "time_FAC4.npy", mmap_mode="r+")
        op = np.load(C.WORK / "time_FACP.npy", mmap_mode="r+")
    props = {p: np.load(C.WORK / f"time_{p}.npy", mmap_mode="r") for p in ("VSH", "PHI", "SW")}
    jj = np.repeat(np.arange(nxl), nt)
    kk = np.tile(np.arange(nt), nxl)
    xg, _ = R.ilxl_to_xy(0, xls)
    for i in sections:
        oi = i
        zsec, rsec = zone_coords_cube(ts, hs[:, i, :])
        zf, rf = zsec.ravel().astype(np.int64), rsec.ravel()
        tb = (ts[None, :] - hs[0, i, :][:, None]).ravel().astype(np.float32)
        x = np.repeat(xg, nt)
        yy = np.full(x.shape, R.ilxl_to_xy(ils[i], 0)[1])
        Tm = np.stack([trends[p](zf, rf, tb, x, yy) for p in PROPS], 1)
        sf = seismic_features(cubes, scale, i, jj, kk)
        Xs = build_X(sf, zf, rf, tb, Tm)
        pc = hgb.predict_proba(np.hstack([np.eye(NZONE)[zf], rf[:, None], tb[:, None] / 1000.0, Tm]).astype(np.float32))
        # inverted properties of the section: (nxl, nt) logs, 3-sample mean
        lg = {p: np.log(np.clip(np.asarray(inv[p][i], float), 1e-6, None)) for p in ("AI", "VPVS", "RHO")}
        for p in lg:
            a = lg[p]
            m3 = np.copy(a)
            m3[:, 1:-1] = (a[:, :-2] + a[:, 1:-1] + a[:, 2:]) / 3.0
            lg[p] = m3.ravel()
        Fs = np.stack([lg["AI"], lg["VPVS"], lg["RHO"]], 1)
        if GBC_INV:
            Xs = np.hstack([Xs, Fs.astype(np.float32)])
        pg = clf.predict_proba(Xs)
        Zs = np.stack([Fs[:, 0], ei_log(Fs, vpvs_med)] + ([Fs[:, 2]] if KDE_RHO else []), 1)
        if st.get("detr") is not None:
            from faciesgan_export.s12_experiments import detrend
            Zs = detrend(Zs, np.asarray(dep[i], float).ravel(), *st["detr"])
        valid = np.isfinite(Zs).all(1)
        ix = tuple(a[:, None] for a in _kde_index(Zs, lo, hi))
        if st.get("ftr") is not None:                  # each class at the point corrected by its own depth trend
            fsl, fd0 = st["ftr"]
            dd = np.tile(np.asarray(ts, float), nxl) if FACIES_TREND_MODE == "twt" else np.asarray(dep[i], float).ravel()
            dd = np.where(np.isfinite(dd), dd - fd0, 0.0)
            L = np.empty((len(zf), nc))
            for k_ in range(nc):
                L[:, k_] = LT[(zf, np.full(len(zf), k_)) + _kde_index(Zs - dd[:, None] * fsl[k_][None], lo, hi)]
        else:
            L = LT[(zf[:, None], np.arange(nc)[None]) + ix]
        L[~valid] = 1.0
        wsig = None
        if SIGNAL_W:                                   # weak seismic -> zone proportions (Ji-Fi-like prior fallback)
            from faciesgan_export.s12_experiments import local_rms, signal_weight, smooth_time
            wsig = signal_weight(smooth_time(local_rms(sf).reshape(nxl, nt), SIGNAL_WIN).ravel(), SIGNAL_W)[:, None]
            pzc = st["pz"][zf]
            if st.get("pzb") is not None:
                from faciesgan_export.s12_experiments import band_mix, band_weight
                xs0, ys0 = R.ilxl_to_xy(np.full(nxl, ils[i]), xls)
                bw = np.repeat(band_weight(xs0, ys0, SW_TAPER), nt)
                if bw.any():
                    pzc = band_mix(st["pz"], st["pzb"], zf, bw)
            pg = wsig * pg + (1 - wsig) * pzc
            pc = wsig * pc + (1 - wsig) * pzc
        pb = (L ** (ALPHA if wsig is None else ALPHA * wsig)) * pc
        pb /= pb.sum(1, keepdims=True)
        e = (pg + pb + pc) / 3.0
        e_mean = e.copy() if test else None
        xs, ys = R.ilxl_to_xy(np.full(nxl, ils[i]), xls)
        fx = np.stack([np.repeat(np.asarray(xs, float), nt) / 1000.0, np.repeat(np.asarray(ys, float), nt) / 1000.0,
                       np.asarray(dep[i], float).ravel() / 50.0, zf.astype(float)], 1)
        okx = np.isfinite(fx).all(1) & (zf > 0)
        pf = np.full(len(zf), q_hc)
        if okx.any():
            pf[okx] = combine_contact(fluid_lateral(st, fx[okx]), st.get("contacts"), fx[okx])
        pf = np.clip(pf, 0.02, 0.98)
        tot = e[:, flm].sum(1, keepdims=True)
        e[:, hcm] *= ((pf / q_hc) ** FLUID_GAMMA)[:, None]
        e[:, brm] *= (((1 - pf) / (1 - q_hc)) ** FLUID_GAMMA)[:, None]
        e[:, flm] *= tot / e[:, flm].sum(1, keepdims=True).clip(1e-12)
        lit = st.get("lit")
        if lit:                                            # lithology without depth; fluid split from the posterior
            z0 = np.zeros_like(tb)
            pgn = np.zeros((len(zf), nc))
            Xsn = build_X(sf, zf, rf, z0, np.zeros_like(Tm))
            pgn[:, lit["gcols"]] = lit["clf"].predict_proba(np.hstack([Xsn, Fs.astype(np.float32)]) if GBC_INV else Xsn)
            pcn = np.zeros((len(zf), nc))
            pcn[:, lit["hcols"]] = lit["hgb"].predict_proba(np.hstack([np.eye(NZONE)[zf], rf[:, None]]).astype(np.float32))
            Ln = lit["LT"][(zf[:, None], np.arange(nc)[None]) + ix]
            Ln[~valid] = 1.0
            pbn = (Ln ** ALPHA) * pcn
            pbn[:, hcm] = 0.0
            pbn /= pbn.sum(1, keepdims=True).clip(1e-12)
            eL = (pgn + pbn + pcn) / 3.0
            sh = e[:, flm] / e[:, flm].sum(1, keepdims=True).clip(1e-12)
            if LITHO_MODE == "sand":                       # only the conglomerate share of the sand changes
                sdm = np.isin(classes, SAND)
                tot_s = e[:, sdm].sum(1)
                k2, k8 = int(np.nonzero(classes == 2)[0][0]), int(np.nonzero(brm)[0][0])
                cs = eL[:, k2] / (eL[:, k2] + eL[:, k8]).clip(1e-12)
                e = e.copy()
                e[:, k2] = tot_s * cs
                e[:, flm] = (tot_s * (1 - cs))[:, None] * sh
            else:
                eL[:, flm] = eL[:, brm] * sh
                e = eL
            e = e / e.sum(1, keepdims=True).clip(1e-12)
        for zz, fz in st.get("zprior", {}).items():         # fixed zone proportions (Ji-Fi), before the Markov chain
            mz = zf == zz
            if mz.any():
                e[mz] *= fz[None]
                e[mz] /= e[mz].sum(1, keepdims=True)
        water = zf == 0
        nofac = ~np.isin(zf, list(fac_zones)) & ~water
        psi = (e / pbar).reshape(nxl, nt, nc)
        psi[(water | nofac).reshape(nxl, nt)] = 1.0          # uninformative where facies are not modelled
        psi /= psi.sum(-1, keepdims=True)
        # forward-backward along time, all traces of the section at once
        a = np.empty_like(psi)
        b = np.ones_like(psi)
        a[:, 0] = psi[:, 0]
        for t in range(1, nt):
            a[:, t] = psi[:, t] * (a[:, t - 1] @ P)
            a[:, t] /= a[:, t].sum(-1, keepdims=True)
        for t in range(nt - 2, -1, -1):
            b[:, t] = (psi[:, t + 1] * b[:, t + 1]) @ P.T
            b[:, t] /= b[:, t].sum(-1, keepdims=True)
        post = a * b
        post /= post.sum(-1, keepdims=True)
        post = post.reshape(-1, nc)
        f7 = classes[post.argmax(1)].astype(np.int8)
        vsh, phi, sw = (np.asarray(props[p][i], float).ravel() for p in ("VSH", "PHI", "SW"))
        rule = np.where((vsh > 0.45) | (phi < 0.10), 13, np.where(vsh > 0.30, 7, np.where(sw > 0.5, 8, 9)))
        f7[nofac] = rule[nofac]
        f7[water] = 13
        if i in hard:
            g = hard[i]
            cell = g.J.values * nt + g.K.values
            m = np.isfinite(g.FAC7.values)
            f7[cell[m]] = g.FAC7.values[m].astype(np.int8)
        force_nonreservoir(f7, zf)
        f4 = C.facies7_to_4(f7, sw)
        f4[water] = 0
        if test and st.get("dump"):
            # intermediate products of this section for the documentation figures (s15)
            sh = (nxl, nt, nc)
            np.savez_compressed(C.WORK / "doc_ensemble_section.npz", i=i, il=ils[i], classes=classes,
                                pg=pg.reshape(sh).astype(np.float16), pb=pb.reshape(sh).astype(np.float16),
                                pc=pc.reshape(sh).astype(np.float16), mean=e_mean.reshape(sh).astype(np.float16),
                                fluid=e.reshape(sh).astype(np.float16), pf=pf.reshape(nxl, nt).astype(np.float16),
                                post=post.reshape(sh).astype(np.float16), fac7=f7.reshape(nxl, nt),
                                fac4=f4.reshape(nxl, nt), zone=zf.reshape(nxl, nt).astype(np.int8),
                                P=P, pbar=pbar, q_hc=q_hc, gamma=FLUID_GAMMA, alpha=ALPHA)
            print("saved", C.WORK / "doc_ensemble_section.npz", flush=True)
        if test:
            res = ~water & ~nofac
            print(f"test section {i}: changed vs s03 {(f7 != np.asarray(o7[oi]).ravel())[res].mean():.1%} of modelled "
                  f"cells; FAC4 {dict(zip(*np.unique(f4[res], return_counts=True)))}; s03 FAC4 "
                  f"{dict(zip(*np.unique(C.facies7_to_4(np.asarray(o7[oi]).ravel(), sw)[res], return_counts=True)))}")
            return
        if prev:
            pq = np.rint(post * 255).astype(np.uint8).reshape(nxl, nt, nc)
            ex = {} if wsig is None else {"wsig": np.rint(wsig.ravel() * 255).astype(np.uint8).reshape(nxl, nt)}
            np.savez_compressed(C.WORK / PREVIEW_DIR / f"s{i:04d}.npz", fac7=f7.reshape(nxl, nt), post=pq, classes=classes, **ex)
            print(f"preview section {i}", flush=True)
            continue
        o7[i] = f7.reshape(nxl, nt)
        o4[i] = f4.reshape(nxl, nt)
        op[i] = np.rint(post * 255).astype(np.uint8).reshape(nxl, nt, nc)
        if i % 20 == 0:
            print(f"section {i}/{nil}", flush=True)
    if not prev:
        for arr in (o7, o4, op):
            arr.flush()


if __name__ == "__main__":
    import sys
    if "--worker" in sys.argv:
        from faciesgan_export import parallel
        parallel.worker_main("faciesgan_export.s11_facies_ensemble", apply_sections)
    else:
        ds = int(sys.argv[sys.argv.index("--dump-section") + 1]) if "--dump-section" in sys.argv else None
        pv = tuple(int(v) for v in sys.argv[sys.argv.index("--preview") + 1].split(":")) if "--preview" in sys.argv else None
        main(test="--test" in sys.argv, dump_section=ds, preview=pv)
