"""Step 3 - structural framework + property/facies modelling in the time domain.

Framework : config.FRAMEWORK horizons (TWT); partial horizons filled proportionally between the
            full-coverage ones -> zones 0..N and relative coordinate r inside each zone
Well tie  : per-well bulk shifts from s02b (synthetic-seismic cross-correlation) align the seismic
            window used for training at each well; the well data keep their marker-consistent TWT
Trend     : per-property table over (zone, r) from all wells + per-zone lateral well residual (IDW)
Detail    : HistGradientBoosting on seismic angle-stack windows predicts the residual to the trend
Facies    : HistGradientBoosting classifier (Ji-Fi 7 codes, probabilities)
Well conditioning: residuals at the wells (observed - predicted; facies indicators - probabilities)
            are spread laterally along the stratigraphy with a Gaussian kernel of range A; A is chosen
            per target by leave-one-well-out (0 = off). Well cells finally get the measured values.
Validation: leave-one-well-out (LOWO), report in WORK/validation.json

Outputs (WORK): time_<PROP>.npy float32 (nil, nxl, nt); time_FAC7.npy / time_FAC4.npy int8;
                framework.npz (horizons on grid), well_samples.parquet (upscaled logs)
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import ndimage
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from faciesgan_export import config as C
from faciesgan_export import readers as R

PROPS = ["VP", "VS", "RHO", "PHI", "SW", "VSH"]
# Weight of the seismic-predicted residual added to the well trend (chosen by LOWO, see README).
RES_WEIGHT = {"VP": 0.25, "VS": 0.25, "RHO": 0.25, "PHI": 0.5, "SW": 0.5, "VSH": 0.5}
NZONE = len(C.FRAMEWORK) + 1
NRBIN = 10
LAGS = np.arange(-4, 5)            # samples (x DT ms) -> +-16 ms windows
STACKS = ["near", "mid", "far"]
COND_RBIN = 20                     # stratigraphic bins per zone for the well-residual profiles
COND_RANGES = [0, 500, 1000, 2000, 4000]   # m; 0 = no conditioning
DERIVED_WEIGHT = 0.5                       # training weight of log-derived facies labels


# ----------------------------------------------------------------------------------------
# Framework
# ----------------------------------------------------------------------------------------
def _fill_nearest(h):
    m = np.isfinite(h)
    if m.all():
        return h
    idx = ndimage.distance_transform_edt(~m, return_distances=False, return_indices=True)
    filled = h[idx[0], idx[1]]
    return np.where(m, h, ndimage.gaussian_filter(filled, 3))


def framework(ils, xls):
    """Framework horizons from the configured source (project standard: Petrel folder
    Horizontes_Interpretation_LTrace; every FRAMEWORK horizon must be there)."""
    print(f"  horizon source: {C.HORIZON_SOURCE}"
          + (f" ({C.LTRACE_DIR}, Petrel TWT shift {C.LTRACE_TWT_SHIFT_MS:+g} ms)" if C.HORIZON_SOURCE == "ltrace" else ""))
    raw = {}
    for name in C.FRAMEWORK:
        full = R.load_horizon(name)
        raw[name] = full[np.ix_(ils - C.NHZ_IL0, xls - C.NHZ_XL0)].copy()
    for name in C.FRAMEWORK_FULL:
        raw[name] = _fill_nearest(raw[name])
    for k, name in enumerate(C.FRAMEWORK):
        if name in C.FRAMEWORK_FULL:
            continue
        up = next((n for n in reversed(C.FRAMEWORK[:k]) if n in C.FRAMEWORK_FULL), None)
        lo = next((n for n in C.FRAMEWORK[k + 1:] if n in C.FRAMEWORK_FULL), None)
        if up is None or lo is None:              # first / last horizon (e.g. Macae): no bracketing pair,
            raw[name] = _fill_nearest(raw[name])  # used as interpreted, gaps from the nearest node
            print(f"  {name}: {np.isfinite(raw[name]).mean() * 100:.0f}% after nearest fill (no bracketing horizon)")
            continue
        h, u, l = raw[name], raw[up], raw[lo]
        th = l - u
        rel = np.where(np.isfinite(h) & (th > 1), (h - u) / np.maximum(th, 1e-3), np.nan)
        rel = np.clip(_fill_nearest(rel), 0, 1)
        raw[name] = np.where(np.isfinite(h), h, u + rel * th)
        print(f"  {name}: {np.isfinite(h).mean() * 100:.0f}% interpreted, rest proportional {up}->{lo}")
    hs = np.stack([raw[n] for n in C.FRAMEWORK])
    for k in range(1, len(hs)):               # enforce stratigraphic order
        hs[k] = np.maximum(hs[k], hs[k - 1])
    return hs


def force_nonreservoir(f7, zone):
    """Ji-Fi codes outside config.RESERVOIR_INTERVAL -> 13 above the top, 12 below the base (in place).
    zone = number of framework horizons above the sample (zone z lies between FRAMEWORK[z-1] and [z])."""
    if not C.RESERVOIR_INTERVAL:
        return f7
    top, base = (C.FRAMEWORK.index(n) for n in C.RESERVOIR_INTERVAL)
    f7[zone <= top] = 13
    f7[zone > base] = 12
    return f7


def apply_reservoir_interval(suffix=""):
    """Post-process existing time_FAC7/time_FAC4 cubes (no re-modelling). With a suffix, the cubes are
    first copied to time_FAC7{suffix}.npy / time_FAC4{suffix}.npy and only the copies are changed."""
    import shutil
    ax = np.load(C.WORK / "axes.npy", allow_pickle=True).item()
    ts = ax["t"]
    hs = np.load(C.WORK / "framework.npz")["horizons"]
    if suffix:
        for f in ("FAC7", "FAC4"):
            shutil.copyfile(C.WORK / f"time_{f}.npy", C.WORK / f"time_{f}{suffix}.npy")
    f7c = np.load(C.WORK / f"time_FAC7{suffix}.npy", mmap_mode="r+")
    f4c = np.load(C.WORK / f"time_FAC4{suffix}.npy", mmap_mode="r+")
    sw = np.load(C.WORK / "time_SW.npy", mmap_mode="r")
    changed = 0
    for i in range(f7c.shape[0]):
        zsec, _ = zone_coords_cube(ts, hs[:, i, :])
        f7 = np.array(f7c[i])
        f4_old = np.array(f4c[i])
        water = f4_old == 0
        force_nonreservoir(f7, zsec)
        f4 = C.facies7_to_4(f7, np.asarray(sw[i]))
        f4[water & (f7 == 13)] = 0
        changed += int((f4 != f4_old).sum())
        f7c[i], f4c[i] = f7, f4
    f7c.flush()
    f4c.flush()
    print(f"reservoir interval {C.RESERVOIR_INTERVAL}: {changed} cells changed to non-reservoir")


def zone_coords(t, hs_col):
    """t: (nt,), hs_col: (nh,) -> zone (nt,), r (nt,)"""
    tops = np.concatenate([[-np.inf], hs_col])
    zone = np.searchsorted(hs_col, t, side="right")
    r = np.zeros_like(t)
    for z in range(1, NZONE):
        sel = zone == z
        if not sel.any():
            continue
        top = tops[z]
        base = hs_col[z] if z < len(hs_col) else top + 500.0
        r[sel] = np.clip((t[sel] - top) / max(base - top, 1e-3), 0, 1)
    return zone, r


def zone_coords_cube(ts, hs):
    """Vectorised over a section: hs (nh, n) -> zone, r (n, nt)."""
    t = ts[None, :]
    nh, n = hs.shape
    zone = np.zeros((n, len(ts)), np.int8)
    for k in range(nh):
        zone += (t >= hs[k][:, None]).astype(np.int8)
    tops = np.concatenate([np.full((1, n), -np.inf), hs])
    bases = np.concatenate([hs, hs[-1:] + 500.0])
    top = tops[zone, np.arange(n)[:, None]]
    base = bases[zone, np.arange(n)[:, None]]
    r = np.where(zone > 0, np.clip((t - top) / np.maximum(base - top, 1e-3), 0, 1), 0.0)
    return zone, r.astype(np.float32)


# ----------------------------------------------------------------------------------------
# Wells -> grid samples
# ----------------------------------------------------------------------------------------
def load_ties():
    f = C.WORK / "well_ties.csv"
    if not f.exists():
        return {}
    d = pd.read_csv(f)
    return dict(zip(d.well, d.shift_ms))


def upscale_wells(wells, heads, ils, xls, ts, hs):
    """Log samples -> grid cells (I, J, K) along the real well path (per-sample X, Y from s01)."""
    ties = load_ties()
    out = []
    for _, h in heads.iterrows():
        w = wells[wells.WELL == h.well]
        if w.empty:
            continue
        i = np.rint((w.IL.values - ils[0]) / C.IL_STEP).astype(int)
        j = np.rint((w.XL.values - xls[0]) / C.XL_STEP).astype(int)
        # well data stay at their marker-consistent TWT; the synthetic tie shift is only used to align
        # the seismic window seen by the models at this well (column TIEK)
        k = np.rint((w.TWT.values - ts[0]) / C.DT).astype(int)
        ok = (k >= 0) & (k < len(ts)) & (i >= 0) & (i < len(ils)) & (j >= 0) & (j < len(xls))
        if ok.sum() < 20:
            continue
        w = w[ok].assign(I=i[ok], J=j[ok], K=k[ok], VPI=1.0 / w.VP.values[ok], VSI=1.0 / w.VS.values[ok],
                         JIFI=(w.FAC7_SRC.values[ok] == "jifi"))
        g = w.groupby(["I", "J", "K"])
        agg = pd.DataFrame({
            "VP": 1.0 / g.VPI.mean(), "VS": 1.0 / g.VSI.mean(),
            "RHO": g.RHO.mean(), "PHI": g.PHI.mean(), "SW": g.SW.mean(), "VSH": g.VSH.mean(),
            "FAC7": g.FAC7.agg(lambda s: s.mode().iloc[0] if s.notna().any() else np.nan),
            "JIFI": g.JIFI.any(), "X": g.X.mean(), "Y": g.Y.mean(),
            "PROB": g.FAC7_PROB.mean() if "FAC7_PROB" in w else g.JIFI.any().astype(float),
        })
        agg = agg.replace([np.inf, -np.inf], np.nan).reset_index()
        hcol = hs[:, agg.I.values, agg.J.values]                       # (nh, n) horizons at each cell
        tt = ts[agg.K.values]
        zone = (tt[None, :] >= hcol).sum(0)
        tops = np.vstack([np.full((1, len(tt)), -np.inf), hcol])
        bases = np.vstack([hcol, hcol[-1:] + 500.0])
        n = np.arange(len(tt))
        top, base = tops[zone, n], bases[zone, n]
        r = np.where(zone > 0, np.clip((tt - top) / np.maximum(base - top, 1e-3), 0, 1), 0.0)
        agg["WELL"], agg["ZONE"], agg["R"] = h.well, zone, r
        agg["TBS"] = tt - hcol[0]
        agg["TIEK"] = int(round(ties.get(h.well, 0.0) / C.DT))
        agg["ORIG"] = h.source == "wells_jifi"          # one of the 23 wells of the Petrel project
        out.append(agg)
    return pd.concat(out, ignore_index=True)


# ----------------------------------------------------------------------------------------
# Trend model
# ----------------------------------------------------------------------------------------
class Trend:
    def __init__(self, samples, prop):
        self.prop = prop
        s = samples[samples[prop].notna() & (samples.ZONE > 0)]
        rb = np.minimum((s.R * NRBIN).astype(int), NRBIN - 1)
        tab = np.full((NZONE, NRBIN), np.nan)
        for (z, b), v in s.groupby([s.ZONE, rb])[prop]:
            if len(v) >= 3:
                tab[z, b] = v.median()
        self.poly = np.polyfit(s.TBS, s[prop], 2) if len(s) > 10 else np.array([0, 0, np.nan])
        self.tab = tab
        self.water = C.WATER[prop]
        s = s.assign(RES=s[prop] - self.table(s.ZONE.values, s.R.values, s.TBS.values))
        self.lat = {z: g.groupby("WELL").agg(X=("X", "mean"), Y=("Y", "mean"), RES=("RES", "mean"))
                    for z, g in s.groupby("ZONE") if g.WELL.nunique() >= 3}

    def table(self, zone, r, tbs):
        rb = np.minimum((r * NRBIN).astype(int), NRBIN - 1)
        v = self.tab[zone, rb]
        miss = ~np.isfinite(v)
        v[miss] = np.polyval(self.poly, np.clip(tbs[miss], 0, None))
        v[zone == 0] = self.water
        return v

    def lateral(self, zone, x, y, exclude=None):
        out = np.zeros(zone.shape, np.float64)
        for z, d in self.lat.items():
            if exclude is not None:
                d = d.drop(index=exclude, errors="ignore")
            if len(d) < 2:
                continue
            sel = zone == z
            if not sel.any():
                continue
            dx = x[sel][:, None] - d.X.values[None]
            dy = y[sel][:, None] - d.Y.values[None]
            wgt = 1.0 / (dx ** 2 + dy ** 2 + 500.0 ** 2)
            out[sel] = (wgt * d.RES.values).sum(1) / wgt.sum(1) * 0.7
        return out

    def __call__(self, zone, r, tbs, x, y, exclude=None):
        return self.table(zone, r, tbs) + self.lateral(zone, x, y, exclude)


# ----------------------------------------------------------------------------------------
# Well conditioning: residual profiles along stratigraphy, spread laterally (Gaussian kernel)
# ----------------------------------------------------------------------------------------
class WellResiduals:
    def __init__(self, well, zone, r, x, y, res):
        """res: (n, m) residuals (NaN allowed). Builds per-well (zone, rbin) mean profiles."""
        self.wells = {}
        rb = np.minimum((r * COND_RBIN).astype(int), COND_RBIN - 1)
        m = res.shape[1]
        self.m = m
        for wname in np.unique(well):
            s = well == wname
            prof = np.zeros((NZONE, COND_RBIN, m))
            cnt = np.zeros((NZONE, COND_RBIN, m))
            v = res[s]
            ok = np.isfinite(v)
            np.add.at(prof, (zone[s], rb[s]), np.where(ok, v, 0.0))
            np.add.at(cnt, (zone[s], rb[s]), ok)
            with np.errstate(invalid="ignore", divide="ignore"):
                prof = np.where(cnt > 0, prof / np.maximum(cnt, 1), 0.0)
            self.wells[wname] = (float(np.mean(x[s])), float(np.mean(y[s])), prof, (cnt > 0).astype(np.float32))

    def correction(self, zone, r, x, y, a, exclude=None):
        """zone, r, x, y: (n,) cell coordinates -> (n, m) correction."""
        zero = np.zeros((len(zone), self.m))
        if a <= 0:
            return zero
        rb = np.minimum((r * COND_RBIN).astype(int), COND_RBIN - 1)
        num = den = None
        for wname, (xw, yw, prof, mask) in self.wells.items():
            if wname == exclude:
                continue
            k = np.exp(-((x - xw) ** 2 + (y - yw) ** 2) / a ** 2)
            if k.max() < 1e-3:
                continue
            msk = mask[zone, rb] * k[:, None]
            add = prof[zone, rb] * msk
            num = add if num is None else num + add
            den = msk if den is None else den + msk
        if num is None:
            return zero
        return num / np.maximum(den, 1.0)


# ----------------------------------------------------------------------------------------
# Seismic features / models
# ----------------------------------------------------------------------------------------
def seismic_features(cubes, scale, i, jj, kk):
    nt = next(iter(cubes.values())).shape[-1]
    feats = []
    for s in STACKS:
        tr = cubes[s][i]
        for lag in LAGS:
            kq = np.clip(kk + lag, 0, nt - 1)
            feats.append(tr[jj, kq] / scale[s])
    near, far = feats[len(LAGS) // 2], feats[2 * len(LAGS) + len(LAGS) // 2]
    feats.append(far - near)
    return np.stack(feats, 1).astype(np.float32)


def build_X(seis, zone, r, tbs, trends):
    oh = np.eye(NZONE, dtype=np.float32)[zone]
    return np.hstack([seis, oh, r[:, None], tbs[:, None] / 1000.0, trends]).astype(np.float32)


def gbr():
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                         min_samples_leaf=40, l2_regularization=1.0, random_state=0)


def gbc():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                          min_samples_leaf=40, l2_regularization=1.0,
                                          class_weight="balanced", random_state=0)


def onehot(y, classes):
    return (y[:, None] == classes[None, :]).astype(np.float64)


# ----------------------------------------------------------------------------------------
def main():
    ax = np.load(C.WORK / "axes.npy", allow_pickle=True).item()
    ils, xls, ts = ax["il"], ax["xl"], ax["t"]
    nil, nxl, nt = len(ils), len(xls), len(ts)
    hs = framework(ils, xls)
    np.savez(C.WORK / "framework.npz", horizons=hs, names=np.array(C.FRAMEWORK), il=ils, xl=xls)
    (C.WORK / "horizon_source.txt").write_text(C.HORIZON_SOURCE, encoding="utf-8")   # read by s14
    print("framework", hs.shape, [f"{np.nanmin(h):.0f}-{np.nanmax(h):.0f}" for h in hs])

    wells = pd.read_parquet(C.WORK / "wells.parquet")
    heads = pd.read_csv(C.WORK / "well_heads.csv")
    S = upscale_wells(wells, heads, ils, xls, ts, hs)
    S.to_parquet(C.WORK / "well_samples.parquet")
    print("well samples", S.shape)

    cubes = {s: np.load(C.WORK / f"seis_{s}.npy", mmap_mode="r") for s in STACKS}
    scale = {s: float(np.std(cubes[s][::8, ::8, :])) for s in STACKS}
    seis = np.concatenate([seismic_features(cubes, scale, i, np.array([j]), g.K.values + g.TIEK.values)
                           for (i, j), g in S.groupby(["I", "J"], sort=False)])
    S = pd.concat([g for _, g in S.groupby(["I", "J"], sort=False)], ignore_index=True)
    # log-derived facies only inside the zones interpreted with Ji-Fi
    jz = set(np.unique(S.ZONE[S.FAC7.notna() & S.JIFI]))
    S.loc[S.FAC7.notna() & ~S.JIFI & ~S.ZONE.isin(jz), "FAC7"] = np.nan
    print("wells in grid:", S.WELL.nunique(), "| facies cells Ji-Fi", int((S.FAC7.notna() & S.JIFI).sum()),
          "derived", int((S.FAC7.notna() & ~S.JIFI).sum()), flush=True)
    orig = S.ORIG.values.astype(bool)
    jifi = S.JIFI.values.astype(bool)
    # log-derived facies labels enter the seismic classifier with half weight (s03b ablation:
    # blind FAC4 77.2 % vs 76.6 % at full weight and 76.2 % without them)
    fw_lab = np.where(jifi, 1.0, DERIVED_WEIGHT)
    zone, r, tbs = S.ZONE.values, S.R.values.astype(np.float32), S.TBS.values.astype(np.float32)
    xw, yw, wn = S.X.values, S.Y.values, S.WELL.values

    trends = {p: Trend(S, p) for p in PROPS}
    T_all = np.stack([trends[p](zone, r, tbs, xw, yw) for p in PROPS], 1)
    X_all = build_X(seis, zone, r, tbs, T_all)
    wells_list = S.WELL.unique()

    # ---------------- LOWO validation (incl. well-conditioning range) ----------------
    report, best_range = {}, {}
    for p_i, p in enumerate(PROPS):
        y = S[p].values
        ok = np.isfinite(y) & (zone > 0)
        pred_t = np.full(len(S), np.nan)
        pred = {a: np.full(len(S), np.nan) for a in COND_RANGES}
        for w in wells_list:
            te = ok & (wn == w)
            tr = ok & ~te
            if te.sum() < 20 or tr.sum() < 200:
                continue
            m = gbr().fit(X_all[tr], y[tr] - T_all[tr, p_i])
            # residuals of the other wells under this model -> conditioning of the blind well
            res_o = np.full((len(S), 1), np.nan)
            res_o[tr, 0] = y[tr] - (T_all[tr, p_i] + RES_WEIGHT[p] * m.predict(X_all[tr]))
            wr = WellResiduals(wn[tr], zone[tr], r[tr], xw[tr], yw[tr], res_o[tr])
            tw = trends[p](zone[te], r[te], tbs[te], xw[te], yw[te], exclude=w)
            base = tw + RES_WEIGHT[p] * m.predict(X_all[te])
            pred_t[te] = tw
            for a in COND_RANGES:
                c = wr.correction(zone[te], r[te], xw[te], yw[te], a)
                pred[a][te] = base + c[:, 0]
        v = np.isfinite(pred[0])
        if not v.any():
            continue

        def r2(q, sub=None):
            vv = v if sub is None else v & sub
            return float(1 - np.sum((y[vv] - q[vv]) ** 2) / np.sum((y[vv] - y[vv].mean()) ** 2))
        scores = {a: r2(pred[a]) for a in COND_RANGES}
        best_range[p] = max(scores, key=scores.get)
        report[p] = dict(n=int(v.sum()), residual_weight=RES_WEIGHT[p], r2_trend=r2(pred_t),
                         r2_model=scores[0], r2_model_orig_wells=r2(pred[0], orig),
                         r2_conditioned=scores[best_range[p]],
                         cond_range_m=best_range[p], r2_by_range={str(k): round(s, 4) for k, s in scores.items()})
        print(p, report[p], flush=True)

    yf = S.FAC7.values
    okf = np.isfinite(yf)
    classes = np.unique(yf[okf]).astype(int)
    predf = {a: np.full(len(S), np.nan) for a in COND_RANGES}
    pred_jo = np.full(len(S), np.nan)          # ablation: trained on Ji-Fi labels only
    for w in wells_list:
        te = okf & (wn == w) & jifi             # blind test on Ji-Fi (interpreted) facies only
        tr = okf & (wn != w)
        if te.sum() < 20:
            continue
        cj = gbc().fit(X_all[tr & jifi], yf[tr & jifi].astype(int))
        pred_jo[te] = cj.predict(X_all[te])
        clf_w = gbc().fit(X_all[tr], yf[tr].astype(int), sample_weight=fw_lab[tr])
        cls_w = clf_w.classes_
        P_tr = np.zeros((tr.sum(), len(classes)))
        P_tr[:, np.searchsorted(classes, cls_w)] = clf_w.predict_proba(X_all[tr])
        P_te = np.zeros((te.sum(), len(classes)))
        P_te[:, np.searchsorted(classes, cls_w)] = clf_w.predict_proba(X_all[te])
        wr = WellResiduals(wn[tr], zone[tr], r[tr], xw[tr], yw[tr], onehot(yf[tr], classes) - P_tr)
        for a in COND_RANGES:
            c = wr.correction(zone[te], r[te], xw[te], yw[te], a)
            predf[a][te] = classes[np.argmax(P_te + c, 1)]
    v = np.isfinite(predf[0])
    sw_v = S.SW.values[v]
    f4_true = C.facies7_to_4(yf[v], sw_v)
    acc4 = {a: float((C.facies7_to_4(predf[a][v], sw_v) == f4_true).mean()) for a in COND_RANGES}
    best_range["FAC"] = max(acc4, key=acc4.get)
    report["FAC7"] = dict(n=int(v.sum()), accuracy=float((predf[0][v] == yf[v]).mean()),
                          accuracy_conditioned=float((predf[best_range["FAC"]][v] == yf[v]).mean()))
    report["FAC4"] = dict(n=int(v.sum()), accuracy=acc4[0], accuracy_conditioned=acc4[best_range["FAC"]],
                          cond_range_m=best_range["FAC"], acc_by_range={str(k): round(s, 4) for k, s in acc4.items()},
                          prior_majority=float(np.bincount(f4_true[f4_true >= 0]).max() / (f4_true >= 0).sum()),
                          accuracy_jifi_labels_only=float((C.facies7_to_4(pred_jo[v], sw_v) == f4_true).mean()))
    print("facies", report["FAC7"], report["FAC4"], flush=True)
    report["framework"] = C.FRAMEWORK
    report["well_ties"] = load_ties()
    (C.WORK / "validation.json").write_text(json.dumps(report, indent=2))

    # ---------------- final models + residual profiles ----------------
    models, wres = {}, {}
    for p_i, p in enumerate(PROPS):
        y = S[p].values
        ok = np.isfinite(y) & (zone > 0)
        models[p] = gbr().fit(X_all[ok], y[ok] - T_all[ok, p_i])
        res = (y[ok] - (T_all[ok, p_i] + RES_WEIGHT[p] * models[p].predict(X_all[ok])))[:, None]
        wres[p] = WellResiduals(wn[ok], zone[ok], r[ok], xw[ok], yw[ok], res)
    clf = gbc().fit(X_all[okf], yf[okf].astype(int), sample_weight=fw_lab[okf])
    classes = clf.classes_
    wres["FAC"] = WellResiduals(wn[okf], zone[okf], r[okf], xw[okf], yw[okf],
                                onehot(yf[okf], classes) - clf.predict_proba(X_all[okf]))
    zones_with_data = {p: set(np.unique(zone[np.isfinite(S[p].values)])) - {0} for p in PROPS}
    fac_zones = set(np.unique(zone[okf]))
    print("conditioning ranges (m):", best_range, flush=True)

    # hard data at well cells
    hard = {i: g for i, g in S.groupby("I")}

    # ---------------- apply section by section (parallel workers, see parallel.py) ----------------
    for p in PROPS:
        np.lib.format.open_memmap(C.WORK / f"time_{p}.npy", "w+", np.float32, (nil, nxl, nt)).flush()
    for f in ("FAC7", "FAC4"):
        np.lib.format.open_memmap(C.WORK / f"time_{f}.npy", "w+", np.int8, (nil, nxl, nt)).flush()
    state = dict(nil=nil, ils=ils, xls=xls, ts=ts, hs=hs, scale=scale, trends=trends, models=models, wres=wres,
                 best_range=best_range, zones_with_data=zones_with_data, clf=clf, classes=classes,
                 fac_zones=fac_zones, hard=hard)
    from faciesgan_export import parallel
    parallel.run("faciesgan_export.s03_model", state, apply_sections, nil)
    print("done")


def apply_sections(st, sections):
    """Final models -> time cubes for the given inline sections (writes into the memmaps)."""
    ils, xls, ts, hs, scale = st["ils"], st["xls"], st["ts"], st["hs"], st["scale"]
    trends, models, wres, best_range = st["trends"], st["models"], st["wres"], st["best_range"]
    zones_with_data, clf, classes, fac_zones, hard = (st["zones_with_data"], st["clf"], st["classes"],
                                                      st["fac_zones"], st["hard"])
    nil, nxl, nt = len(ils), len(xls), len(ts)
    cubes = {s: np.load(C.WORK / f"seis_{s}.npy", mmap_mode="r") for s in STACKS}
    outs = {p: np.load(C.WORK / f"time_{p}.npy", mmap_mode="r+") for p in PROPS}
    o7 = np.load(C.WORK / "time_FAC7.npy", mmap_mode="r+")
    o4 = np.load(C.WORK / "time_FAC4.npy", mmap_mode="r+")
    jj = np.repeat(np.arange(nxl), nt)
    kk = np.tile(np.arange(nt), nxl)
    xg, _ = R.ilxl_to_xy(0, xls)
    for i in sections:
        zsec, rsec = zone_coords_cube(ts, hs[:, i, :])
        zf, rf = zsec.ravel().astype(np.int64), rsec.ravel()
        tb = (ts[None, :] - hs[0, i, :][:, None]).ravel().astype(np.float32)
        x = np.repeat(xg, nt)
        y = np.full(x.shape, R.ilxl_to_xy(ils[i], 0)[1])
        Tm = np.stack([trends[p](zf, rf, tb, x, y) for p in PROPS], 1)
        Xs = build_X(seismic_features(cubes, scale, i, jj, kk), zf, rf, tb, Tm)
        water = zf == 0
        vals = {}
        for p_i, p in enumerate(PROPS):
            v = Tm[:, p_i] + RES_WEIGHT[p] * models[p].predict(Xs) * np.isin(zf, list(zones_with_data[p]))
            a = best_range.get(p, 0)
            if a > 0:
                v = v + wres[p].correction(zf, rf, x, y, a)[:, 0] * np.isin(zf, list(zones_with_data[p]))
            v[water] = C.WATER[p]
            lo, hi = (0.0, 1.0) if p in ("PHI", "SW", "VSH") else (0.0, 8.0)
            vals[p] = np.clip(v, lo, hi)
        P = clf.predict_proba(Xs)
        a = best_range.get("FAC", 0)
        if a > 0:
            P = P + wres["FAC"].correction(zf, rf, x, y, a)
        f7 = classes[np.argmax(P, 1)].astype(np.int8)
        nofac = ~np.isin(zf, list(fac_zones)) & ~water
        rule = np.where((vals["VSH"] > 0.45) | (vals["PHI"] < 0.10), 13,
                        np.where(vals["VSH"] > 0.30, 7, np.where(vals["SW"] > 0.5, 8, 9)))
        f7[nofac] = rule[nofac]
        f7[water] = 13
        # hard conditioning: measured values at the well cells
        if i in hard:
            g = hard[i]
            cell = g.J.values * nt + g.K.values
            for p in PROPS:
                m = np.isfinite(g[p].values)
                vals[p][cell[m]] = g[p].values[m]
            m = np.isfinite(g.FAC7.values)
            f7[cell[m]] = g.FAC7.values[m].astype(np.int8)
        force_nonreservoir(f7, zf)
        for p in PROPS:
            outs[p][i] = vals[p].reshape(nxl, nt)
        f4 = C.facies7_to_4(f7, vals["SW"])
        f4[water] = 0
        o7[i] = f7.reshape(nxl, nt)
        o4[i] = f4.reshape(nxl, nt)
        if i % 20 == 0:
            print(f"section {i}/{nil}", flush=True)
    for arr in [*outs.values(), o7, o4]:
        arr.flush()


if __name__ == "__main__":
    import sys
    if "--worker" in sys.argv:
        from faciesgan_export import parallel
        parallel.worker_main("faciesgan_export.s03_model", apply_sections)
    elif "--reservoir-only" in sys.argv:
        apply_reservoir_interval()
    else:
        main()
