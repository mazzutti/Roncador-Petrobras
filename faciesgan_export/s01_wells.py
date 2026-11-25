"""Step 1 - well database: LAS logs + MD -> (X, Y, TVDss) -> TWT.

Sources (one LAS per well, by normalised well key):
  1. wells_jifi/*.las          (Petrel project export, Ji-Fi facies)          - priority
  2. Roncador.zip -> Wells.zip -> pocos_rokdoc_novos/*.las (RokDoc, logs only) - extra wells; also fills
     curves that are completely missing in the Ji-Fi LAS of the same well
  Deviation surveys: Wells.zip/posicoes (RokDoc position sets MD, TVDkb, dX, dY relative to the head).
  Markers: marcadores/bloco_alto.csv + Wells.zip/marcadores (Petrobras codes mapped to the horizons).

Time-depth priority per well:
  1. OpenWorks well-seismic tie table for KPSDM-14 (Tabelas/KPSDM-14 + Wells.zip tables): MD -> TWT
  2. Checkshot (TVDss -> TWT) of the well, else of the nearest checkshot well
Then a residual correction (piecewise linear in MD) is fitted to the well markers vs. the
interpreted horizons (read at the marker XY on the trajectory) when the median misfit exceeds 6 ms.

Facies: Ji-Fi codes where available (FAC7_SRC = 'jifi'). For wells without Ji-Fi, a log-based
classifier (VP, VS, RHO, PHI, SW, VSH -> Ji-Fi code, trained on the Ji-Fi wells) gives derived
facies (FAC7_SRC = 'derived') where VP, VS and RHO are measured.

Output: WORK/wells.parquet (one row per log sample) and WORK/well_heads.csv
"""

from __future__ import annotations

import glob

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from faciesgan_export import config as C
from faciesgan_export import readers as R

TIE_HORIZONS = ["MAzul", "Ksis", "RO210_t", "RO210_b", "RO300_t", "RO310_t", "RO330sA_t", "RO330sA_b"]
RW = C.WORK / "roncador_wells"          # Wells.zip extracted from Roncador.zip
# Petrobras marker codes -> horizon names (matched on 11-17 common wells, median |dz| 1-3 m).
# RO300T = top of RO310 (bloco_alto RO310_t, |dz| 1.5 m); horizon RO300_t equals RO310_t (median 0 ms)
# but covers 69 % of the survey instead of 39 %, so the marker is tied to both.
MARKER_MAP = {"RO210T": ["RO210_t"], "RO210B": ["RO210_b"], "RO300T": ["RO310_t", "RO300_t"], "RO310B": ["RO310_b"]}

ALIASES = {
    "VP": ["VP", "Vp", "Vp_OK", "Vp_DTCO", "Vp_DT", "Vp_DT_COMPRESSIONAL"],
    "VS": ["VS", "Vs", "Vs_OK", "Vs_DTSM", "Vs_calculado_de_VPVS"],
    "RHO": ["RHO", "Rho", "RHOZ", "RHOB", "ZDEN", "RHO8"],
    "PHI": ["Porosidade", "Por", "PHIE", "Porosidade_edit", "PHIE2"],
    "SW": ["Saturacao", "Saturacao_2", "SW", "SWE"],
    "VSH": ["Argilosidade", "VSH", "VSH_2", "VSH_SIGEO", "VSH2", "VCL"],
}
SONIC = {"VP": ["DTCO", "DTC", "DT_COMPRESSIONAL", "DTCF", "DT4P", "DT"],
         "VS": ["DTSM", "DTS", "DTS_ed", "DT_CISALHANTE", "DTSF", "DTS_final"]}
TVD_CURVES = ["Depth_TVDkb", "TVD"]
FAC_FEATS = ["VP", "VS", "RHO", "PHI", "SW", "VSH", "VPVS", "AI"]
# Wells without their own time-depth (no KPSDM-14 table, no checkshot):
#   "checkshot+synthetic" nearest checkshot + synthetic-tie bulk shift applied to the logs (s02b),
#                         searched around the velocity-model prediction  (blind FAC4 test pending)
#   "depth_model"         invert the calibrated velocity model            (blind FAC4 76.6 %)
NO_TD_METHOD = "checkshot+synthetic"


def interp_lin(x, xp, fp):
    """np.interp with linear extrapolation from the end segments."""
    x = np.asarray(x, float)
    y = np.interp(x, xp, fp)
    if len(xp) >= 2:
        lo, hi = x < xp[0], x > xp[-1]
        y[lo] = fp[0] + (x[lo] - xp[0]) * (fp[1] - fp[0]) / (xp[1] - xp[0])
        y[hi] = fp[-1] + (x[hi] - xp[-1]) * (fp[-1] - fp[-2]) / (xp[-1] - xp[-2])
    return y


def horizon_at(h: np.ndarray, il: float, xl: float) -> float:
    r = int(round(il - C.NHZ_IL0))
    c = int(round(xl - C.NHZ_XL0))
    if not (0 <= r < h.shape[0] and 0 <= c < h.shape[1]):
        return np.nan
    win = h[max(r - 2, 0): r + 3, max(c - 2, 0): c + 3]
    return float(np.nanmedian(win)) if np.isfinite(win).any() else np.nan


# ----------------------------------------------------------------------------------------
# Inputs from Wells.zip
# ----------------------------------------------------------------------------------------
def read_positions() -> dict:
    out = {}
    for p in sorted((RW / "posicoes").glob("*.txt")):
        lines = p.read_text(encoding="latin1").splitlines()
        i0 = next(n for n, l in enumerate(lines) if l.startswith("MD"))
        a = np.array([l.split()[:4] for l in lines[i0 + 1:] if l.strip()], float)
        d = pd.DataFrame(a, columns=["MD", "TVDKB", "DX", "DY"]).sort_values("MD").drop_duplicates("MD")
        out[R.well_key(p.stem)] = d
    return out


def read_markers_all() -> dict:
    """well_key -> {horizon: MD}; bloco_alto.csv has priority over the Wells.zip marker files."""
    out = {}
    for f in sorted((RW / "marcadores").glob("*_ok.txt")):
        d = {}
        for l in f.read_text(encoding="latin1").splitlines():
            p = l.split()
            if len(p) == 3 and p[1] in MARKER_MAP:
                for hname in MARKER_MAP[p[1]]:
                    d.setdefault(hname, float(p[2]))
        if d:
            out[R.well_key(f.stem.replace("_ok", ""))] = d
    b = R.read_markers()
    for name, row in b.iterrows():
        k = R.well_key(name)
        if k is None or name.endswith(("cond20wat",)):
            continue
        d = out.setdefault(k, {})
        d.update({c: float(v) for c, v in row.items() if np.isfinite(v)})
        if "RO310_t" in d:
            d.setdefault("RO300_t", d["RO310_t"])
    return out


def read_td_tables_all() -> dict:
    td = R.read_td_tables()
    tdir = next(RW.glob("Tabelas_TxP*"), None)
    if tdir is not None:
        for f in sorted(tdir.iterdir()):
            if f.suffix not in ("", ".txt"):
                continue
            rows = [l.split()[1:4] for l in f.read_text(encoding="latin1").splitlines() if l.startswith("TDP5")]
            if len(rows) < 3:
                continue
            d = pd.DataFrame(np.array(rows, float), columns=["TWT", "MD", "TVDSS"])
            d = d.sort_values("MD").drop_duplicates("MD")
            key = R.well_key(f.name.replace("ok_", "").split("_")[0])
            if key and (key not in td or len(d) > len(td[key])):
                td[key] = d
    return td


def well_sources():
    """key -> (primary LAS header, secondary LAS path or None)."""
    prim, sec = {}, {}
    for f in sorted(glob.glob(str(R.ROOT / "wells_jifi" / "*.las"))):
        h = R.las_header(f)
        k = R.well_key(h.name)
        if k and k not in prim:                    # RJS_513_RJS513.las duplicates RJS_513.las
            prim[k] = h
    for f in sorted((RW / "pocos_rokdoc_novos").glob("*.las")):
        h = R.las_header(f)
        k = R.well_key(h.name)
        if k is None or not np.isfinite(h.x):
            continue
        if k in prim:
            sec.setdefault(k, h.path)
        else:
            prim[k] = h
    return prim, sec


# ----------------------------------------------------------------------------------------
# Logs
# ----------------------------------------------------------------------------------------
def _unit_fix(name, v):
    med = np.nanmedian(v) if np.isfinite(v).any() else np.nan
    if name in ("PHI", "SW", "VSH") and 1.5 < med <= 100:
        return v / 100.0
    if name in ("VP", "VS") and med > 100:
        return v / 1000.0
    if name == "RHO" and med > 100:
        return v / 1000.0
    return v


def read_logs(path) -> pd.DataFrame:
    """Standard curves VP VS RHO PHI SW VSH (+FAC7 raw, TVDKB) indexed by MD."""
    names = R.las_curve_names(path)
    pick = {k: next((a for a in al if a in names), None) for k, al in ALIASES.items()}
    sonic = {k: next((a for a in al if a in names), None) for k, al in SONIC.items() if pick[k] is None}
    fac = [f for f in C.FACIES_CURVES if f in names]
    tvd = next((t for t in TVD_CURVES if t in names), None)
    want = [c for c in [*pick.values(), *sonic.values(), *fac, tvd] if c]
    raw = R.read_las(path, want)
    raw = raw.loc[:, ~raw.columns.duplicated()]
    df = pd.DataFrame(index=raw.index)
    for k in ALIASES:
        if pick[k]:
            df[k] = _unit_fix(k, raw[pick[k]].values)
        elif sonic.get(k):
            dt = raw[sonic[k]].values
            med = np.nanmedian(dt) if np.isfinite(dt).any() else np.nan
            df[k] = (1000.0 / dt) if med > 180 else (304.8 / dt)       # us/m or us/ft -> km/s
        else:
            df[k] = np.nan
    f7 = pd.Series(np.nan, index=raw.index)
    for fc in fac:
        r = raw[fc].round()
        f7 = f7.fillna(r.where(r.isin(list(C.FACIES7))))
    df["FAC7"] = f7.values
    df["TVDKB"] = raw[tvd].values if tvd else np.nan
    df.loc[~df.VP.between(1.3, 7.0), "VP"] = np.nan
    df.loc[~df.VS.between(0.2, 4.0), "VS"] = np.nan
    df.loc[~df.RHO.between(1.0, 3.2), "RHO"] = np.nan
    for k in ("PHI", "SW", "VSH"):
        df.loc[~df[k].between(0.0, 1.0), k] = np.nan
    return df


def fill_from(df, path):
    """Fill curves that are entirely missing in df from a secondary LAS (by MD)."""
    miss = [k for k in ALIASES if df[k].notna().sum() == 0]
    if not miss:
        return df, []
    o = read_logs(path)
    got = []
    for k in miss:
        ok = o[k].notna()
        if ok.sum() > 50:
            md = o.index.values[ok]
            v = np.interp(df.index.values, md, o[k].values[ok], left=np.nan, right=np.nan)
            gap = np.abs(np.interp(df.index.values, md, md) - df.index.values) > 1.0
            v[gap] = np.nan
            df[k] = v
            got.append(k)
    return df, got


# ----------------------------------------------------------------------------------------
# Facies for wells without Ji-Fi
# ----------------------------------------------------------------------------------------
def fac_features(d):
    f = d[["VP", "VS", "RHO", "PHI", "SW", "VSH"]].copy()
    f["VPVS"] = d.VP / d.VS
    f["AI"] = d.VP * d.RHO
    return f[FAC_FEATS].to_numpy(np.float32)


# Feature sets of the log-facies classifier, by priority: (name, features, required logs). Each
# sample uses the first set whose required logs it has; wells without VS (and/or RHO) still get
# facies from the petrophysical logs.
FAC_SETS = [
    ("elastico", FAC_FEATS, ["VP", "VS", "RHO"]),
    ("sem_VS", ["VP", "RHO", "PHI", "SW", "VSH", "AI"], ["VP", "RHO", "VSH", "SW"]),
    ("petrofisico", ["VP", "PHI", "SW", "VSH"], ["VSH", "SW", "PHI"]),
    ("vp_phi", ["VP", "PHI"], ["VP", "PHI"]),            # e.g. RO_079D reservoir (LOWO 4 classes 82.9 %)
]


MIN_PROB_WEAK = 0.7         # min classifier confidence for derived labels in wells that need the vp_phi set
SAND_CODES = [2, 7, 8, 9, 10]
SEAL_M = 5.0                # non-reservoir thickness (m) that separates two sand bodies
FAC_GAP_M = 2.0             # missing-label gap (m) that also separates bodies


def fluid_contact_rule(wells: pd.DataFrame) -> None:
    """Derived labels only: within each continuous sand body (sands separated by < SEAL_M of
    non-reservoir) there is a single hydrocarbon/water contact. The contact is the depth that
    disagrees with the fewest current labels; brine sand (8) above it -> oil sand (9),
    oil/gas sand (9/10) below it -> brine sand (8). Ji-Fi labels are not changed."""
    n_chg, n_body = 0, 0
    for _, g in wells[wells.FAC7_SRC == "derived"].groupby("WELL"):
        g = g.sort_values("TVDSS")
        z, f = g.TVDSS.values, g.FAC7.values
        body = np.zeros(len(g), int)
        b, last_sand, prev_z = 0, None, None
        for k in range(len(g)):
            if prev_z is not None and z[k] - prev_z > FAC_GAP_M:
                b += 1
                last_sand = None
            prev_z = z[k]
            if f[k] in SAND_CODES:
                if last_sand is not None and z[k] - last_sand >= SEAL_M:
                    b += 1
                last_sand = z[k]
            body[k] = b
        new = f.copy()
        for bb in np.unique(body):
            idx = np.nonzero((body == bb) & np.isin(f, [8, 9, 10]))[0]
            if len(idx) == 0:
                continue
            hc = np.isin(f[idx], [9, 10]).astype(int)
            wt = 1 - hc
            # contact after position c: errors = water above + hydrocarbon below
            err = np.concatenate([[0], np.cumsum(wt)]) + (hc.sum() - np.concatenate([[0], np.cumsum(hc)]))
            c = int(np.argmin(err))
            if err[c] == 0:
                continue
            n_body += 1
            above, below = idx[:c], idx[c:]
            new[above[f[above] == 8]] = 9
            new[below[np.isin(f[below], [9, 10])]] = 8
        chg = new != f
        n_chg += int(chg.sum())
        wells.loc[g.index[chg], "FAC7"] = new[chg]
    print(f"fluid-contact rule: {n_chg} derived samples relabelled in {n_body} sand bodies")


def derive_facies(wells: pd.DataFrame) -> pd.DataFrame:
    if "FAC7_SRC" in wells:                                       # re-derivation: keep only Ji-Fi labels
        wells.loc[wells.FAC7_SRC != "jifi", "FAC7"] = np.nan
    wells["FAC7_SRC"] = np.where(wells.FAC7.notna(), "jifi", "")
    wells["FAC7_PROB"] = np.where(wells.FAC7.notna(), 1.0, np.nan)
    F = pd.DataFrame(fac_features(wells), columns=FAC_FEATS, index=wells.index)

    def clf():
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                              min_samples_leaf=40, l2_regularization=1.0, random_state=0)
    has_jifi = set(wells.loc[wells.FAC7.notna(), "WELL"])
    # depth window of the Ji-Fi interpretation (TVDss), facies are only derived inside it
    zlo, zhi = wells.loc[wells.FAC7.notna(), "TVDSS"].quantile([0.01, 0.99]).values
    todo = ~wells.WELL.isin(has_jifi) & wells.TVDSS.between(zlo, zhi)
    rep = {}
    for name, feats, req in FAC_SETS:
        has = wells[req].notna().all(1)
        lab = wells[wells.FAC7.notna() & (wells.FAC7_SRC == "jifi") & has].iloc[::4]   # ~0.5 m spacing
        X, y, g = F.loc[lab.index, feats].to_numpy(), lab.FAC7.values.astype(int), lab.WELL.values
        pred = np.full(len(y), -1)
        for w in np.unique(g):                                    # leave-one-well-out accuracy
            te = g == w
            if te.sum() >= 50:
                pred[te] = clf().fit(X[~te], y[~te]).predict(X[te])
        v = pred >= 0
        sw = lab.SW.values[v]
        acc7 = float((pred[v] == y[v]).mean())
        acc4 = float((C.facies7_to_4(pred[v], sw) == C.facies7_to_4(y[v], sw)).mean())
        tgt = todo & has
        wells_set = sorted(wells.loc[tgt, "WELL"].unique())
        print(f"log-facies '{name}' {feats}: LOWO on {len(np.unique(g))} Ji-Fi wells 7 classes {acc7:.3f}, "
              f"4 classes {acc4:.3f}; applied to {len(wells_set)} wells {wells_set}")
        rep[name] = dict(acc7=acc7, acc4=acc4, wells=wells_set)
        if tgt.any():
            m = clf().fit(X, y)
            P = m.predict_proba(F.loc[tgt, feats].to_numpy())
            wells.loc[tgt, "FAC7"] = m.classes_[P.argmax(1)].astype(float)
            wells.loc[tgt, "FAC7_PROB"] = P.max(1)              # classifier confidence of the derived label
            wells.loc[tgt, "FAC7_SRC"] = "derived_" + name
        todo &= ~tgt
    wells["FAC7_SET"] = np.where(wells.FAC7_SRC.str.startswith("derived_"), wells.FAC7_SRC.str[8:], "")
    wells.loc[wells.FAC7_SRC.str.startswith("derived"), "FAC7_SRC"] = "derived"
    fluid_contact_rule(wells)
    # wells whose derived facies partly rest on VP+PHI only: keep only confident derived labels
    weak = wells.loc[wells.FAC7_SET == "vp_phi", "WELL"].unique()
    drop = wells.WELL.isin(weak) & (wells.FAC7_SRC == "derived") & (wells.FAC7_PROB < MIN_PROB_WEAK)
    wells.loc[drop, ["FAC7", "FAC7_PROB"]] = np.nan
    wells.loc[drop, "FAC7_SRC"] = ""
    print(f"low-confidence (<{MIN_PROB_WEAK}) derived labels dropped in VP+PHI wells {list(weak)}: "
          f"{int(drop.sum())} samples")
    n = wells[wells.FAC7_SRC == "derived"].groupby("WELL").size()
    print(f"derived facies for {len(n)} wells ({int(n.sum())} samples), TVDss {zlo:.0f}-{zhi:.0f} m")
    return wells, rep


# ----------------------------------------------------------------------------------------
def main():
    C.WORK.mkdir(parents=True, exist_ok=True)
    prim, sec = well_sources()
    pos = read_positions()
    mk = read_markers_all()
    avail = set(R.horizon_names())               # configured source (project standard: LTrace)
    hz = {k: R.load_horizon(k) for k in TIE_HORIZONS if k in avail}
    print(f"horizon source {C.HORIZON_SOURCE}: tie horizons {sorted(hz)}"
          + (f"; not available, skipped: {[k for k in TIE_HORIZONS if k not in avail]}" if len(hz) < len(TIE_HORIZONS) else ""))
    td = read_td_tables_all()
    checkshots = {}
    for f in sorted((R.ROOT / "pocos_checkshots").glob("ChkShot_*_ed.csv")):
        name = f.stem[len("ChkShot_"):-len("_ed")]
        k = R.well_key(name)
        if k and k in prim and k not in checkshots:
            checkshots[k] = R.read_checkshot(name)

    def path_of(k, h, md, tvdkb_log):
        """MD -> (X, Y, TVDkb) along the trajectory (vertical when there is no survey)."""
        if k in pos:
            p = pos[k]
            return (h.x + interp_lin(md, p.MD.values, p.DX.values), h.y + interp_lin(md, p.MD.values, p.DY.values),
                    interp_lin(md, p.MD.values, p.TVDKB.values))
        tv = md.astype(float)
        ok = np.isfinite(tvdkb_log)
        if ok.sum() > 10:
            tv = interp_lin(md, md[ok], tvdkb_log[ok])
        return np.full(md.shape, h.x), np.full(md.shape, h.y), tv

    zfile = C.WORK / "depth_of_time_model.npy"
    zmodel = np.load(zfile, mmap_mode="r") if zfile.exists() else None
    axes = np.load(C.WORK / "axes.npy", allow_pickle=True).item()

    def model_twt(il, xl, tvd):
        """TWT of each sample from the calibrated depth model (None when s04 has not run yet)."""
        if zmodel is None:
            return None
        ii = np.clip(np.rint((il - axes["il"][0]) / C.IL_STEP).astype(int), 0, len(axes["il"]) - 1)
        jj = np.clip(np.rint((xl - axes["xl"][0]) / C.XL_STEP).astype(int), 0, len(axes["xl"]) - 1)
        out = np.empty(len(tvd))
        for (a, b), idx in pd.Series(np.arange(len(tvd))).groupby([ii, jj]):
            out[idx.values] = interp_lin(tvd[idx.values], np.asarray(zmodel[a, b], float), axes["t"])
        return out

    # systematic bias of the KPSDM-14 tie tables vs. the interpreted horizons (markers)
    res = []
    for k, h in prim.items():
        if k not in td or k not in mk:
            continue
        t = td[k]
        for name, md_m in mk[k].items():
            if name in hz:
                x, y, _ = path_of(k, h, np.array([md_m]), np.array([np.nan]))
                th = horizon_at(hz[name], *R.xy_to_ilxl(x[0], y[0]))
                if np.isfinite(th):
                    res.append(th - interp_lin([md_m], t.MD.values, t.TWT.values)[0])
    td_bias = float(np.median(res)) if res else 0.0
    print(f"KPSDM-14 tie tables vs horizons: median residual {td_bias:.1f} ms (n={len(res)})")

    rows, frames = [], []
    for k, h in sorted(prim.items(), key=lambda kv: kv[1].name):
        df = read_logs(h.path)
        filled = []
        if k in sec:
            df, filled = fill_from(df, sec[k])
        df = df.dropna(how="all", subset=list(ALIASES) + ["FAC7"])
        if len(df) < 50:
            continue
        md = df.index.values.astype(float)
        x, y, tvdkb = path_of(k, h, md, df.TVDKB.values)
        tvd = tvdkb - h.kb
        il, xl = R.xy_to_ilxl(x, y)

        # ---------------- time-depth ----------------
        # TDX marks samples whose time-depth is extrapolated beyond the measured table/checkshot range
        zmod_twt = model_twt(il, xl, tvd)
        if k in td:
            t = td[k]
            src = "KPSDM14_tie"
            twt_of_md = lambda m, t=t: interp_lin(np.asarray(m, float), t.MD.values, t.TWT.values)  # noqa: E731
            tdx = (md > t.MD.max() + 50) | (md < t.MD.min() - 50)
        elif k in checkshots:
            src, cs = "checkshot", checkshots[k]
            twt_of_md = lambda m, cs=cs, md=md, tvd=tvd: interp_lin(  # noqa: E731
                interp_lin(np.asarray(m, float), md, tvd), cs.TVDss.values, cs.Time.values)
            tdx = (tvd > cs.TVDss.max() + 50) | (tvd < cs.TVDss.min() - 50)
        elif zmod_twt is not None and NO_TD_METHOD == "depth_model":
            # no own time-depth: invert the calibrated velocity model (depth_of_time_model.npy from s04)
            # along the well path; a neighbour's checkshot ignores the lateral change of water depth and
            # overburden velocity (errors up to ~100 m were measured)
            src = "depth_model"
            twt_of_md = lambda m, md=md, tw=zmod_twt: interp_lin(np.asarray(m, float), md, tw)  # noqa: E731
            tdx = np.zeros(md.shape, bool)
        else:
            # nearest checkshot; s02b then shifts it by the synthetic tie, searched around the offset
            # predicted by the velocity model (column TWT_MODEL), and applies the shift to the logs
            d2 = {kk: (prim[kk].x - h.x) ** 2 + (prim[kk].y - h.y) ** 2 for kk in checkshots}
            kk = min(d2, key=d2.get)
            src, cs = "checkshot:" + prim[kk].name, checkshots[kk]
            twt_of_md = lambda m, cs=cs, md=md, tvd=tvd: interp_lin(  # noqa: E731
                interp_lin(np.asarray(m, float), md, tvd), cs.TVDss.values, cs.Time.values)
            tdx = (tvd > cs.TVDss.max() + 50) | (tvd < cs.TVDss.min() - 50)

        # ---------------- tie to horizons via markers (horizon read at the marker XY) ----------------
        ties = []
        for name, m in mk.get(k, {}).items():
            if name in hz and md.min() - 300 < m < md.max() + 300:
                xm, ym, _ = path_of(k, h, np.array([m]), np.array([np.nan]))
                th = horizon_at(hz[name], *R.xy_to_ilxl(xm[0], ym[0]))
                if np.isfinite(th):
                    ties.append((m, th - float(twt_of_md([m])[0])))
        ties = np.array(sorted(ties)) if ties else np.zeros((0, 2))
        misfit0 = float(np.median(np.abs(ties[:, 1]))) if len(ties) else np.nan
        twt = twt_of_md(md)
        if len(ties) and misfit0 > 6.0:
            twt = twt + np.interp(md, ties[:, 0], ties[:, 1])     # constant beyond end ties
            src += "+horizon_tie"
        elif not len(ties) and src == "KPSDM14_tie":
            twt = twt + td_bias
            src += f"{td_bias:+.1f}ms"

        df = df.drop(columns=["TVDKB"]).reset_index(drop=True)
        df["TDX"] = tdx
        df["TWT_MODEL"] = zmod_twt if zmod_twt is not None else np.nan
        for c_, v_ in (("IL", il), ("XL", xl), ("Y", y), ("X", x), ("TWT", twt), ("TVDSS", tvd), ("MD", md)):
            df.insert(0, c_, v_)
        name = h.name if h.path.parent.name == "wells_jifi" else f"{k[0]}_{k[1]:03d}{k[2]}" if k[1] < 100 \
            else f"{k[0]}_{k[1]}{k[2]}"
        df.insert(0, "WELL", name)
        frames.append(df)
        res_z = df[df.TVDSS.between(2600, 3300)]
        rz = res_z if len(res_z) else df
        inside = (C.IL_MIN - 2 <= rz.IL.median() <= C.IL_MAX + 2) and (C.XL_MIN - 2 <= rz.XL.median() <= C.XL_MAX + 2)
        rows.append(dict(well=name, x=h.x, y=h.y, kb=h.kb, il=float(R.xy_to_ilxl(h.x, h.y)[0]),
                         xl=float(R.xy_to_ilxl(h.x, h.y)[1]),
                         x_res=float(rz.X.median()), y_res=float(rz.Y.median()),
                         il_res=float(rz.IL.median()), xl_res=float(rz.XL.median()),
                         offset_res_m=float(np.hypot(rz.X.median() - h.x, rz.Y.median() - h.y)),
                         trajectory=k in pos, inside=bool(inside),
                         source=h.path.parent.name, filled="+".join(filled), td_source=src,
                         checkshot=prim[k].name if k in checkshots else "",
                         n_ties=len(ties), tie_misfit_ms=misfit0, n=len(df)))
        print(f"{name:13s} n={len(df):6d} {src:34s} ties={len(ties)} misfit={misfit0:5.1f} ms "
              f"off={rows[-1]['offset_res_m']:5.0f} m in={inside!s:5s} "
              + " ".join(f"{c}={int(df[c].notna().sum())}" for c in ["VP", "VS", "RHO", "PHI", "SW", "VSH", "FAC7"])
              + (f" filled:{rows[-1]['filled']}" if filled else ""), flush=True)

    wells = pd.concat(frames, ignore_index=True)
    save_with_facies(wells, pd.DataFrame(rows))


def save_with_facies(wells, heads):
    wells, _ = derive_facies(wells)
    wells.to_parquet(C.WORK / "wells.parquet")
    heads["facies"] = heads.well.map(wells.groupby("WELL").FAC7_SRC.agg(
        lambda s: "jifi" if (s == "jifi").any() else "derived" if (s == "derived").any() else ""))
    heads.to_csv(C.WORK / "well_heads.csv", index=False)
    print(f"saved {C.WORK / 'wells.parquet'} {wells.shape}; wells {len(heads)} "
          f"(inside cube {int(heads.inside.sum())}, Ji-Fi {int((heads.facies == 'jifi').sum())}, "
          f"derived {int((heads.facies == 'derived').sum())})")


if __name__ == "__main__":
    import sys
    if "--facies-only" in sys.argv:          # re-derive facies on the existing well database only
        save_with_facies(pd.read_parquet(C.WORK / "wells.parquet"), pd.read_csv(C.WORK / "well_heads.csv"))
    else:
        main()
