"""Readers for the Roncador Petrel project and its companion data.

Data sources (all relative to the project root):
  ProjetoPetrel/RoncadorPetrobras.ptd/Data.ptd  SQLite store (well logs, trajectories, seismic geometry)
  __SEGY2/*.sgy                                 angle stacks (TWT, 1500-5000 ms, 2 ms)
  horizontes/                                   horizons (project standard, config.LTRACE_DIR): Petrel folder
                                                Horizontes_Interpretation_LTrace exported as CPS-3 (+ full FDM)
  horizontes_legado_kpsdm14/*.nhz               legacy Jason horizon grids (KPSDM-14), FACIESGAN_HORIZONS=kpsdm14
  wells_jifi/*.las                              well logs (Vp, Vs, Rho, Porosidade, Eletrofacies, ...)
  pocos_checkshots/ChkShot_*_ed.csv             time-depth (TWT ms vs TVDss m)
  marcadores/bloco_alto.csv                     well tops (MD m)
"""

from __future__ import annotations

import re
import sqlite3
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# --------------------------------------------------------------------------------------
# Seismic survey geometry (fitted from SEG-Y trace headers, residual < 0.6 m)
#   X = X0 + DX * XL ;  Y = Y0 + DY * IL       (survey is not rotated)
# --------------------------------------------------------------------------------------
X0, DX = 385603.6, 6.25
Y0, DY = 7597797.75, -12.5


def xy_to_ilxl(x, y):
    return (np.asarray(y) - Y0) / DY, (np.asarray(x) - X0) / DX


def ilxl_to_xy(il, xl):
    return X0 + DX * np.asarray(xl), Y0 + DY * np.asarray(il)


# --------------------------------------------------------------------------------------
# Petrel project (.pet / Data.ptd / Model.ptd)
# --------------------------------------------------------------------------------------
def lz4_envelope(raw: bytes) -> bytes:
    """Decode a Petrel 'LZ4\\x01' envelope: repeated [u32 csize][u32 opaque][raw lz4 block]."""
    import lz4.block

    off = raw.find(b"LZ4\x01")
    if off < 0:
        return raw
    off += 4
    out = []
    while off + 8 <= len(raw):
        (csz,) = struct.unpack("<I", raw[off : off + 4])
        if csz == 0 or off + 8 + csz > len(raw):
            break
        block = raw[off + 8 : off + 8 + csz]
        bound = max(1 << 16, csz * 8)
        while True:
            try:
                out.append(lz4.block.decompress(block, uncompressed_size=bound))
                break
            except lz4.block.LZ4BlockError:
                if bound > (1 << 30):
                    raise
                bound *= 4
        off += 8 + csz
    return b"".join(out)


class PetrelStore:
    """Read-only access to the Petrel Data.ptd SQLite store."""

    def __init__(self, ptd_dir: Path = ROOT / "ProjetoPetrel" / "RoncadorPetrobras.ptd"):
        self.path = Path(ptd_dir) / "Data.ptd"
        self.con = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)

    def inventory(self) -> pd.DataFrame:
        return pd.read_sql(
            "select data_pk, droid, name, version, blob_type from data", self.con
        )

    def blob(self, pk: int) -> bytes:
        parts = self.con.execute(
            "select blob_data from blob_parts where data_fk=? order by part", (pk,)
        ).fetchall()
        return b"".join(p[0] for p in parts)


# --------------------------------------------------------------------------------------
# Horizons (.nhz, Jason binary). Layout found by inspection:
#   80-byte directory records; section '1_H' = row offsets (u32 BE, 3527 per row);
#   data section at byte 53073952 = 1796 x 3527 float64 big-endian, null = -999.25
#   Rows/cols map to IL/XL with the origin fitted in `fit_horizon_origin`.
# --------------------------------------------------------------------------------------
NHZ_SHAPE = (1796, 3527)
NHZ_NULL = -999.25


def read_nhz(path: Path) -> np.ndarray:
    raw = Path(path).read_bytes()
    n = NHZ_SHAPE[0] * NHZ_SHAPE[1]
    data = np.frombuffer(raw[len(raw) - 8 * n :], ">f8").reshape(NHZ_SHAPE).astype(np.float64)
    data[data == NHZ_NULL] = np.nan
    return data


# Legacy source 'kpsdm14' (FACIESGAN_HORIZONS=kpsdm14 only). The project standard is 'ltrace': the
# Petrel folder Horizontes_Interpretation_LTrace exported to config.LTRACE_DIR (see config.py).
KPSDM14_FILES = {
    "FDM": "FDM_t_SU12_T_pstm_V2_filled.nhz",
    "MAzul": "MAzul_t_U452_T_KPSDM_suavizado2_ed_filled.nhz",
    "Ksis": "KSis_t_HRQ3_T_KPSDM_2014_Interp-final_ed_filled.nhz",
    "RO210_t": "RO210_t_MERGE_T_KPSDM-14_ed_filled.nhz",
    "RO210_b": "RO210_b_MERGE_T_KPSDM-14_ed_filled.nhz",
    "RO300_t": "RO300_t_U452_T_KPSDM-14_interp-final_ed_filled.nhz",
    "RO300_b": "RO300_b_UT8Y_T_KPSDM-14_Interp-final_filled.nhz",
    "RO310_t": "RO310_t_U452_T_KPSDM-14_interp-final_filled.nhz",
    "RO320_b": "RO320_b_UT8Y_T_KPSDM-14_interp-final_geral_filled.nhz",
    "RO330sA_t": "RO330sA_t_U452_T_KPSDM-14_interp-final_merge-320b-CWC3_filled.nhz",
    "RO330sA_i": "RO330sA_i_UT8Y_T_KPSDM-14_horiz3-interp-final_geral_filled.nhz",
    "RO330sA_b": "RO330sA_b_UT8Y_T_KPSDM-14_InterpFinal_filled.nhz",
    "RO330i_t": "RO330i_t_UT8Y_T_KPSDM-14_interp-final_filled.nhz",
    "RO430_t": "RO430_t_filled.nhz",
    "RO430_b": "RO430_b_filled.nhz",
    "Macae": "Macae_t_U452_T-KPSDM-14_interp-final_ed_filled.nhz",
}


HORIZON_CANON = list(KPSDM14_FILES)          # canonical horizon names used by the code
_NULLS = (-999.25, -999.0, -99999.0, 1e30, -1e30)


def _cfg():
    from faciesgan_export import config as C
    return C


def work_horizon_source(work: Path | None = None) -> str:
    """Source the framework of a WORK folder was built with (WORK/horizon_source.txt, written by s03);
    falls back to the configured source."""
    f = Path(work or _cfg().WORK) / "horizon_source.txt"
    return f.read_text(encoding="utf-8").strip().lower() if f.exists() else _cfg().HORIZON_SOURCE


def _ltrace_files() -> dict:
    """{horizon name: file} in LTRACE_DIR. Canonical names are matched by file-name prefix (case
    insensitive, followed by '_', '-', ' ', '.' or the end); other files keep their own stem as name.
    mapping.csv (name,file) overrides. Ambiguous matches are an error."""
    d = _cfg().LTRACE_DIR
    if not d.is_dir():
        raise FileNotFoundError(f"LTrace horizon folder not found: {d} (export the Petrel folder "
                                "Horizontes_Interpretation_LTrace there)")
    files = [p for p in sorted(d.iterdir()) if p.is_file() and p.name.lower() != "mapping.csv"
             and not p.name.startswith(("_", ".")) and not p.name.upper().startswith(("LEIAME", "README"))]
    out, amb = {}, {}
    for p in files:
        stem = p.name.lower()
        hit = [c for c in HORIZON_CANON
               if stem == c.lower() or re.match(re.escape(c.lower()) + r"[_\-. ]", stem)]
        hit = [c for c in hit if len(c) == max(len(h) for h in hit)]     # longest match (RO330sA_t vs RO330)
        name = hit[0] if hit else p.stem
        if name in out:
            amb.setdefault(name, [out[name].name]).append(p.name)
        out[name] = p
    m = d / "mapping.csv"
    if m.exists():
        for _, r in pd.read_csv(m).iterrows():
            out[str(r["name"]).strip()] = d / str(r["file"]).strip()
            amb.pop(str(r["name"]).strip(), None)
    if amb:
        raise ValueError(f"ambiguous LTrace horizon files {amb}: add {m} with columns name,file")
    return out


def horizon_names(source: str | None = None) -> list[str]:
    """Horizons available in a source (canonical names first, in stratigraphic order)."""
    source = (source or _cfg().HORIZON_SOURCE).lower()
    if source == "kpsdm14":
        return list(KPSDM14_FILES)
    if source == "ltrace":
        f = _ltrace_files()
        return [c for c in HORIZON_CANON if c in f] + sorted(n for n in f if n not in HORIZON_CANON)
    raise ValueError(f"unknown horizon source {source!r} (ltrace | kpsdm14)")


def read_cps3(path: Path) -> pd.DataFrame:
    """CPS-3 ASCII grid (Petrel 'CPS-3 grid' export, first line 'FSASCI'): FSLIMI xmin xmax ymin ymax,
    FSNROW nrow ncol, FSXINC dx dy; values in COLUMN order (one column per x, from xmin), each column
    from ymax down to ymin (checked against the KPSDM-14 grids: 1.5-3 ms MAD; row order gives ~90 ms).
    Null = the value given in FSASCI (e.g. 0.1E+31). Returns columns x, y, t of the non-null nodes."""
    hdr, vals = {}, []
    with open(path, "r", errors="ignore") as fh:
        for line in fh:
            if line.startswith(("FS", "->")):
                k = line.split()
                hdr[k[0]] = k[1:]
            elif line.strip():
                vals.append(line)
    xmin, xmax, ymin, ymax = map(float, hdr["FSLIMI"][:4])
    nr, nc = map(int, hdr["FSNROW"][:2])
    dx, dy = map(float, hdr["FSXINC"][:2])
    z = np.array(" ".join(vals).split(), float)
    if z.size != nr * nc:
        raise ValueError(f"{path}: {z.size} values, expected {nr} x {nc}")
    null = float(hdr["FSASCI"][4]) if len(hdr.get("FSASCI", [])) > 4 else 1e30
    z[np.abs(z) >= 0.99 * abs(null)] = np.nan
    G = z.reshape(nc, nr).T                                    # (row = y from ymax, col = x from xmin)
    X, Y = np.meshgrid(xmin + dx * np.arange(nc), ymax - dy * np.arange(nr))
    ok = np.isfinite(G)
    return pd.DataFrame({"x": X[ok], "y": Y[ok], "t": np.abs(G[ok])})


def read_horizon_points(path: Path) -> pd.DataFrame:
    """Columns x, y, t (and il, xl for Charisma) from an ASCII horizon export: CPS-3 grid (see read_cps3),
    Charisma ('INLINE :' il xl
    x y z), Earth Vision grid / Petrel points / plain XYZ (first three numeric columns x y z; '#', '!',
    BEGIN/END HEADER blocks and text lines skipped). t = |z| (Petrel time is negative), null values removed."""
    with open(path, "r", errors="ignore") as fh:
        first = fh.readline()
    if first.startswith("FSASCI"):
        return read_cps3(path)
    rows, char = [], False
    in_header = False
    num = re.compile(r"[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?")
    with open(path, "r", errors="ignore") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            u = s.upper()
            if u.startswith("BEGIN HEADER"):
                in_header = True
                continue
            if u.startswith("END HEADER"):
                in_header = False
                continue
            if in_header or s[0] in "#!@":
                continue
            if u.startswith("INLINE"):
                v = [float(a) for a in num.findall(s)]
                if len(v) >= 5:
                    char = True
                    rows.append(v[:5])
                continue
            tok = s.replace(",", " ").split()
            try:
                v = [float(a) for a in tok[:3]]
            except ValueError:
                continue
            if len(v) == 3:
                rows.append(v)
    if not rows:
        raise ValueError(f"no horizon points read from {path}")
    a = np.asarray(rows, float)
    df = (pd.DataFrame(a, columns=["il", "xl", "x", "y", "t"]) if char
          else pd.DataFrame(a, columns=["x", "y", "t"]))
    if not char and df.x.median() > 1e6 > df.y.median():       # Y X Z order
        df[["x", "y"]] = df[["y", "x"]].values
    bad = np.zeros(len(df), bool)
    for nv in _NULLS:
        bad |= np.isclose(df.t.values, nv)
    df = df[~bad & np.isfinite(df.t.values)].copy()
    df["t"] = df.t.abs()
    if df.t.median() < 20:                                      # seconds -> ms
        df["t"] *= 1000.0
    return df


def _grid_points(df: pd.DataFrame) -> np.ndarray:
    """Points -> NHZ grid (internal numbering, TWT internal ms): cell mean, gaps of <= 2 cells closed by
    nearest neighbour (exports decimated in inline/crossline); no extrapolation beyond that."""
    from scipy import ndimage
    C = _cfg()
    if {"x", "y"} <= set(df.columns) and df.x.abs().max() > 1000:
        il, xl = xy_to_ilxl(df.x.values, df.y.values)
    else:                                                       # Petrel numbering -> internal
        il = C.PETREL_IL_REF - (df.il.values - C.PETREL_IL0)
        xl = C.PETREL_XL_REF + (df.xl.values - C.PETREL_XL0)
    r = np.rint(il - C.NHZ_IL0).astype(int)
    c = np.rint(xl - C.NHZ_XL0).astype(int)
    ok = (r >= 0) & (r < NHZ_SHAPE[0]) & (c >= 0) & (c < NHZ_SHAPE[1])
    t = df.t.values[ok] - C.LTRACE_TWT_SHIFT_MS                 # petrel TWT -> internal TWT
    k = r[ok] * NHZ_SHAPE[1] + c[ok]
    n = np.bincount(k, minlength=NHZ_SHAPE[0] * NHZ_SHAPE[1])
    s = np.bincount(k, weights=t, minlength=NHZ_SHAPE[0] * NHZ_SHAPE[1])
    h = np.where(n > 0, s / np.maximum(n, 1), np.nan).reshape(NHZ_SHAPE)
    m = np.isfinite(h)
    if m.any() and not m.all():
        dist, idx = ndimage.distance_transform_edt(~m, return_indices=True)
        h = np.where(m | (dist <= 2.0), h[idx[0], idx[1]], np.nan)
    return h


def load_horizon(name: str, source: str | None = None) -> np.ndarray:
    """Horizon `name` on the NHZ grid (rows il - NHZ_IL0, cols xl - NHZ_XL0), internal TWT ms, NaN where
    not interpreted. source: 'ltrace' (default, project standard) or 'kpsdm14' (legacy)."""
    source = (source or _cfg().HORIZON_SOURCE).lower()
    if source == "kpsdm14":
        return read_nhz(_cfg().KPSDM14_DIR / KPSDM14_FILES[name])
    if source != "ltrace":
        raise ValueError(f"unknown horizon source {source!r} (ltrace | kpsdm14)")
    files = _ltrace_files()
    if name not in files:
        raise KeyError(f"horizon {name!r} is not in the LTrace folder {_cfg().LTRACE_DIR} "
                       f"(available: {sorted(files)}); export it or add it to mapping.csv")
    p = files[name]
    C = _cfg()
    cache = p.parent / "_cache" / f"{p.name}.{C.LTRACE_TWT_SHIFT_MS:+g}ms.npy"
    if cache.exists() and cache.stat().st_mtime >= p.stat().st_mtime:
        h = np.load(cache)
    else:
        h = _grid_points(read_horizon_points(p))
        cache.parent.mkdir(exist_ok=True)
        np.save(cache, h)
    if name in C.LTRACE_COMPLETE_WITH_KPSDM14 and not np.isfinite(h).all():
        h = _complete_with_legacy(name, h)
    return h


def _complete_with_legacy(name: str, h: np.ndarray) -> np.ndarray:
    """Fill the cells without LTrace data with the legacy KPSDM-14 grid shifted by the median difference
    on the overlap (documented exception, config.LTRACE_COMPLETE_WITH_KPSDM14)."""
    leg = read_nhz(_cfg().KPSDM14_DIR / KPSDM14_FILES[name])
    both = np.isfinite(h) & np.isfinite(leg)
    if not both.any():
        raise ValueError(f"{name}: no overlap between the LTrace and the legacy grid")
    off = float(np.median(h[both] - leg[both]))
    fill = ~np.isfinite(h) & np.isfinite(leg)
    print(f"  {name}: LTrace on {np.isfinite(h).mean() * 100:.0f}% of the horizon grid, completed with the "
          f"legacy {KPSDM14_FILES[name]} on {fill.mean() * 100:.0f}% (shift {off:+.2f} ms, median on the overlap)",
          flush=True)
    return np.where(fill, leg + off, h)


# --------------------------------------------------------------------------------------
# Wells
# --------------------------------------------------------------------------------------
@dataclass
class WellHeader:
    name: str
    x: float
    y: float
    kb: float
    path: Path


def las_header(path: Path) -> WellHeader:
    txt = Path(path).open("rb").read(20000).decode("latin1")

    def g(k):
        m = re.search(rf"^{k}\s*\.\S*\s+(\S+)", txt, re.M)
        return m.group(1) if m else None

    num = lambda s: float(s.replace(",", ".")) if s else np.nan  # noqa: E731
    return WellHeader(g("WELL") or Path(path).stem, num(g("XWELL")), num(g("YWELL")), num(g("EDF")), Path(path))


def las_curve_names(path: Path) -> list[str]:
    names, inside = [], False
    with Path(path).open("r", encoding="latin1") as f:
        for line in f:
            if line.startswith("~C"):
                inside = True
                continue
            if inside:
                if line.startswith("~"):
                    break
                if line.strip() and not line.startswith("#"):
                    names.append(line.split(".")[0].strip())
    return names


def read_las(path: Path, curves: list[str], decimate: int = 1) -> pd.DataFrame:
    """Fast LAS 2.0 reader (wrap=NO) for selected curves. Returns DataFrame indexed by MD."""
    names = las_curve_names(path)
    null = -999.25
    with Path(path).open("r", encoding="latin1") as f:
        for line in f:
            m = re.match(r"^NULL\s*\.\s*(\S+)", line)
            if m:
                null = float(m.group(1))
            if line.startswith("~A"):
                break
        cols = sorted({0, *(names.index(c) for c in curves if c in names)})
        df = pd.read_csv(
            f, sep=r"\s+", header=None, usecols=cols, engine="c", dtype=np.float64,
            skiprows=(lambda i: i % decimate != 0) if decimate > 1 else None,
        )
    df.columns = [names[c] for c in cols]
    df = df.replace(null, np.nan).set_index(names[0])
    return df


def read_jason_table(path: Path) -> pd.DataFrame:
    """Jason CSV/TSV export: '*' comments, names, types, units, counts, data."""
    lines = [l for l in Path(path).read_text(encoding="latin1").splitlines() if not l.startswith("*")]
    sep = "\t" if "\t" in lines[0] else ","
    names = [n.strip().strip('"') for n in lines[0].split(sep)]
    rows = [[float(v) for v in l.split(sep)] for l in lines[4:] if l.strip()]
    df = pd.DataFrame(rows, columns=names)
    return df.replace(-9999.99, np.nan)


def read_checkshot(well: str) -> pd.DataFrame | None:
    cands = [ROOT / "pocos_checkshots" / f"ChkShot_{well}_ed.csv"]
    for c in cands:
        if c.exists():
            d = read_jason_table(c).dropna()
            d = d.sort_values("TVDss").drop_duplicates("TVDss")
            return d[["Time", "TVDss"]]
    return None


def well_key(name: str):
    """Normalise well names: 'RO_06A', '9RO6A', '3RO4', 'RO_082_teste', '1RJS513' -> ('RO', 6, 'A')."""
    m = re.search(r"(RJS|RO)[_\- ]*0*(\d+)([A-Z]*)", (name or "").upper())
    return (m.group(1), int(m.group(2)), m.group(3)) if m else None


def read_td_tables() -> dict:
    """OpenWorks well-seismic tie tables (Tabelas/KPSDM-14): TWT [ms], MDKB [m], TVDMSL [m]."""
    out = {}
    files = sorted((ROOT / "Tabelas" / "KPSDM-14").glob("*WSF_KPSDM14*"))
    files += sorted((ROOT / "Tabelas" / "KPSDM-14" / "B_Baixo").glob("*WSF_KPSDM14*"))
    for f in files:
        if f.suffix not in ("", ".txt"):
            continue
        rows = [l.split()[1:4] for l in f.read_text(encoding="latin1").splitlines()
                if l.startswith("TDP5")]
        if len(rows) < 3:
            continue
        d = pd.DataFrame(np.array(rows, float), columns=["TWT", "MD", "TVDSS"])
        d = d.sort_values("MD").drop_duplicates("MD")
        key = well_key(f.name.split("_")[0])
        if key and (key not in out or len(d) > len(out[key])):
            out[key] = d
    return out


def read_markers() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "marcadores" / "bloco_alto.csv", index_col=0)
    df.columns = [c.replace(" [m]", "") for c in df.columns]
    return df.apply(pd.to_numeric, errors="coerce")
