"""Pipeline configuration (grid, paths, facies scheme)."""

import os as _os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "faciesgan_work"          # intermediate products (time-domain cubes, caches)
OUT = ROOT / "faciesgan_data"           # FaciesGAN-format output (mirrors FaciesGAN-Pytorch/data)

# --- Seismic survey window available in the Petrel project / SEG-Y -------------------
IL_MIN, IL_MAX = 1655, 2610
XL_MIN, XL_MAX = 4028, 6460
T_MIN, T_MAX, T_SI = 1500.0, 5000.0, 2.0          # ms

# --- Output sampling (user choice: decimated 4 x 4 x 2) --------------------------------
IL_STEP = 4
XL_STEP = 4
DT = 4.0                                            # ms, time-domain modelling step
DZ = 5.0                                            # m, depth-domain output step

# --- Horizon grid origin (fitted from 49 well ties, median misfit 4.3 ms) -------------
NHZ_IL0, NHZ_XL0 = 1001, 4001

# --- Horizon source -------------------------------------------------------------------
# Project standard since 23/11/2026 (user decision): ONLY the horizons of the Petrel interpretation
# folder 'Horizontes_Interpretation_LTrace' (project roncador_04-26-resampled_Tiago), exported from
# Petrel into LTRACE_DIR (Earth Vision grid, Petrel/XYZ points or Charisma ASCII; one file per horizon,
# file name starting with the horizon name, e.g. MAzul..., RO330sA_t...; optional mapping.csv
# 'name,file' to resolve ambiguous names). Values are Petrel TWT, which is LTRACE_TWT_SHIFT_MS from the
# internal TWT of this project (internal = petrel - shift); measured 0 ms (23/11/2026).
#   FACIESGAN_HORIZONS=kpsdm14 -> legacy Jason .nhz grids of horizontes_legado_kpsdm14/ (KPSDM-14), only to reproduce
#   earlier runs. Every WORK records the source its framework was built with (WORK/horizon_source.txt,
#   written by s03); later steps (s14) read the horizons of that recorded source.
HORIZON_SOURCE = _os.environ.get("FACIESGAN_HORIZONS", "ltrace").lower()
LTRACE_DIR = Path(_os.environ.get("FACIESGAN_LTRACE_DIR", str(ROOT / "horizontes")))   # copy of E:\Roncador_FaciesGAN_petrelgrid\horizontes_ltrace (+ full FDM)
KPSDM14_DIR = ROOT / "horizontes_legado_kpsdm14"          # archived legacy .nhz (FACIESGAN_HORIZONS=kpsdm14)
LTRACE_TWT_SHIFT_MS = float(_os.environ.get("FACIESGAN_LTRACE_SHIFT", "0"))   # measured 23/11/2026: LTrace values = internal TWT (lag 0 ms on QMarine2012)
# Documented exception (user decision 23/11/2026): the seafloor FDM exported from Petrel covers only ~22 %
# of the grid (IL 1947-2282, XL 4192-5032 Petrel); outside it the legacy FDM_t_SU12_T_pstm_V2_filled.nhz,
# shifted by the median difference on the overlap (-1.91 ms), is used. The completed grid is stored as
# horizontes/FDM (original export: horizontes/_original), so nothing is completed at run time any more;
# horizons listed here would be completed from KPSDM14_DIR at load time.
LTRACE_COMPLETE_WITH_KPSDM14 = ()
# Petrel project numbering (for Charisma exports without X/Y): inline = 1820 + (2532 - il), crossline =
# 3414 + (xl - 4422), il/xl = internal numbering
PETREL_IL0, PETREL_IL_REF, PETREL_XL0, PETREL_XL_REF = 1820, 2532, 3414, 4422

# Structural framework (top -> base), configurable: FACIESGAN_FRAMEWORK / FACIESGAN_FRAMEWORK_FULL
# (comma-separated horizon names of the horizon source). The FIRST horizon must be the seafloor: zone 0
# (above it) is water in the property model and in the depth conversion. Full-coverage horizons are used
# as they are (depth conversion uses only these); partial ones are filled where missing proportionally
# between the nearest full-coverage horizons above and below.
# 23/11/2026 (user decision, 2005 seismic + LTrace horizons): FDM, RO300_t, RO300_b. Before:
# FDM, MAzul, Ksis, RO310_t, RO330sA_t, RO330sA_b, RO330i_t, Macae (full: FDM, MAzul, Ksis, RO330sA_b, Macae).
def _names(var, default):
    v = _os.environ.get(var)
    return [s.strip() for s in v.split(",") if s.strip()] if v else list(default)


# 25/11/2026 (user decision after the s12 blind-well tests): RO330sA_t and RO330sA_b (LTrace) added inside
# RO300 as internal zones (FAC4 76.8 -> 77.5 %, median per well 0.77 -> 0.81, shaly sand recall 20 -> 8 %).
# The depth conversion keeps using FDM / RO300_t / RO300_b only (FRAMEWORK_FULL), as before.
# Branch ksis-macae (26/11/2026): facies modelled from KSis to Macae, as the 2018 Ji-Fi inversion (zones
# KSis -> RO300_t -> RO330sA_t -> RO330sA_b -> RO300_b -> Macae), so the RO200 sands above RO300 and the
# RO400 sands below it are modelled instead of forced to non-reservoir. Depth conversion unchanged.
FRAMEWORK = _names("FACIESGAN_FRAMEWORK", ["FDM", "Ksis", "RO300_t", "RO330sA_t", "RO330sA_b", "RO300_b", "Macae"])
FRAMEWORK_FULL = _names("FACIESGAN_FRAMEWORK_FULL", ["FDM", "RO300_t", "RO300_b"] if "FACIESGAN_FRAMEWORK" not in _os.environ
                        else FRAMEWORK)

# Facies cubes: everything outside this interval is forced to non-reservoir (Ji-Fi 13 above the top,
# 12 below the base -> FaciesGAN class 0). Set to None to disable. Default: top and base = the framework
# horizons below the seafloor (23/11/2026: RO300_t - RO300_b; before: MAzul - Macae).
# Variants without re-modelling (s03.apply_reservoir_interval + s04/s07/s08), via environment:
#   FACIESGAN_INTERVAL="RO310_t,RO330sA_b"   FACIESGAN_OUT=<folder>   FACIESGAN_FAC_SUFFIX="_RO300"
#   (time_FAC7{suffix}.npy / time_FAC4{suffix}.npy are the facies cubes read by s04)
RESERVOIR_INTERVAL = (tuple(_os.environ["FACIESGAN_INTERVAL"].split(",")) if _os.environ.get("FACIESGAN_INTERVAL")
                      else (FRAMEWORK[1], FRAMEWORK[-1]))

# Depth conversion (s04): zones down to this framework horizon are calibrated with well markers only;
# deeper zones (or zones without markers) with checkshots. Marker aliases: framework horizon -> marker
# columns tried in order (marcadores: there is no 'RO300_t' column, RO310_t is the top of the RO300
# sequence, as in s01.MARKER_MAP).
DEPTH_MARKER_BASE = _os.environ.get("FACIESGAN_DEPTH_MARKER_BASE", "RO300_t" if "RO300_t" in FRAMEWORK_FULL
                                    else (FRAMEWORK[1] if len(FRAMEWORK) > 1 else FRAMEWORK[0]))
MARKER_ALIASES = {"RO300_t": ["RO300_t", "RO310_t"]}
FAC_SUFFIX = _os.environ.get("FACIESGAN_FAC_SUFFIX", "")
# --- Grid profile "petrel": same survey as the Petrel project roncador_04-26-resampled_Tiago
# (WORK/petrel_target_grid.json). Internal numbering = original PSDM SEG-Y; Petrel inline =
# 1820 + (2532 - il), Petrel crossline = 3414 + (xl - 4422); nodes within 1.4 m of the Petrel nodes.
# Modelling 1500-4600 ms (depth conversion starts above the seafloor); export crops 2800-4500 ms.
PETREL_GRID = None
if _os.environ.get("FACIESGAN_GRID") == "petrel":
    # KSis-Macae framework merged into main (18/12/2026): products stay in E:\Roncador_FaciesGAN_petrelgrid;
    # the earlier ksis-macae runs live in E:\Roncador_FaciesGAN_ksis (scripts\chain_ksis.ps1 sets FACIESGAN_WORK/OUT)
    WORK = Path(r"E:\Roncador_FaciesGAN_petrelgrid\work")
    OUT = Path(r"E:\Roncador_FaciesGAN_petrelgrid\faciesgan_data")
    IL_MIN, IL_MAX, IL_STEP = 1882, 2532, 1
    XL_MIN, XL_MAX, XL_STEP = 4422, 6442, 2
    T_MAX = 4600.0
    # twt_shift_ms: exported TWT (cubes and horizons) = internal TWT + shift. User decision 23/11/2026:
    # 0 = same time reference as the LTrace horizons (was -12 ms, 16/11/2026, based on the 2012 seismic;
    # the AVA_2005 volumes of the Petrel project are at internal + 9 ms).
    PETREL_GRID = dict(il0=1820, il_ref=2532, il_sign=-1, xl0=3414, xl_ref=4422,
                       x0=413242.5, dx_per_xl=6.25, y0=7566148.0, dy_per_il=12.5, twt=(2800.0, 4500.0),
                       twt_shift_ms=0.0)
if _os.environ.get("FACIESGAN_WORK"):
    WORK = Path(_os.environ["FACIESGAN_WORK"])
if _os.environ.get("FACIESGAN_OUT"):
    OUT = Path(_os.environ["FACIESGAN_OUT"])

# --- Seismic source ---------------------------------------------------------------------
# 23/11/2026 (user decision): the whole process uses the 2005 seismic, AVA_BF001B_2005 angle stacks
# exported from the Petrel project (Petrel numbering, bytes 189/193, 2800-4500 ms at 4 ms, cropped; the
# 0-9 deg stack is not used). 'qmarine2012' = the former QMarine2012 NEAR11/MID22/FAR33 stacks
# (internal numbering, bytes 1/21, 1500-5000 ms at 2 ms), only to reproduce earlier runs.
# twt_shift_ms: file TWT = internal TWT + shift (measured against the LTrace horizons, s02/align check).
SEISMIC_SOURCE = _os.environ.get("FACIESGAN_SEISMIC", "ava2005").lower()
_AVA = Path(r"E:\Roncador\Projeto_Roncador\Roncador\Cropped and resampled\AVA_2005")
SEISMIC = {
    "ava2005": dict(
        stacks={"near": _AVA / "AVA_BF001B_2005_0918", "mid": _AVA / "AVA_BF001B_2005_1827",
                "far": _AVA / "AVA_BF001B_2005_2736"},
        angles={"near": 13.5, "mid": 22.5, "far": 31.5},        # mid-angle of 9-18, 18-27, 27-36 deg
        inv_extra={"near0": _AVA / "AVA_BF001B_2005_0009"}, inv_extra_angles={"near0": 4.5},   # 0-9 deg, inversion only
        numbering="petrel", il_byte=189, xl_byte=193, dt=4.0,
        twt_shift_ms=float(_os.environ.get("FACIESGAN_SEISMIC_SHIFT", "9"))),   # measured 23/11/2026: median lag of 7 LTrace horizons on AVA_2005 = +9 ms
    "qmarine2012": dict(
        stacks={"near": ROOT / "__SEGY2" / "rokDocPSDM_TTI_QMarine2012_NEAR11_t.sgy",
                "mid": ROOT / "__SEGY2" / "rokDocPSDM_TTI_QMarine2012_MID22_t.sgy",
                "far": ROOT / "__SEGY2" / "rokDocPSDM_TTI_QMarine2012_FAR33_t.sgy"},
        angles={"near": 11.0, "mid": 22.0, "far": 33.0},
        numbering="internal", il_byte=1, xl_byte=21, dt=2.0, twt_shift_ms=0.0),
}[SEISMIC_SOURCE]
ANGLE_STACKS = SEISMIC["stacks"]           # near / mid / far: seismic attributes of the facies models (s02/s03/s11)
ANGLES = SEISMIC["angles"]
# Inversion (s09/s10) stacks: 24/11/2026 (user decision) the 0-9 deg AVA_2005 stack is added to the inversion
# only (4 angles); the facies models keep near/mid/far.
INVERSION_STACKS = dict(SEISMIC.get("inv_extra", {}), **ANGLE_STACKS)
INVERSION_ANGLES = dict(SEISMIC.get("inv_extra_angles", {}), **ANGLES)

# --- Well logs ---------------------------------------------------------------------------
LOG_CURVES = {
    "VP": "VP",            # km/s
    "VS": "VS",            # km/s
    "RHO": "RHO",          # g/cm3
    "PHI": "Porosidade",   # fraction
    "SW": "Saturacao",     # fraction
    "VSH": "Argilosidade", # fraction
}
FACIES_CURVES = ["Facies_petrofisica9", "Facies_BayesianClassification3"]  # priority order

# Facies template codes of the Petrel project (the 7 classes of the Jason Ji-Fi template). The well labels
# come from the petrophysical facies log Facies_petrofisica9 (input of the 2018 Ji-Fi inversion), not from
# the Ji-Fi inversion result (Facies_Ji_Fi*), which is never used as a label.
FACIES7 = {2: "areia_conglomeratica", 7: "Shaly_sand", 8: "Brine_sand", 9: "Oil_sand",
           10: "Gas_sand", 12: "LNR", 13: "UNR"}

# FaciesGAN 4-class scheme (NUM_FACIES = 4; palette 0 black, 1 red, 2 blue, 3 green)
FACIES4_NAMES = {0: "nao_reservatorio", 1: "arenito_argiloso", 2: "arenito_agua", 3: "arenito_hc"}
FACIES4_RGB = {0: (0, 0, 0), 1: (255, 0, 0), 2: (0, 0, 255), 3: (0, 255, 0)}

# Display palette for plots/QC (high contrast). Training images keep FACIES4_RGB above.
FACIES4_DISPLAY = {
    0: ("Não-reservatório", "#4d4d4d"),
    1: ("Arenito argiloso", "#ffe119"),
    2: ("Arenito com água", "#4363d8"),
    3: ("Arenito com HC", "#e6194b"),
    4: ("Coluna d'água", "#bfefff"),
}


def facies7_to_4(code, sw=None):
    """Map Ji-Fi code -> FaciesGAN class. Conglomeratic sand split by Sw (0.5)."""
    import numpy as np

    code = np.asarray(code, dtype=float)
    out = np.full(code.shape, -1, dtype=np.int8)
    out[np.isin(code, [12, 13])] = 0
    out[code == 7] = 1
    out[code == 8] = 2
    out[np.isin(code, [9, 10])] = 3
    cg = code == 2
    if sw is None:
        out[cg] = 3
    else:
        sw = np.asarray(sw, dtype=float)
        out[cg & (sw >= 0.5)] = 2
        out[cg & ~(sw >= 0.5)] = 3
    return out


# Water column properties
WATER = {"VP": 1.50, "VS": 0.0, "RHO": 1.03, "PHI": 1.0, "SW": 1.0, "VSH": 0.0}
