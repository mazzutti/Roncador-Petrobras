"""Step 6 - run Petrel Object modelling realisations and bring them back to the FaciesGAN format.

  --make-job --seeds 1-10 [--workflow FaciesGAN_ObjectModeling]
        writes WORK/objects/job_run.json; then:
        .venv/Scripts/python.exe petrel_bridge/run_petrel_qc.py --job faciesgan_work/objects/job_run.json
  --import [--main SEED]
        maps every WORK/objects/realizations/objects_seed*.u8 (flattened strat box) back to the
        time grid (zones Ksis->RO330sA_b->Macae). Object codes 0 background, 1 lobe fringe,
        2 lobe sand, 3 conglomeratic lobe base. FaciesGAN 4 classes: 0->0, 1->1, sand (2,3) -> HC (3)
        where modelled Sw < 0.5, else brine (2). Outside the reservoir interval the seismic-guided
        facies are kept. Converts to depth and writes OUT/facies/realizations/seed<N>/
        {facies4.npz, facies_images.npz, facies_objects.npz (raw object codes, 255 = outside)}.
        --main SEED also replaces OUT/facies/facies_images.npz, OUT/facies4.npz and cubes/fac4.npy.
"""

from __future__ import annotations

import argparse
import json
import re

import numpy as np

from faciesgan_export import config as C
from faciesgan_export.s04_depth_export import save_sections, to_depth
from faciesgan_export.s05_objects_prep import OBJ_PROJECT, obj_horizons, strat_k_time

OBJ = C.WORK / "objects"


def parse_seeds(s: str):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def make_job(seeds, workflow):
    job = dict(action="run_workflow", project=str(C.ROOT / "ProjetoPetrel" / f"{OBJ_PROJECT}.pet"),
               log=str(OBJ / "bridge_run.log"), workflow=workflow, grid="FaciesGAN_StratBox",
               facies_property="FAC_objects", seeds=seeds, out_dir=str(OBJ / "realizations"), save=False)
    (OBJ / "job_run.json").write_text(json.dumps(job, indent=1))
    print("job:", OBJ / "job_run.json")


def objects_to_time(obj, hs, ts, fac4_t, sw_t):
    """Returns (FaciesGAN 4-class cube, raw object-code cube with 255 outside the interval)."""
    nil, nxl, nk = obj.shape
    out = np.array(fac4_t, dtype=np.int8, copy=True)
    raw = np.full(out.shape, 255, np.uint8)
    htop, hmid, hbase = obj_horizons(hs)
    for i in range(nil):
        ks = strat_k_time(ts[None, :], htop[i][:, None], hmid[i][:, None], hbase[i][:, None])
        sel = ks >= 0
        if not sel.any():
            continue
        k = np.where(sel, ks, 0)
        code = np.take_along_axis(obj[i], k, 1)                   # (nxl, nt)
        sand = np.isin(code, (2, 3))
        f = np.where(code == 0, 0, np.where(code == 1, 1, np.where(sw_t[i] < 0.5, 3, 2))).astype(np.int8)
        valid = sel & (code != 255)
        f[valid & sand & ~np.isfinite(sw_t[i])] = 2
        out[i][valid] = f[valid]
        raw[i][valid] = code[valid]
    return out, raw


def import_all(main_seed):
    strat = json.loads((OBJ / "strat.json").read_text())
    nil, nxl, nk = strat["shape"]
    ax = np.load(C.WORK / "axes.npy", allow_pickle=True).item()
    ts = ax["t"]
    hs = np.load(C.WORK / "framework.npz")["horizons"]
    fac4_t = np.load(C.WORK / "time_FAC4.npy", mmap_mode="r")
    sw_t = np.load(C.WORK / "time_SW.npy", mmap_mode="r")
    Z = np.load(C.WORK / "depth_of_time.npy", mmap_mode="r")
    geom = json.loads((C.OUT / "geometry.json").read_text())
    z = geom["z_tvdss_m"]
    zg = z["start"] + z["step"] * np.arange(z["n"])
    pal = np.zeros((256, 3), np.uint8)
    for k, rgb in C.FACIES4_RGB.items():
        pal[k] = rgb
    files = sorted((OBJ / "realizations").glob("objects_seed*.u8"))
    if not files:
        raise SystemExit("no realisations found in " + str(OBJ / "realizations"))
    for f in files:
        seed = int(re.search(r"seed(\d+)", f.name).group(1))
        obj = np.fromfile(f, np.uint8).reshape(nil, nxl, nk)
        ft, rt = objects_to_time(obj, hs, ts, fac4_t, sw_t)
        fd = to_depth(ft, np.asarray(Z), zg, nearest=True)
        rd = to_depth(rt, np.asarray(Z), zg, nearest=True)
        d = C.OUT / "facies" / "realizations" / f"seed{seed}"
        d.mkdir(parents=True, exist_ok=True)
        save_sections(d / "facies4.npz", fd, np.int64)
        save_sections(d / "facies_objects.npz", rd, np.int64)
        np.savez_compressed(d / "facies_images.npz", images=pal[fd.astype(np.uint8)].transpose(0, 2, 1, 3))
        frac = np.bincount(fd.ravel().astype(np.int64), minlength=4) / fd.size
        print(f"seed {seed}: facies fractions {np.round(frac, 3).tolist()} -> {d}")
        if seed == main_seed:
            save_sections(C.OUT / "facies4.npz", fd, np.int64)
            np.savez_compressed(C.OUT / "facies" / "facies_images.npz",
                                images=pal[fd.astype(np.uint8)].transpose(0, 2, 1, 3))
            np.save(C.OUT / "cubes" / "fac4.npy", fd)
            print(f"seed {seed} promoted to main FaciesGAN facies")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-job", action="store_true")
    ap.add_argument("--seeds", default="1-10")
    ap.add_argument("--workflow", default="FaciesGAN_ObjectModeling")
    ap.add_argument("--import", dest="do_import", action="store_true")
    ap.add_argument("--main", type=int, default=None)
    a = ap.parse_args()
    if a.make_job:
        make_job(parse_seeds(a.seeds), a.workflow)
    if a.do_import:
        import_all(a.main)


if __name__ == "__main__":
    main()
