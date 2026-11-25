"""Load the generated FaciesGAN cubes back into Petrel 2022 for visual QC.

What it does
  1. copies ProjetoPetrel/RoncadorPetrobras.pet/.ptd -> ProjetoPetrel/RoncadorPetrobras_FaciesGAN_QC.pet/.ptd
     (the original project is never modified)
  2. writes the depth cubes from faciesgan_data/cubes/*.npy as raw float32 + a job.json
  3. builds petrel_bridge/RoncadorBridge.dll (dotnet SDK, net48, Ocean 2022 references) if needed
  4. runs   Petrel.exe [-licensePackage P] -nosplashscreen -exec RoncadorBridge.dll RoncadorBridge.Bridge.Run -exit
     The bridge (Bridge.cs) opens the QC copy, creates a seismic collection "FaciesGAN_Roncador" with
     one depth cube per property (VP, VS, RHO, PHI, SW, VSH, FAC4, FAC7, SEISMIC) and saves the project.
  5. --inventory: only opens the original project read path and logs its seismic collections.

pythonnet is used to verify, before launching Petrel, that the compiled bridge exposes the entry point
(the Ocean assemblies are reflected from the Petrel install, no Petrel process needed).

Usage (from the project root, with the .venv python):
  .venv/Scripts/python.exe petrel_bridge/run_petrel_qc.py [--license-package PROFILE] [--props VP,FAC4,...]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from faciesgan_export import config as C  # noqa: E402
from faciesgan_export import readers as R  # noqa: E402

PETREL = Path(r"E:\Program Files\Schlumberger\Petrel 2023")
TEMPLATES = {"vp": "VelocityP", "vs": "VelocityS", "rho": "RockDensity", "phi": "Porosity",
             "sw": "SaturationWater", "vsh": "LithologyFraction"}


def set_petrel(path: Path):
    global PETREL
    PETREL = path


def build_bridge() -> Path:
    """Build against the selected Petrel's Ocean assemblies (output folder per Petrel version)."""
    tag = PETREL.name.replace(" ", "")
    out = HERE / "bin" / tag
    dll = out / "RoncadorBridge.dll"
    if not dll.exists() or dll.stat().st_mtime < (HERE / "Bridge.cs").stat().st_mtime:
        subprocess.run(["dotnet", "build", "-c", "Release", str(HERE / "RoncadorBridge.csproj"),
                        f"-p:PetrelDir={PETREL}", "-o", str(out)], check=True)
    return dll


PLUGIN_ID = "://RoncadorBridge.Plugin/1.0.0.0"


def plugin_settings() -> Path:
    year = "".join(ch for ch in PETREL.name if ch.isdigit())
    return Path(os.environ["APPDATA"]) / "Schlumberger" / "Petrel" / year / "PluginManagerSettings.xml"


def unregister_plugin():
    import re
    f = plugin_settings()
    if not f.exists():
        return
    txt = f.read_text(encoding="utf-8")
    new = re.sub(r"\s*<Plugin>(?:(?!</Plugin>).)*?" + re.escape(PLUGIN_ID) + r".*?</Plugin>", "", txt, flags=re.S)
    if new != txt:
        f.write_text(new, encoding="utf-8")
        print("unregistered plug-in from", f)


def register_plugin(dll: Path):
    """Add the bridge to Petrel's per-user plug-in list (backup kept as *.bak_roncador)."""
    f = plugin_settings()
    if not f.exists():
        raise FileNotFoundError(f"{f} not found - open Petrel once to create it")
    bak = f.with_suffix(".xml.bak_roncador")
    if not bak.exists():
        shutil.copy2(f, bak)
    unregister_plugin()
    txt = f.read_text(encoding="utf-8")
    year = "".join(ch for ch in PETREL.name if ch.isdigit())
    entry = f"""
      <Plugin>
        <Name>Roncador FaciesGAN Bridge</Name>
        <Contact>mazzutti@users.noreply.github.com</Contact>
        <PluginTypeName>RoncadorBridge.Plugin, RoncadorBridge, Version=1.0.0.0, Culture=neutral, PublicKeyToken=null</PluginTypeName>
        <PluginUri>https://github.com/mazzutti/FaciesGAN-Pytorch</PluginUri>
        <PluginId>{PLUGIN_ID}</PluginId>
        <Trust PublicKeyToken="">Default</Trust>
        <ReleaseDate>2026-11-09</ReleaseDate>
        <Author>Roncador FaciesGAN export</Author>
        <AppVersion>{year}.1</AppVersion>
        <Modules>
          <Module TypeName="RoncadorBridge.Module, RoncadorBridge, Version=1.0.0.0, Culture=neutral, PublicKeyToken=null" />
        </Modules>
        <Assemblies>
          <Assembly Name="RoncadorBridge, Version=1.0.0.0, Culture=neutral, PublicKeyToken=null" />
        </Assemblies>
        <assemblyBinding />
        <CodeBase>{dll.parent}</CodeBase>
        <StartMode>Startup</StartMode>
        <StartupAction>None</StartupAction>
      </Plugin>"""
    txt = txt.replace("</InstalledPlugins>", entry + "\n    </InstalledPlugins>", 1)
    f.write_text(txt, encoding="utf-8")
    print("registered plug-in in", f)


def check_entry_point(dll: Path):
    """pythonnet: reflect the bridge assembly against the Petrel 2022 Ocean DLLs."""
    import clr  # noqa: F401  (pythonnet)
    import System
    from System.Reflection import Assembly

    def resolve(_s, a):
        n = a.Name.split(",")[0] + ".dll"
        for d in (PETREL / "Public", PETREL):
            p = d / n
            if p.exists():
                return Assembly.LoadFrom(str(p))
        return None

    System.AppDomain.CurrentDomain.AssemblyResolve += System.ResolveEventHandler(resolve)
    asm = Assembly.LoadFrom(str(dll))
    t = asm.GetType("RoncadorBridge.Bridge")
    m = t.GetMethod("Run") if t is not None else None
    if m is None or not m.IsStatic:
        raise RuntimeError("RoncadorBridge.Bridge.Run not found in " + str(dll))
    print("pythonnet: entry point OK ->", t.FullName + "." + m.Name)


def copy_project(dst_stem: str) -> Path:
    src = ROOT / "ProjetoPetrel" / "RoncadorPetrobras"
    dst = ROOT / "ProjetoPetrel" / dst_stem
    if dst.with_suffix(".ptd").exists():
        shutil.rmtree(dst.with_suffix(".ptd"))
    shutil.copy2(src.with_suffix(".pet"), dst.with_suffix(".pet"))
    shutil.copytree(src.with_suffix(".ptd"), dst.with_suffix(".ptd"))
    return dst.with_suffix(".pet")


def write_job(props, work: Path, project: Path) -> Path:
    geom = json.loads((C.OUT / "geometry.json").read_text())
    il, xl = np.array(geom["il"]), np.array(geom["xl"])
    z = geom["z_tvdss_m"]
    x0, y0 = R.ilxl_to_xy(il[0], xl[0])
    cubes = []
    for p in props:
        a = np.load(C.OUT / "cubes" / f"{p}.npy", mmap_mode="r")
        f = work / f"{p}.f32"
        np.ascontiguousarray(a, dtype="<f4").tofile(f)
        cubes.append(dict(name=f"FaciesGAN_{p.upper()}", file=str(f), template=TEMPLATES.get(p, "")))
    job = dict(
        project=str(project), collection="FaciesGAN_Roncador", log=str(work / "bridge.log"),
        size=[len(il), len(xl), z["n"]],
        origin=[float(x0), float(y0), -float(z["start"])],
        iv=[0.0, R.DY * C.IL_STEP, 0.0],          # i = inline  -> Y
        jv=[R.DX * C.XL_STEP, 0.0, 0.0],          # j = xline   -> X
        kv=[0.0, 0.0, -float(z["step"])],          # k = depth (elevation, negative down)
        annot_origin=[int(il[0]), int(xl[0])], annot_step=[C.IL_STEP, C.XL_STEP],
        domain="depth", cubes=cubes,
    )
    path = work / "job.json"
    path.write_text(json.dumps(job, indent=1))
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--license-package", default="Petrel_FGeoscience",
                    help="Petrel license package (Petrel 2023 profile used on this machine)")
    ap.add_argument("--props", default="vp,vs,rho,phi,sw,vsh,fac4,fac7,seismic")
    ap.add_argument("--inventory", action="store_true", help="only list seismic collections of the project")
    ap.add_argument("--dry-run", action="store_true", help="prepare everything but do not launch Petrel")
    ap.add_argument("--petrel-dir", default=str(PETREL), help="Petrel install (2022 default; 2023 also works)")
    ap.add_argument("--direct", action="store_true", help="launch Petrel as a child process (interactive shells)")
    ap.add_argument("--timeout", type=int, default=7200)
    ap.add_argument("--undeploy", action="store_true", help="remove RoncadorBridge.dll from the Petrel folder")
    ap.add_argument("--job", default=None, help="run a prepared bridge job JSON (prepare_objects / run_workflow)")
    args = ap.parse_args()
    set_petrel(Path(args.petrel_dir))
    if args.undeploy:
        (PETREL / "RoncadorBridge.dll").unlink(missing_ok=True)
        unregister_plugin()
        print("bridge removed from", PETREL)
        return

    work = ROOT / "faciesgan_work" / "petrel_bridge"
    work.mkdir(parents=True, exist_ok=True)
    dll = build_bridge()
    check_entry_point(dll)

    if args.job:
        job = Path(args.job).resolve()
        work = job.parent
    elif args.inventory:
        project = copy_project("RoncadorPetrobras_bridge_test")
        job = work / "job_inventory.json"
        job.write_text(json.dumps(dict(project=str(project), inventory_only=True, log=str(work / "bridge.log"))))
    else:
        project = copy_project("RoncadorPetrobras_FaciesGAN_QC")
        job = write_job(args.props.split(","), work, project)
    # Petrel's -exec only searches assemblies already loaded -> the bridge must be a registered plug-in.
    register_plugin(dll)
    cmd = [str(PETREL / "Petrel.exe")]
    if args.license_package:
        cmd += ["-licensePackage", args.license_package]
    cmd += ["-nosplashscreen", "-nodialogs", "-exec", "RoncadorBridge.Bridge, RoncadorBridge", "Run", "-exit"]
    cmdline = " ".join(f'"{c}"' if " " in c else c for c in cmd)
    print("job:", job)
    print("cmd:", cmdline)
    if args.dry_run:
        return
    log = Path(json.loads(Path(job).read_text())["log"])
    if log.exists():
        log.unlink()
    if args.direct:
        env = dict(os.environ, RONCADOR_BRIDGE_JOB=str(job))
        rc = subprocess.run(cmd, env=env, cwd=str(PETREL)).returncode
    else:
        rc = run_in_user_session(cmdline, job, work, args.timeout)
    print("Petrel exit code:", rc)
    if log.exists():
        print(log.read_text())
    trace = Path(os.environ.get("PUBLIC", r"C:\Users\Public")) / "RoncadorBridge" / "bridge_trace.txt"
    print("bridge trace:", trace.read_text() if trace.exists() else "(Run() was never invoked)")


def run_in_user_session(cmdline: str, job: Path, work: Path, timeout: int) -> int:
    """Petrel is a GUI app and cannot start in a non-interactive (session 0) process.
    Launch it in the logged-on user's desktop through a temporary interactive scheduled task."""
    import time

    done = work / "petrel_exit_code.txt"
    if done.exists():
        done.unlink()
    # fallback for the bridge if the environment variable does not reach Petrel
    pub = Path(os.environ.get("PUBLIC", r"C:\Users\Public")) / "RoncadorBridge"
    pub.mkdir(parents=True, exist_ok=True)
    (pub / "job_path.txt").write_text(str(job))
    (pub / "bridge_trace.txt").unlink(missing_ok=True)
    bat = work / "run_petrel.cmd"
    bat.write_text(
        "@echo off\r\n"
        f'set "RONCADOR_BRIDGE_JOB={job}"\r\n'
        f'cd /d "{PETREL}"\r\n'
        f"{cmdline}\r\n"
        f'echo %ERRORLEVEL% > "{done}"\r\n', encoding="ascii")
    name = "RoncadorFaciesGANBridge"
    user = subprocess.run(["whoami"], capture_output=True, text=True).stdout.strip()
    subprocess.run(["schtasks", "/Create", "/F", "/TN", name, "/SC", "ONCE", "/ST", "23:59",
                    "/IT", "/RU", user, "/TR", f'cmd /c "{bat}"'], check=True)
    try:
        subprocess.run(["schtasks", "/Run", "/TN", name], check=True)
        t0 = time.time()
        while not done.exists():
            if time.time() - t0 > timeout:
                raise TimeoutError(f"Petrel did not finish in {timeout}s (see {work / 'bridge.log'})")
            time.sleep(10)
        return int(done.read_text().strip() or -1)
    finally:
        subprocess.run(["schtasks", "/Delete", "/F", "/TN", name])


if __name__ == "__main__":
    main()
