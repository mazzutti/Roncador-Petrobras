"""Diagnose how Petrel parses -exec: run short Petrel launches in the user's session and record exit codes."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_petrel_qc as B  # noqa: E402

work = B.ROOT / "faciesgan_work" / "petrel_bridge"
work.mkdir(parents=True, exist_ok=True)
job = work / "job_inventory.json"
petrel_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else B.PETREL
B.set_petrel(petrel_dir)
exe = f'"{petrel_dir / "Petrel.exe"}"'
dll = B.HERE / "bin" / petrel_dir.name.replace(" ", "") / "RoncadorBridge.dll"
lic = sys.argv[2] if len(sys.argv) > 2 else "Petrel_FCombinedCore"
cases = {
    "no_exec": f"{exe} -licensePackage {lic} -nosplashscreen -exit",
    "fake_dll": f'{exe} -licensePackage {lic} -nosplashscreen -exec "C:\\nope\\Fake.dll" Fake.Bridge.Run -exit',
    "bridge_fullname": f'{exe} -licensePackage {lic} -nosplashscreen -exec "{dll}" RoncadorBridge.Bridge.Run -exit',
    "bridge_short": f'{exe} -licensePackage {lic} -nosplashscreen -exec "{dll}" Run -exit',
}
only = sys.argv[3].split(",") if len(sys.argv) > 3 else list(cases)
for name in only:
    t0 = time.time()
    import subprocess
    try:
        rc = B.run_in_user_session(cases[name], job, work, timeout=240)
    except TimeoutError:
        rc = "timeout"
        # kill only the Petrel instance launched by this case (matching command line)
        subprocess.run(["powershell", "-NoProfile", "-Command",
                        "Get-CimInstance Win32_Process -Filter \"Name='Petrel.exe'\" | "
                        "? { $_.CommandLine -match '-nosplashscreen' } | "
                        "% { Stop-Process -Id $_.ProcessId -Force }"])
    print(f"{name:16s} rc={rc}  {time.time() - t0:.0f}s  bridge.log={'yes' if (work / 'bridge.log').exists() else 'no'}",
          flush=True)
