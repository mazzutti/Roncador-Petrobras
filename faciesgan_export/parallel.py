"""Run the section loop of a step in parallel worker processes.

The parent trains the models once and dumps everything the loop needs (`state`) with joblib; each
worker (`python -m <module> --worker k n`) loads it and processes sections k, k+n, k+2n, ... writing
into the output .npy memmaps created by the parent. Results are identical to the serial loop.
FACIESGAN_WORKERS sets the number of workers (default: 4; 1 = serial in the parent).
"""

from __future__ import annotations

import os
import subprocess
import sys

import joblib

from faciesgan_export import config as C


def n_workers():
    return max(1, int(os.environ.get("FACIESGAN_WORKERS", "4")))


def run(module, state, apply, nil, sections=None):
    """apply(state, sections) does the work; runs serially if one worker."""
    nw = n_workers()
    if nw == 1:
        apply(state, sections if sections is not None else range(nil))
        return
    path = C.WORK / f"{module.rsplit('.', 1)[-1]}_state.pkl"
    try:
        joblib.dump(state, path)
        cores = os.cpu_count() or 4
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(max(1, cores // nw))
        print(f"{nw} workers x {env['OMP_NUM_THREADS']} threads", flush=True)
        procs = [subprocess.Popen([sys.executable, "-u", "-m", module, "--worker", str(k), str(nw)], env=env)
                 for k in range(nw)]
        codes = [p.wait() for p in procs]
        if any(codes):
            raise RuntimeError(f"worker exit codes {codes}")
    except Exception as e:  # noqa: BLE001 - never lose the run: redo serially in the parent
        print(f"parallel run failed ({e}); running the sections serially", flush=True)
        apply(state, sections if sections is not None else range(nil))
    path.unlink(missing_ok=True)


def worker_main(module, apply):
    """Call from `if __name__ == '__main__'` when '--worker' is in sys.argv."""
    i = sys.argv.index("--worker")
    k, nw = int(sys.argv[i + 1]), int(sys.argv[i + 2])
    state = joblib.load(C.WORK / f"{module.rsplit('.', 1)[-1]}_state.pkl")
    secs = state.get("sections")
    apply(state, secs[k::nw] if secs is not None else range(k, state["nil"], nw))
