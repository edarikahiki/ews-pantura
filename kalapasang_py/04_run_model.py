"""Stage 4: run SFINCS. Follows notebook 11_hibrid_oktober_2026/02_run_model.

python 04_run_model.py --run EWS/jakarta/20261220_00
"""
import argparse
import os
import subprocess
import time
from pathlib import Path

from common import load_config, read_info, write_info


def check_output(root, limit_m=15.0):
    """SFINCS can end with code 0 after going unstable: water levels NaN or far off."""
    import numpy as np
    import xarray as xr

    with xr.open_dataset(root / "sfincs_his.nc") as h:
        zs = h["point_zs"].values
    if not np.isfinite(zs).any():
        raise RuntimeError("SFINCS output has no valid water level (all NaN)")
    if np.nanmax(np.abs(zs)) > limit_m:
        raise RuntimeError(f"SFINCS unstable: |water level| up to {np.nanmax(np.abs(zs)):.1f} m")


def run_sfincs(exe, root, interval=120, max_minutes=240):
    env = dict(os.environ, OMP_NUM_THREADS=str(os.cpu_count()))
    start = time.time()
    log = root / "sfincs_run.log"
    print(f"SFINCS running ({os.cpu_count()} threads) ...", flush=True)
    with open(log, "w") as f:
        p = subprocess.Popen([str(exe)], cwd=root, env=env, stdout=f, stderr=subprocess.STDOUT)
        try:
            while p.poll() is None:
                time.sleep(interval if time.time() - start > 60 else 10)
                progress = [line for line in log.read_text(errors="replace").splitlines() if "complete" in line]
                print(time.strftime("  %H:%M"), progress[-1].split(",")[0].strip() if progress else "-", flush=True)
                if time.time() - start > max_minutes * 60:
                    raise TimeoutError(f"SFINCS still running after {max_minutes} min, stopped")
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
    minutes = round((time.time() - start) / 60, 1)
    if p.returncode != 0 or not (root / "sfincs_his.nc").exists():
        tail = "\n".join(log.read_text(errors="replace").splitlines()[-15:])
        raise RuntimeError(f"SFINCS failed (code {p.returncode}) after {minutes} min:\n{tail}")
    check_output(root)
    print(f"SFINCS done in {minutes} min", flush=True)
    return minutes


def run_model(run):
    run = Path(run)
    info = read_info(run)
    cfg = load_config(info["lokasi"])
    info["menit_sfincs"] = run_sfincs(Path(cfg["sfincs_exe"]), run / "model",
                                      max_minutes=cfg.get("model", {}).get("max_minutes", 240))
    write_info(run, info)
    return info["menit_sfincs"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    run_model(p.parse_args().run)
