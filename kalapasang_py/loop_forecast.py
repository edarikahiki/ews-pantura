"""Operational loop: every location for each new STOFS cycle (default every 6 h) until stopped.

Stop: stop_loop.bat (creates EWS/STOP, the run in progress is finished first), or close the window / Ctrl+C
(the run in progress becomes 'dibatalkan' or 'terputus'). Runs that already succeeded are not repeated, a failed
location is retried at the next check (at most `tries` times per cycle). Log: EWS/loop_log.txt.
python loop_forecast.py                    # every new cycle
python loop_forecast.py --every-hours 24   # once a day
"""
import argparse
import json
import os
import shutil
import sys
import time
import traceback

import pandas as pd

import runmodel as rm
from common import ROOT, pid_alive

EWS = ROOT / "EWS"
STOP = EWS / "STOP"
LOG = EWS / "loop_log.txt"
LOOP_LOCK = EWS / ".loop.lock"
MIN_FREE_GB = 5


def log(msg):
    line = f"{pd.Timestamp.now():%Y-%m-%d %H:%M} | {msg}"
    print(line, flush=True)
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def lock_pid(f):
    try:
        return json.loads(f.read_text(encoding="utf-8")).get("pid")
    except (OSError, ValueError):
        return None


def busy_location():
    for f in EWS.glob("*/.running.lock"):
        if pid_alive(lock_pid(f)):
            return f.parent.name
    return None


def wait(seconds):
    end = time.time() + seconds
    while time.time() < end:
        if STOP.exists():
            return False
        time.sleep(min(20.0, max(end - time.time(), 0.1)))
    return not STOP.exists()


def run_cycle(t0, locations, duration, tries, state, delete_old):
    """state[(location, t0)] = 'ok' or the number of failed attempts."""
    for loc in locations:
        if STOP.exists():
            return
        k = (loc, t0)
        if state.get(k) == "ok" or state.get(k, 0) >= tries:
            continue
        free_gb = shutil.disk_usage(EWS).free / 1e9
        if free_gb < MIN_FREE_GB:
            log(f"disk tinggal {free_gb:.1f} GB (< {MIN_FREE_GB} GB), loop berhenti")
            raise SystemExit(2)
        while busy_location():
            log(f"nunggu run {busy_location()} lain selesai dulu")
            if not wait(300):
                return
        info = rm.runmodel(loc, start=t0, duration=duration, delete_old=delete_old)
        status = str(info.get("status"))
        state[k] = "ok" if status.startswith("sukses") else state.get(k, 0) + 1
        if info.get("dilewati"):
            log(f"{loc} {t0:%Y-%m-%d %H}Z sudah ada ({info.get('folder')})")
        else:
            log(f"{loc} {t0:%Y-%m-%d %H}Z {status} {info.get('peringatan') or ''} "
                f"{info.get('menit_total') or ''} menit | {info.get('error') or ''}".rstrip(" |"))


def main(every_hours=6, check_minutes=30, duration=None, tries=2, locations=None, delete_old=False):
    EWS.mkdir(exist_ok=True)
    if LOOP_LOCK.exists() and pid_alive(lock_pid(LOOP_LOCK)) and lock_pid(LOOP_LOCK) != os.getpid():
        print(f"loop lain udah jalan (pid {lock_pid(LOOP_LOCK)}). Tutup jendelanya dulu atau jalankan stop_loop.bat.")
        return 1
    LOOP_LOCK.write_text(json.dumps({"pid": os.getpid(), "start": str(pd.Timestamp.now())}), encoding="utf-8")
    STOP.unlink(missing_ok=True)
    locations = locations or rm.all_locations()
    last, state = None, {}
    log(f"loop mulai (pid {os.getpid()}): {', '.join(locations)}, tiap {every_hours:g} jam, cek tiap {check_minutes:g} "
        f"menit. Berhenti: stop_loop.bat atau tutup jendela ini.")
    try:
        while not STOP.exists():
            try:
                t0 = rm.download.start_time()
                if last is None or t0 - last >= pd.Timedelta(hours=every_hours):
                    run_cycle(t0, locations, duration, tries, state, delete_old)
                    result = [state.get((loc, t0)) for loc in locations]
                    if all(r == "ok" for r in result):
                        last = t0
                        log(f"siklus {t0:%Y-%m-%d %H}Z beres, cek lagi tiap {check_minutes:g} menit")
                    elif all(r == "ok" or (r or 0) >= tries for r in result):
                        last = t0
                        log(f"siklus {t0:%Y-%m-%d %H}Z gak semua sukses setelah {tries} kali, lanjut siklus berikutnya")
            except SystemExit:
                raise
            except Exception as e:
                log(f"error di loop (lanjut lagi nanti): {type(e).__name__}: {e}")
                traceback.print_exc()
            if not wait(check_minutes * 60):
                break
        log("loop berhenti (stop_loop.bat)")
    except KeyboardInterrupt:
        log("loop dihentikan (Ctrl+C / jendela ditutup)")
    finally:
        STOP.unlink(missing_ok=True)
        if lock_pid(LOOP_LOCK) == os.getpid():
            LOOP_LOCK.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--every-hours", type=float, default=6, help="6 = every STOFS cycle, 24 = once a day")
    p.add_argument("--check-minutes", type=float, default=30)
    p.add_argument("--duration", type=int, default=None, help="forecast hours (default 72)")
    p.add_argument("--tries", type=int, default=2, help="attempts per location per cycle")
    p.add_argument("--locations", nargs="*", default=None, help="default: all locations")
    p.add_argument("--delete-old", action="store_true", help="delete runs older than cleanup.keep_days")
    a = p.parse_args()
    sys.exit(main(a.every_hours, a.check_minutes, a.duration, a.tries, a.locations, a.delete_old))
