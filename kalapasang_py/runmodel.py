"""runmodel: one call from region + start time + duration to model results.

    from runmodel import runmodel
    info = runmodel("area.geojson", "2026-12-22 00:00", 72)
    info = runmodel([110.30, -7.00, 110.52, -6.92], "2026-12-22 00:00", 72)   # bbox lon/lat
    info = runmodel("jakarta", "2026-12-22 00:00", 72)                       # existing location by name

python runmodel.py                                   (all locations, last STOFS cycle, 72 h)
python runmodel.py --region area.geojson --start "2026-12-22 00:00" --duration 72
python runmodel.py --region area_baru.geojson --name cirebon --msl 1.05    # new location (built once)

The region is the area of interest: a vector file, GeoDataFrame, shapely polygon, GeoJSON dict or bbox
[xmin, ymin, xmax, ymax] in degrees. If it lies inside the domain of an existing base model, that model is used;
otherwise a new location is built first (tools/new_location.py, needs name and msl).
Results: EWS/<location>/<YYYYMMDD_HH>/ (info_run.json, log.txt, region.geojson, data/, model/, hasil/) and
EWS/<location>/runs.csv (one row per run). A run that already succeeded with the same start, duration, mode and
region is not repeated unless rerun=True. Never raises on a failed run: check info["status"]. All times UTC.
"""
import argparse
import importlib
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

from common import (CONFIG_DIR, ROOT, RUN_PATTERN, acquire_lock, delete_old_runs, load_config, log_to, read_info,
                    region_frame, region_label, release_lock, write_index, write_info)

download = importlib.import_module("01_download")
boundary = importlib.import_module("02_boundary")
setup = importlib.import_module("03_setup_model")
model = importlib.import_module("04_run_model")
post = importlib.import_module("05_postprocess")

def all_locations():
    return sorted(f.stem for f in CONFIG_DIR.glob("*.yml") if not f.stem.startswith("data_catalog"))


def location_domain(location):
    import geopandas as gpd

    cfg = load_config(location)
    f = Path(cfg["base_model"]) / "gis" / "region.geojson"
    return gpd.read_file(f).to_crs(4326).union_all() if f.exists() else None


def find_location(area, min_share=0.95):
    """Existing location whose model domain extent covers the region polygon (largest overlap wins).
    The domain itself is sea + coastal land, so inland parts of the region are simply not modelled."""
    from shapely.geometry import box

    area = area[area.geom_type.isin(["Polygon", "MultiPolygon"])].union_all()
    best, share = None, 0.0
    for loc in all_locations():
        dom = location_domain(loc)
        if dom is None:
            continue
        s = area.intersection(box(*dom.bounds)).area / area.area
        if s > share and area.intersects(dom):
            best, share = loc, s
    return (best, share) if share >= min_share else (None, share)


def resolve_location(region, area, name=None, msl=None, msl_source=""):
    if area is None:
        return str(region)
    loc, share = find_location(area)
    if loc:
        print(f"region inside {loc} domain ({100 * share:.0f}%)", flush=True)
        return loc
    if not name or msl is None:
        raise ValueError(f"region {region_label(region)} not covered by any base model (best overlap "
                         f"{100 * share:.0f}%); a new location needs name and msl (m EGM2008)")
    sys.path.insert(0, str(ROOT / "tools"))
    from new_location import create_location

    return create_location(area, name, msl, msl_source)


def find_done(cfg, t0, hours, replay, full, label):
    parent = Path(cfg["runs_dir"]) / cfg["name"]
    for d in sorted(parent.glob(f"{t0:%Y%m%d_%H}*")):
        if not (RUN_PATTERN.match(d.name) and (d / "info_run.json").exists()):
            continue
        i = read_info(d)
        if (str(i.get("status", "")).startswith("sukses") and i.get("durasi_jam") == hours
                and bool(i.get("replay")) == bool(replay) and (i.get("peringatan") or not full)
                and i.get("region") == label):
            return i
    return None


def run_location(location, start=None, duration=None, full=True, delete_old=False, replay=False, rerun=False,
                 area=None, label=None):
    t_begin = time.time()
    label = label or location
    try:
        cfg = load_config(location)
        if replay and start is None:
            raise ValueError("replay needs a start time")
        lock = acquire_lock(cfg)
    except Exception as e:
        print(f"runmodel {location}: {type(e).__name__}: {e}", flush=True)
        return {"lokasi": location, "region": label, "status": "gagal", "error": f"{type(e).__name__}: {e}"}
    run, log, stdout, info = None, None, None, {"lokasi": location, "region": label}
    try:
        t0 = download.start_time(start)
        hours = duration or cfg["time"]["forecast_hours"]
        done = None if rerun else find_done(cfg, t0, hours, replay, full, label)
        if done:
            print(f"== {location} {t0} already done ({done['status']}) -> {done['folder']}; rerun=True to repeat",
                  flush=True)
            return dict(done, dilewati=True)
        run = download.create_run(location, t0, hours, replay)
        log, stdout = log_to(run)
        info = read_info(run)
        info["region"] = label
        write_info(run, info)
        if area is not None:
            area.to_file(run / "region.geojson")
        print(f"== EWS {info['lokasi']} | region {label} | mulai {info['t0_utc']} UTC | {info['durasi_jam']} jam | "
              f"{'replay' if replay else 'operasional'} | {run}", flush=True)
        download.download(run)
        boundary.boundary(run)
        setup.setup_model(run)
        if full:
            model.run_model(run)
            post.postprocess(run)
        info = read_info(run)
        info["status"] = "sukses dengan catatan" if info.get("catatan") else "sukses"
    except KeyboardInterrupt:
        if run is not None:
            info = read_info(run)
            info.update(status="dibatalkan", error="dihentikan pengguna (Ctrl+C)")
        raise
    except Exception as e:
        if run is not None:
            info = read_info(run)
        info.update(status="gagal", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc())
        print(info["traceback"], flush=True)
    finally:
        if run is not None:
            if delete_old:
                try:
                    delete_old_runs(cfg)
                except Exception as e:
                    info.setdefault("catatan", []).append(f"hapus data lama gagal ({e})")
            info["menit_total"] = round((time.time() - t_begin) / 60, 1)
            info["selesai_jalan"] = str(pd.Timestamp.now())
            write_info(run, info)
            try:
                write_index(run.parent, current=run)
            except Exception as e:
                print(f"PERINGATAN: runs.csv not updated ({type(e).__name__}: {e})", flush=True)
            print(f"== {info['status']} {info['menit_total']} menit -> {run}", flush=True)
            sys.stdout = stdout
            log.close()
        release_lock(lock)
    return info


def runmodel(region, start=None, duration=None, name=None, msl=None, msl_source="", full=True,
             delete_old=False, replay=False, rerun=False):
    """region: area of interest (file, GeoDataFrame, polygon, GeoJSON dict or lon/lat bbox) or a location name.
    start: UTC, None = last STOFS cycle. duration: forecast hours after start (default 72).
    Returns info_run.json as a dict; info["status"] is sukses / sukses dengan catatan / gagal."""
    label = region_label(region)
    try:
        is_name = isinstance(region, str) and region in all_locations()
        area = None if is_name else region_frame(region)
        location = resolve_location(region, area, name, msl, msl_source)
    except Exception as e:
        print(f"runmodel: {type(e).__name__}: {e}", flush=True)
        return {"status": "gagal", "error": f"{type(e).__name__}: {e}", "region": label}
    return run_location(location, start, duration, full, delete_old, replay, rerun, area, label)


def runmodel_loop(region, starts, duration=None, **kw):
    """runmodel for each start time; returns a table with one row per run."""
    rows = []
    for t in starts:
        info = runmodel(region, t, duration, **kw)
        rows.append({"start": str(t), "status": info.get("status"), "dilewati": info.get("dilewati", False),
                     "peringatan": info.get("peringatan"), "folder": info.get("folder"),
                     "menit": info.get("menit_total"), "error": info.get("error")})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--region", default="all", help="area-of-interest file, a location name, or 'all'")
    p.add_argument("--start", default=None, help="UTC, e.g. '2026-12-22 00:00'; default = last STOFS cycle")
    p.add_argument("--duration", type=int, default=None, help="hours after start (default 72)")
    p.add_argument("--name", default=None, help="name for a new location")
    p.add_argument("--msl", type=float, default=None, help="local MSL in m EGM2008, new location only")
    p.add_argument("--setup-only", action="store_true")
    p.add_argument("--delete-old", action="store_true")
    p.add_argument("--replay", action="store_true")
    p.add_argument("--rerun", action="store_true", help="repeat a run that already succeeded")
    a = p.parse_args()
    regions = all_locations() if a.region == "all" else [a.region]
    status = []
    for r in regions:
        info = runmodel(r, a.start, a.duration, a.name, a.msl, full=not a.setup_only,
                        delete_old=a.delete_old, replay=a.replay, rerun=a.rerun)
        status.append(str(info.get("status")))
        print(f"{r}: {info.get('status')}{' (sudah ada)' if info.get('dilewati') else ''} {info.get('folder', '')}",
              flush=True)
    sys.exit(0 if all(s.startswith("sukses") for s in status) else 1)


run_model = runmodel
