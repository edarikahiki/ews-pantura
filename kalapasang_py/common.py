import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

ROOT = Path(__file__).resolve().parent
CONFIG_DIR = ROOT / "config"
RUN_PATTERN = re.compile(r"^(\d{8}_\d{2})(_\d+)?$")


def load_config(location):
    f = Path(location) if str(location).endswith(".yml") else CONFIG_DIR / f"{location}.yml"
    cfg = yaml.safe_load(f.read_text(encoding="utf-8"))
    for k in ["catalog", "catalog_global"]:
        if cfg.get(k):
            p = Path(cfg[k])
            cfg[k] = str(p if p.is_absolute() else CONFIG_DIR / p)
    for k in ["runs_dir", "base_model", "sfincs_exe"]:
        p = Path(cfg[k])
        cfg[k] = str(p if p.is_absolute() else ROOT / p)
    return cfg


def catalog_path(cfg, name):
    cat = yaml.safe_load(Path(cfg["catalog"]).read_text(encoding="utf-8"))
    root = Path(cat.get("meta", {}).get("root", "."))
    if not root.is_absolute():
        root = (Path(cfg["catalog"]).parent / root).resolve()
    return root / cat[name]["uri"]


def to_utc(t):
    t = pd.Timestamp(t)
    if t.tzinfo is not None:
        t = t.tz_convert("UTC").tz_localize(None)
    return t


def utcnow():
    return pd.Timestamp.utcnow().tz_localize(None)


def cache_dir(cfg):
    d = Path(cfg["runs_dir"]) / "_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def new_run_dir(cfg, t0):
    parent = Path(cfg["runs_dir"]) / cfg["name"]
    name = f"{t0:%Y%m%d_%H}"
    run = parent / name
    n = 2
    while run.exists():
        run = parent / f"{name}_{n}"
        n += 1
    for sub in ["data", "model", "hasil"]:
        (run / sub).mkdir(parents=True)
    return run


def json_clean(obj):
    """Plain JSON types only: NaN/inf -> null, numpy -> python, timestamps -> text."""
    import math

    import numpy as np

    if isinstance(obj, dict):
        return {str(k): json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [json_clean(v) for v in obj.tolist()]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return None if not math.isfinite(float(obj)) else float(obj)
    if obj is None or isinstance(obj, str):
        return obj
    if obj is pd.NaT:
        return None
    return str(obj)


def write_json(f, obj):
    """Valid JSON (no NaN), written to a temp file first so a reader never sees half a file."""
    f = Path(f)
    tmp = f.with_name(f".{f.name}.tmp")
    tmp.write_text(json.dumps(json_clean(obj), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(tmp, f)


def read_info(run):
    return json.loads((Path(run) / "info_run.json").read_text(encoding="utf-8"))


def write_info(run, info):
    write_json(Path(run) / "info_run.json", info)


def add_note(run, info, text):
    print("PERINGATAN: " + text, flush=True)
    info.setdefault("catatan", []).append(text)
    write_info(run, info)


def run_times(info):
    return (pd.Timestamp(info["t0_utc"]), pd.Timestamp(info["t_mulai_model"]),
            pd.Timestamp(info["t_akhir"]), pd.Timestamp(info["t_pad"]))


INDEX_COLUMNS = ["t0_utc", "folder", "mode", "durasi_jam", "region", "status", "peringatan", "maks_m_MSL",
                 "titik_maks", "waktu_maks_UTC", "genangan_km2", "genangan_rendah_km2", "genangan_region_km2",
                 "durasi_genangan_maks_jam", "menit_total", "catatan"]


def index_row(run, info):
    rows = info.get("puncak") or []
    peak = max(rows, key=lambda r: r.get("maks_m_MSL") if r.get("maks_m_MSL") is not None else -9) if rows else {}
    flood = info.get("genangan") or {}
    return {"t0_utc": info.get("t0_utc"), "folder": Path(run).name, "mode": "replay" if info.get("replay") else
            "operasional", "durasi_jam": info.get("durasi_jam"), "region": info.get("region"),
            "status": info.get("status"), "peringatan": info.get("peringatan"),
            "maks_m_MSL": None if peak.get("maks_m_MSL") is None else round(float(peak["maks_m_MSL"]), 3),
            "titik_maks": peak.get("index") or peak.get("titik"), "waktu_maks_UTC": peak.get("waktu_maks_UTC"),
            "genangan_km2": flood.get("luas_km2"), "genangan_rendah_km2": flood.get("luas_rendah_km2"),
            "genangan_region_km2": flood.get("luas_region_km2"),
            "durasi_genangan_maks_jam": flood.get("durasi_maks_jam"), "menit_total": info.get("menit_total"),
            "catatan": "; ".join(info.get("catatan") or []) or info.get("error")}


def write_index(parent, current=None, mark_cut=True, tries=6):
    """runs.csv rebuilt from every info_run.json, keeping rows of run folders already deleted, plus terbaru.json
    (folder of the newest successful operational run, for the website). With mark_cut, runs still marked 'jalan'
    (other than the current one) were cut off: power loss, closed window."""
    parent = Path(parent)
    rows = []
    for d in sorted(parent.iterdir()):
        if not (d.is_dir() and RUN_PATTERN.match(d.name) and (d / "info_run.json").exists()):
            continue
        info = read_info(d)
        if mark_cut and info.get("status") == "jalan" and d != current:
            info["status"] = "terputus"
            write_info(d, info)
        rows.append(index_row(d, info))
    ok = [r for r in rows if str(r["status"]).startswith("sukses") and r["mode"] == "operasional"
          and (parent / r["folder"] / "hasil" / "peringatan.json").exists()]
    if ok:
        r = max(ok, key=lambda r: (str(r["t0_utc"]), r["folder"]))
        write_json(parent / "terbaru.json", {"folder": r["folder"], "t0_utc": r["t0_utc"],
                                             "peringatan_json": f"{r['folder']}/hasil/peringatan.json",
                                             "diperbarui": str(pd.Timestamp.now())})
    f = parent / "runs.csv"
    new = pd.DataFrame(rows, columns=INDEX_COLUMNS)
    for attempt in range(tries):
        try:
            if f.exists():
                old = pd.read_csv(f)
                old = old[~old["folder"].isin(new["folder"])]
                new = pd.concat([old, new], ignore_index=True).reindex(columns=INDEX_COLUMNS)
            new["durasi_jam"] = pd.to_numeric(new["durasi_jam"], errors="coerce").astype("Int64")
            new.sort_values(["t0_utc", "folder"]).to_csv(f, index=False)
            return f
        except PermissionError:
            print("  runs.csv is open in another program, retry in 10 s", flush=True)
            time.sleep(10)
    raise PermissionError(f"{f} is locked (open in Excel?); it is rebuilt at the next run")


def delete_old_runs(cfg, keep_days=None, now=None, dry_run=False):
    keep_days = keep_days if keep_days is not None else cfg.get("cleanup", {}).get("keep_days", 10)
    limit = (pd.Timestamp(now) if now is not None else utcnow()) - pd.Timedelta(days=keep_days)
    removed = []
    parent = Path(cfg["runs_dir"]) / cfg["name"]
    if parent.exists():
        for d in sorted(parent.iterdir()):
            m = RUN_PATTERN.match(d.name)
            if d.is_dir() and m and pd.to_datetime(m.group(1), format="%Y%m%d_%H") < limit:
                removed.append(d)
    cache = Path(cfg["runs_dir"]) / "_cache"
    if cache.exists():
        age = time.time() - keep_days * 86400
        removed += [f for f in cache.rglob("*.nc") if not f.name.startswith("mesh_") and f.stat().st_mtime < age]
    for p in removed:
        print(("[dry run] " if dry_run else "hapus ") + str(p))
        if not dry_run:
            shutil.rmtree(p) if p.is_dir() else p.unlink()
    if not removed:
        print(f"gak ada data lebih lama dari {keep_days} hari")
    return removed


def region_frame(region):
    """Area of interest as GeoDataFrame (EPSG:4326) from a vector file, GeoDataFrame/GeoSeries, shapely geometry,
    GeoJSON dict, or bbox [xmin, ymin, xmax, ymax] in degrees."""
    import geopandas as gpd
    from shapely.geometry import box, shape
    from shapely.geometry.base import BaseGeometry

    if isinstance(region, gpd.GeoDataFrame):
        g = region.copy()
    elif isinstance(region, gpd.GeoSeries):
        g = gpd.GeoDataFrame(geometry=region)
    elif isinstance(region, BaseGeometry):
        g = gpd.GeoDataFrame(geometry=[region], crs=4326)
    elif isinstance(region, dict):
        feats = region.get("features") if region.get("type") == "FeatureCollection" else None
        g = gpd.GeoDataFrame.from_features(feats, crs=4326) if feats is not None else \
            gpd.GeoDataFrame(geometry=[shape(region.get("geometry", region))], crs=4326)
    elif isinstance(region, (list, tuple)) and len(region) == 4 and all(isinstance(v, (int, float)) for v in region):
        g = gpd.GeoDataFrame(geometry=[box(*region)], crs=4326)
    else:
        g = gpd.read_file(region)
    g = (g.set_crs(4326) if g.crs is None else g).to_crs(4326)
    if not g.geom_type.isin(["Polygon", "MultiPolygon"]).any():
        raise ValueError("region has no polygon (area of interest)")
    return g


def region_label(region):
    if isinstance(region, (str, Path)):
        return str(Path(region).resolve()) if Path(region).is_file() else str(region)
    if isinstance(region, (list, tuple)):
        return "bbox " + ",".join(f"{v:g}" for v in region)
    return type(region).__name__


def hydromt_logging(level=30, file_path=None):
    """(Re)start hydromt logging without piling up handlers from earlier runs in the same process."""
    import logging

    from hydromt import log

    logger = logging.getLogger("hydromt")
    for h in list(logger.handlers):
        logger.removeHandler(h)
        h.close()
    log.initialize_logging(file_path=file_path, level=level)
    log.set_log_level(log_level=level)


def pid_alive(pid):
    try:
        import psutil
    except ImportError:
        return None
    return bool(pid) and psutil.pid_exists(int(pid))


def acquire_lock(cfg, max_hours=12):
    """One run per location at a time. A lock older than max_hours or from a dead process is ignored."""
    d = Path(cfg["runs_dir"]) / cfg["name"]
    d.mkdir(parents=True, exist_ok=True)
    f = d / ".running.lock"
    if f.exists():
        try:
            old = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            old = {}
        age_hours = (time.time() - f.stat().st_mtime) / 3600
        if pid_alive(old.get("pid")) is not False and age_hours < max_hours:
            raise RuntimeError(f"run {cfg['name']} lain masih jalan (pid {old.get('pid')}, mulai {old.get('start')})")
        f.unlink()
    try:
        fd = os.open(f, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(f"run {cfg['name']} lain baru aja mulai") from None
    with os.fdopen(fd, "w", encoding="utf-8") as h:
        json.dump({"pid": os.getpid(), "start": str(pd.Timestamp.now())}, h)
    return f


def release_lock(f):
    try:
        Path(f).unlink()
    except FileNotFoundError:
        pass


class Tee:
    def __init__(self, f, out):
        self.f, self.out = f, out

    def write(self, s):
        self.out.write(s)
        if not self.f.closed:
            self.f.write(s)
            self.f.flush()

    def flush(self):
        self.out.flush()
        if not self.f.closed:
            self.f.flush()


def log_to(run):
    f = open(Path(run) / "log.txt", "a", encoding="utf-8")
    old = sys.stdout
    sys.stdout = Tee(f, old)
    return f, old
