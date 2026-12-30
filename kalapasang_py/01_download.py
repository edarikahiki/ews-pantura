"""Stage 1: download STOFS swl, CMEMS zos and wind into <run>/data.

python 01_download.py --location jakarta [--time "2026-12-20 00:00"] [--hours 72]
python 01_download.py --run EWS/jakarta/20261220_00
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import rioxarray  # noqa: F401
import xarray as xr

from common import ROOT, add_note, cache_dir, load_config, new_run_dir, read_info, run_times, to_utc, utcnow, write_info

S3_STOFS = "https://noaa-gestofs-pds.s3.amazonaws.com"
H6 = pd.Timedelta("6h")
OLD_MESH = ROOT / "data_static" / "stofs" / "mesh_subset.nc"


# STOFS
def stofs_url(cycle):
    return f"{S3_STOFS}/stofs_2d_glo.{cycle:%Y%m%d}/stofs_2d_glo.t{cycle:%H}z.fields.swl.nc"


def last_stofs_cycle(before=None, tries=12):
    t = pd.Timestamp(before) if before is not None else utcnow()
    cycle = t.floor("6h")
    for _ in range(tries):
        if requests.head(stofs_url(cycle), timeout=30).status_code == 200:
            return cycle
        cycle -= H6
    raise RuntimeError(f"no STOFS cycle found in the {tries * 6} h before {t}")


def open_h5(url):
    import fsspec
    import h5py

    return h5py.File(fsspec.open(url, block_size=2**20).open(), "r")


def stofs_time(h):
    base = h["time"].attrs["base_date"]
    base = base.decode() if isinstance(base, bytes) else str(base)
    base = pd.Timestamp(base.split("!")[0].strip().replace(" UTC", ""))
    return base + pd.to_timedelta(h["time"][:], unit="s")


def stofs_mesh(h, bbox, cache):
    n = h["x"].shape[0]
    f = cache / f"mesh_{n}_{'_'.join(f'{v:g}' for v in bbox)}.nc"
    if f.exists():
        return xr.load_dataset(f)
    if OLD_MESH.exists():
        m = xr.load_dataset(OLD_MESH)
        inside = m.lon.min() <= bbox[0] and m.lon.max() >= bbox[2] and m.lat.min() <= bbox[1] and m.lat.max() >= bbox[3]
        g = m.gidx.values
        if inside and g.max() < n and np.allclose(h["x"][g.min():g.max() + 1][g - g.min()], m.lon.values) \
                and np.allclose(h["y"][g.min():g.max() + 1][g - g.min()], m.lat.values):
            ok = (m.lon > bbox[0]) & (m.lon < bbox[2]) & (m.lat > bbox[1]) & (m.lat < bbox[3])
            m.isel(node=ok.values).to_netcdf(f)
            return xr.load_dataset(f)
    print(f"  STOFS mesh {n} nodes: reading all node coordinates (once per location)", flush=True)
    x, y = h["x"][:], h["y"][:]
    idx = np.where((x > bbox[0]) & (x < bbox[2]) & (y > bbox[1]) & (y < bbox[3]))[0]
    xr.Dataset({"lon": ("node", x[idx]), "lat": ("node", y[idx]), "gidx": ("node", idx)}).to_netcdf(f)
    return xr.load_dataset(f)


def read_stofs_cycle(cycle, bbox, cache, full, until=None):
    """full=False: nowcast (cycle-6h, cycle]; full=True: nowcast + forecast."""
    f_full = cache / (f"swl_{cycle:%Y%m%d%H}_semua.nc" if until is None else f"swl_{cycle:%Y%m%d%H}_sampai{until:%Y%m%d%H}.nc")
    f_now = cache / f"swl_{cycle:%Y%m%d%H}_now.nc"
    if f_full.exists():
        ds = xr.load_dataset(f_full)
        return ds if full else ds.sel(time=slice(cycle - H6 + pd.Timedelta("1s"), cycle))
    if f_now.exists() and not full:
        return xr.load_dataset(f_now)
    for attempt in range(4):
        try:
            h = open_h5(stofs_url(cycle))
            mesh = stofs_mesh(h, bbox, cache)
            idx = mesh.gidx.values
            i0, i1 = idx.min(), idx.max() + 1
            t = stofs_time(h)
            end = t[-1] if until is None else until
            sel = np.where((t > cycle - H6) & (t <= (end if full else cycle)))[0]
            var = "zeta" if "zeta" in h else [k for k in h if h[k].ndim == 2][0]
            z = np.stack([h[var][k, i0:i1][idx - i0] for k in sel]).astype("float32")
            z = np.where(np.abs(z) > 100, np.nan, z)
            ds = xr.Dataset({"waterlevel": (("time", "index"), z)},
                            coords={"time": t[sel], "index": np.arange(idx.size),
                                    "lon": ("index", mesh.lon.values), "lat": ("index", mesh.lat.values)})
            h.close()
            ds.to_netcdf(f_full if full else f_now)
            print(f"  STOFS {cycle:%Y-%m-%d %HZ}: {len(sel)} steps ({'nowcast+forecast' if full else 'nowcast'})", flush=True)
            return ds
        except Exception as e:
            print(f"  retry STOFS {cycle} ({type(e).__name__}: {e})", flush=True)
            time.sleep(15 * (attempt + 1))
    raise RuntimeError(f"STOFS download failed {cycle}")


def download_stofs(t_start, t_end, bbox, cache, f_out, forecast_cycle=None):
    """Past = nowcast of each 6 h cycle; ahead = forecast of the last cycle (or `forecast_cycle`)."""
    cache = Path(cache) / "stofs" / "_".join(f"{v:g}" for v in bbox)
    cache.mkdir(parents=True, exist_ok=True)
    last = pd.Timestamp(forecast_cycle) if forecast_cycle is not None else \
        last_stofs_cycle(before=min(utcnow(), t_end + H6))
    cycles = list(pd.date_range(t_start.ceil("6h"), last, freq="6h")) or [last]
    print(f"STOFS: {len(cycles)} cycles, last {last:%Y-%m-%d %HZ}", flush=True)
    until = None if (t_end + H6 > utcnow() and forecast_cycle is None) else t_end + pd.Timedelta("1h")
    parts = [read_stofs_cycle(c, bbox, cache, full=(c == cycles[-1]), until=until) for c in cycles]
    ds = xr.concat(parts, "time").sortby("time").drop_duplicates("time")
    ds = ds.sel(time=slice(t_start - pd.Timedelta("1h"), t_end + pd.Timedelta("1h")))
    ds = ds.dropna("index", how="all").rio.write_crs(4326)
    ds.attrs["siklus_terakhir"] = str(last)
    ds.to_netcdf(f_out)
    if pd.Timestamp(ds.time.values[-1]) < t_end:
        print(f"  STOFS only until {pd.Timestamp(ds.time.values[-1])}, rest filled with last value")
    return f_out


# CMEMS
def download_cmems(t_start, t_end, bbox, f_out, tries=3):
    import copernicusmarine as cm

    f_out = Path(f_out)
    for attempt in range(tries):
        try:
            cm.subset(
                dataset_id="cmems_mod_glo_phy_anfc_0.083deg_PT1H-m",
                variables=["zos"],
                minimum_longitude=bbox[0], maximum_longitude=bbox[2],
                minimum_latitude=bbox[1], maximum_latitude=bbox[3],
                start_datetime=f"{t_start:%Y-%m-%dT%H:%M:%S}",
                end_datetime=f"{t_end + pd.Timedelta('1h'):%Y-%m-%dT%H:%M:%S}",
                output_directory=str(f_out.parent), output_filename=f_out.name, overwrite=True,
            )
            break
        except Exception as e:
            if attempt == tries - 1:
                raise
            print(f"  retry CMEMS ({type(e).__name__}: {e})", flush=True)
            time.sleep(30 * (attempt + 1))
    with xr.open_dataset(f_out) as d:
        t = d.time.to_index()
        print(f"CMEMS zos: {t[0]} - {t[-1]}, {dict(d.sizes)}", flush=True)
    return f_out


# wind
def wind_source(t_end, source="auto"):
    if source != "auto":
        return source
    return "era5" if t_end < utcnow() - pd.Timedelta(days=6) else "gfs"


def openmeteo_get(url, params, tries=4):
    for attempt in range(tries):
        try:
            r = requests.get(url, params=params, timeout=120)
            if r.status_code == 400 and r.headers.get("content-type", "").startswith("application/json"):
                raise RuntimeError(f"Open-Meteo: {r.json().get('reason')}")
            r.raise_for_status()
            js = r.json()
            break
        except RuntimeError:
            raise
        except Exception as e:
            print(f"  retry Open-Meteo ({e})", flush=True)
            time.sleep(15 * (attempt + 1))
    else:
        raise RuntimeError("Open-Meteo wind download failed")
    if isinstance(js, dict) and js.get("error"):
        raise RuntimeError(f"Open-Meteo: {js.get('reason')}")
    return js if isinstance(js, list) else [js]


def openmeteo_dataset(js, lat, lon):
    t = pd.to_datetime(js[0]["hourly"]["time"])
    shape = (len(t), lat.size, lon.size)
    ws = np.array([j["hourly"]["wind_speed_10m"] for j in js], dtype="float64").T.reshape(shape)
    wd = np.array([j["hourly"]["wind_direction_10m"] for j in js], dtype="float64").T.reshape(shape)
    ps = np.array([j["hourly"]["pressure_msl"] for j in js], dtype="float64").T.reshape(shape)
    u, v = -ws * np.sin(np.deg2rad(wd)), -ws * np.cos(np.deg2rad(wd))
    return xr.Dataset(
        {"wind10_u": (("time", "y", "x"), u.astype("float32"), {"units": "m s-1"}),
         "wind10_v": (("time", "y", "x"), v.astype("float32"), {"units": "m s-1"}),
         "press_msl": (("time", "y", "x"), (100 * ps).astype("float32"), {"units": "Pa"})},
        coords={"time": t, "y": lat, "x": lon},
    )


def download_wind(t_start, t_end, bbox, res, f_out, source="gfs"):
    """source: 'gfs', 'era5', or 'gfs_run@<cycle>' (archived GFS run, for replay)."""
    lat = np.round(np.arange(bbox[3], bbox[1] - 1e-9, -res), 4)
    lon = np.round(np.arange(bbox[0], bbox[2] + 1e-9, res), 4)
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    params = {"latitude": ",".join(map(str, LA.ravel())), "longitude": ",".join(map(str, LO.ravel())),
              "hourly": "wind_speed_10m,wind_direction_10m,pressure_msl", "wind_speed_unit": "ms", "timezone": "GMT"}
    if source.startswith("gfs_run"):
        t0 = pd.Timestamp(source.split("@")[1])
        url = "https://single-runs-api.open-meteo.com/v1/forecast"
        main = openmeteo_dataset(openmeteo_get(url, dict(params, models="gfs_global", run=f"{t0:%Y-%m-%dT%H:%M}")), lat, lon)
        parts = []
        if t_start < t0:
            for back in [12, 6, 18, 24]:
                run = t0 - pd.Timedelta(hours=back)
                try:
                    js = openmeteo_get(url, dict(params, models="gfs_global", run=f"{run:%Y-%m-%dT%H:%M}"), tries=1)
                except RuntimeError:
                    continue
                parts.append(openmeteo_dataset(js, lat, lon).sel(time=slice(None, t0 - pd.Timedelta("1h"))))
                break
        parts.append(main.sel(time=slice(t0, None)))
        ds = xr.concat(parts, "time")
        label = f"GFS run {t0:%Y-%m-%d %HZ} (replay)"
    else:
        url = "https://archive-api.open-meteo.com/v1/archive" if source == "era5" else "https://api.open-meteo.com/v1/gfs"
        params.update({"start_date": f"{t_start:%Y-%m-%d}", "end_date": f"{t_end:%Y-%m-%d}"})
        if source == "era5":
            params["models"] = "era5"
        ds = openmeteo_dataset(openmeteo_get(url, params), lat, lon)
        label = f"Open-Meteo {source.upper()}"
    ds = ds.sel(time=slice(t_start - pd.Timedelta("1h"), t_end + pd.Timedelta("1h")))
    ds = ds.interpolate_na("time").ffill("time").bfill("time")
    ds.attrs["sumber"] = label
    ds.rio.write_crs(4326).to_netcdf(f_out)
    print(f"wind {label}: {ds.time.values[0]} - {ds.time.values[-1]}, grid {lat.size}x{lon.size}, "
          f"max {float(np.hypot(ds.wind10_u, ds.wind10_v).max()):.1f} m/s", flush=True)
    return f_out


# stage
def start_time(t0=None):
    """Given start (UTC, floored to the hour) or the last STOFS cycle."""
    if t0 is not None:
        return to_utc(t0).floor("h")
    try:
        return last_stofs_cycle()
    except Exception as e:
        t0 = utcnow().floor("6h") - H6
        print(f"PERINGATAN: STOFS cycle not readable ({e}), start {t0}", flush=True)
        return t0


def coverage(f, var_time, t_need_start, t_need_end, tol_hours=1):
    """Hours missing at the start and end of a downloaded file."""
    with xr.open_dataset(f) as ds:
        t = ds[var_time].to_index()
    gap0 = max((t[0] - t_need_start).total_seconds() / 3600, 0)
    gap1 = max((t_need_end - t[-1]).total_seconds() / 3600, 0)
    return (round(gap0, 1) if gap0 > tol_hours else 0, round(gap1, 1) if gap1 > tol_hours else 0, t[0], t[-1])


def create_run(location, t0=None, hours=None, replay=False):
    cfg = load_config(location)
    t0 = start_time(t0)
    w = cfg["time"]
    hours = hours or w["forecast_hours"]
    t_model = t0 - pd.Timedelta(hours=w["spinup_hours"])
    run = new_run_dir(cfg, t0)
    info = {"lokasi": cfg["name"], "status": "jalan", "t0_utc": str(t0), "t_mulai_model": str(t_model),
            "t_akhir": str(t0 + pd.Timedelta(hours=hours)),
            "t_pad": str(t_model - pd.Timedelta(hours=w["filter_pad_hours"])),
            "durasi_jam": hours, "replay": replay, "folder": str(run), "mulai_jalan": str(pd.Timestamp.now())}
    write_info(run, info)
    return run


SOURCES = ["stofs", "cmems", "wind"]
OPTIONAL_SOURCES = {"stofs", "wind"}
LABEL = {"stofs": "STOFS", "cmems": "CMEMS", "wind": "angin"}
FALLBACK_NOTE = {
    "stofs": "batas lanjut pakai FES2022b + anomali CMEMS saja",
    "wind": "model lanjut tanpa angin",
}
RETRY = {"tries": 3, "wait_minutes": 5, "timeout_minutes": 20}


def wind_label(info, cfg):
    t0, _, t_end, _ = run_times(info)
    return f"gfs_run@{t0}" if info.get("replay") else wind_source(t_end, cfg["download"]["wind_source"])


def fetch(run, name):
    """One source into <run>/data (called in a child process by download)."""
    run = Path(run)
    info = read_info(run)
    cfg = load_config(info["lokasi"])
    t0, t_model, t_end, t_pad = run_times(info)
    d = cfg["download"]
    data = run / "data"
    data.mkdir(parents=True, exist_ok=True)
    if name == "stofs":
        return download_stofs(t_pad, t_end, d["bbox"], cache_dir(cfg), data / "stofs_swl.nc",
                              forecast_cycle=t0 if info.get("replay") else None)
    if name == "cmems":
        return download_cmems(t_pad, t_end, d["bbox"], data / "cmems_zos.nc")
    return download_wind(t_model, t_end, d["wind_bbox"], d["wind_res"], data / "angin.nc", wind_label(info, cfg))


def fetch_with_retry(run, name, tries, wait_minutes, timeout_minutes):
    """Each attempt in its own process so a hung download can be killed; raises after the last attempt."""
    errors = []
    for k in range(1, tries + 1):
        print(f"[{LABEL[name]}] percobaan {k}/{tries}", flush=True)
        t = time.time()
        try:
            p = subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "--run", str(run), "--source", name],
                               cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace",
                               timeout=timeout_minutes * 60, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
            if p.stdout.strip():
                print(p.stdout.rstrip(), flush=True)
            if p.returncode == 0:
                return k
            lines = [x for x in (p.stderr or "").strip().splitlines() if x.strip()]
            errors.append(lines[-1] if lines else f"exit code {p.returncode}")
            print((p.stderr or "")[-3000:].rstrip(), flush=True)
        except subprocess.TimeoutExpired as e:
            out = e.stdout.decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            if out.strip():
                print(out.rstrip(), flush=True)
            errors.append(f"tidak selesai dalam {timeout_minutes:g} menit")
        print(f"[{LABEL[name]}] percobaan {k} gagal setelah {(time.time() - t) / 60:.1f} menit: {errors[-1]}", flush=True)
        if k < tries:
            print(f"[{LABEL[name]}] tunggu {wait_minutes:g} menit lalu coba lagi", flush=True)
            time.sleep(wait_minutes * 60)
    raise RuntimeError(f"unduhan {LABEL[name]} gagal {tries}x (jeda {wait_minutes:g} menit, batas "
                       f"{timeout_minutes:g} menit per percobaan); terakhir: {errors[-1]}")


def download(run, retry=None):
    """All sources with retry; STOFS and wind may fail (continue with a note), CMEMS failure stops the run."""
    run = Path(run)
    info = read_info(run)
    cfg = load_config(info["lokasi"])
    t0, t_model, t_end, t_pad = run_times(info)
    r = {**RETRY, **(cfg["download"].get("retry") or {}), **(retry or {})}
    data = run / "data"
    data.mkdir(parents=True, exist_ok=True)
    files = {"stofs": data / "stofs_swl.nc", "cmems": data / "cmems_zos.nc", "wind": data / "angin.nc"}
    attempts = {}
    info["unduhan"] = {"aturan": r, "percobaan": attempts}
    for name in SOURCES:
        files[name].unlink(missing_ok=True)
        try:
            attempts[LABEL[name]] = fetch_with_retry(run, name, r["tries"], r["wait_minutes"], r["timeout_minutes"])
        except RuntimeError as e:
            attempts[LABEL[name]] = "gagal"
            if name in OPTIONAL_SOURCES:
                info["unduhan"].setdefault("gagal_opsional", {})[LABEL[name]] = str(e)
                add_note(run, info, f"{LABEL[name]} gagal diunduh ({e}); {FALLBACK_NOTE[name]}")
                continue
            info["unduhan"]["gagal"] = LABEL[name]
            write_info(run, info)
            raise
        write_info(run, info)
    info = read_info(run)
    for name, t_need in [("stofs", t_pad), ("cmems", t_pad), ("wind", t_model)]:
        if not files[name].exists():
            continue
        gap0, gap1, ta, tb = coverage(files[name], "time", t_need, t_end)
        if gap1:
            add_note(run, info, f"{LABEL[name]} cuma sampai {tb:%Y-%m-%d %H:%M} UTC (kurang {gap1:g} jam di akhir), "
                                "sisanya pakai nilai terakhir")
        if gap0:
            add_note(run, info, f"{LABEL[name]} baru mulai {ta:%Y-%m-%d %H:%M} UTC (kurang {gap0:g} jam di awal)")
    source = wind_label(info, cfg)
    replay = info.get("replay", False)
    has_stofs = files["stofs"].exists()
    has_wind = files["wind"].exists()
    info["files"] = {k: str(v) for k, v in files.items() if v.exists()}
    info["sumber_data"] = {"mode": "replay" if replay else "operasional",
                           "batas": "hibrid" if has_stofs else "cmems", "stofs": has_stofs,
                           "cmems": "analisis" if replay else True, "angin": source if has_wind else False}
    if has_stofs:
        with xr.open_dataset(files["stofs"]) as ds:
            info["sumber_data"]["siklus_stofs"] = ds.attrs.get("siklus_terakhir")
    write_info(run, info)
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--location", default="jakarta")
    p.add_argument("--time", default=None)
    p.add_argument("--hours", type=int, default=None)
    p.add_argument("--run", default=None, help="existing run folder")
    p.add_argument("--source", choices=SOURCES, default=None, help="one source only, single attempt")
    a = p.parse_args()
    if a.source:
        fetch(a.run, a.source)
        sys.exit(0)
    run = Path(a.run) if a.run else create_run(a.location, a.time, a.hours)
    download(run)
    print(run)
