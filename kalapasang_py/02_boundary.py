"""Stage 2: hybrid boundary = FES2022b + STOFS swl high-pass + CMEMS zos low-pass (Butterworth 4, 36 h, filtfilt).

python 02_boundary.py --run EWS/jakarta/20261220_00
"""
import argparse
import warnings
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rioxarray  # noqa: F401
import xarray as xr
from scipy.signal import butter, filtfilt
from scipy.spatial import cKDTree

from common import catalog_path, load_config, read_info, run_times, write_info


def boundary_points(cfg):
    g = gpd.read_file(catalog_path(cfg, cfg["boundary"]["points"])).to_crs(4326)
    return g.geometry.x.values, g.geometry.y.values


def fes_tide(lon, lat, times, cfg):
    """FES2022b tide (pyTMD) at each point, m relative to MSL."""
    import pyTMD

    folder = catalog_path(cfg, "fes2022b").parents[2]
    dt = (times - pd.Timestamp("2000-01-01")).total_seconds().values
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = [np.asarray(pyTMD.compute.tide_elevations(np.array([x]), np.array([y]), dt, directory=str(folder),
                                                        model="FES2022", type="time series", standard="UTC",
                                                        extrapolate=True)).ravel() for x, y in zip(lon, lat)]
    return np.stack(out, 1)


def idw(values, xs, ys, lon, lat, k=3):
    ok = np.isfinite(values).all(0)
    d, i = cKDTree(np.c_[xs[ok], ys[ok]]).query(np.c_[lon, lat], k=k)
    w = 1 / np.maximum(d, 1e-6)
    w /= w.sum(1, keepdims=True)
    return (values[:, ok][:, i] * w[None]).sum(-1)


def to_times(values, t_src, times):
    df = pd.DataFrame(values, index=pd.DatetimeIndex(t_src))
    df = df[~df.index.duplicated()].sort_index()
    return df.reindex(df.index.union(times)).interpolate("time").ffill().bfill().loc[times].values


def stofs_at_points(f_stofs, lon, lat, times):
    ds = xr.load_dataset(f_stofs)
    return to_times(idw(ds.waterlevel.values, ds.lon.values, ds.lat.values, lon, lat), ds.time.values, times)


def grid_at_points(da, lon, lat):
    s = da.stack(p=("latitude", "longitude"))
    return idw(s.values, s.longitude.values, s.latitude.values, lon, lat)


def cmems_at_points(f_cmems, cfg, lon, lat, times):
    """CMEMS zos anomaly = zos - mean daily zos Nov 2024 - Oct 2026."""
    zos = xr.load_dataset(f_cmems).zos.squeeze(drop=True)
    ref = xr.load_dataset(catalog_path(cfg, "cmems_zos_ref")).zos.squeeze(drop=True)
    zero = grid_at_points(ref, lon, lat).mean(0)
    return to_times(grid_at_points(zos, lon, lat) - zero[None], zos.time.values, times)


def lowpass(x, cutoff_hours, dt_hours, order=4):
    b, a = butter(order, (1 / cutoff_hours) / (0.5 / dt_hours))
    return filtfilt(b, a, x, axis=0, padlen=min(600, x.shape[0] - 1))


def make_boundary(cfg, f_stofs, f_cmems, t_model, t_pad, t_end, data_dir):
    cb = cfg["boundary"]
    lon, lat = boundary_points(cfg)
    dt_hours = cb["dt_minutes"] / 60
    times = pd.date_range(t_pad, t_end, freq=f"{cb['dt_minutes']}min")
    print(f"boundary: {len(lon)} points, {times[0]} - {times[-1]}", flush=True)
    fes = fes_tide(lon, lat, times, cfg)
    st = stofs_at_points(f_stofs, lon, lat, times) if f_stofs else np.zeros((len(times), len(lon)))
    cm = cmems_at_points(f_cmems, cfg, lon, lat, times) if f_cmems else np.zeros((len(times), len(lon)))
    st_lp = lowpass(st, cb["cutoff_hours"], dt_hours, cb["order"]) if f_stofs else np.zeros_like(st)
    cm_lp = lowpass(cm, cb["cutoff_hours"], dt_hours, cb["order"]) if f_cmems else np.zeros_like(cm)
    st_hp = st - st_lp
    if f_stofs and f_cmems:
        wl = fes + st_hp + cm_lp
        notes = (f"FES2022b + STOFS swl high-pass + CMEMS zos low-pass "
                 f"(Butterworth orde {cb['order']}, {cb['cutoff_hours']} j, filtfilt)")
    elif f_cmems:
        wl = fes + cm
        notes = "FES2022b + anomali CMEMS zos tanpa filter (fallback tanpa STOFS)"
    elif f_stofs:
        wl = fes + st
        notes = "FES2022b + STOFS swl (tanpa CMEMS)"
    else:
        wl = fes
        notes = "FES2022b saja"

    coords = {"time": times, "index": np.arange(len(lon)), "lon": ("index", lon), "lat": ("index", lat)}
    comp = xr.Dataset({n: (("time", "index"), x.astype("float32")) for n, x in
                       [("fes", fes), ("stofs", st), ("stofs_hp", st_hp), ("stofs_lp", st_lp),
                        ("cmems", cm), ("cmems_lp", cm_lp), ("cmems_hp", cm - cm_lp), ("waterlevel", wl)]},
                      coords=coords)
    comp.to_netcdf(data_dir / "komponen_batas.nc")
    out = comp[["waterlevel"]].sel(time=slice(t_model, t_end)).rio.write_crs(4326)
    out.waterlevel.attrs.update(unit="m MSL", notes=notes)
    f = data_dir / "batas_hibrid.nc"
    out.to_netcdf(f)
    return f, comp


def plot_cmems_only(comp, t_model, out_dir, k=None):
    comp = comp.sel(time=slice(t_model, None))
    k = int(len(comp.index) // 2) if k is None else k
    sd_cm = 100 * float(comp["cmems"].std())
    text = [
        "Batas fallback tanpa STOFS: FES2022b + anomali CMEMS zos tanpa filter (periode simulasi)",
        f"  std (cm): CMEMS {sd_cm:.1f} (seluruh pita frekuensi dipakai karena STOFS tidak tersedia)",
    ]
    print("\n".join(text))
    (out_dir / "cek_double_counting.txt").write_text("\n".join(text), encoding="utf-8")

    t = comp.time.values
    fig, ax = plt.subplots(2, 1, figsize=(13, 6.5), sharex=True, constrained_layout=True)
    ax[0].plot(t, 100 * comp.cmems.isel(index=k), c="tab:red", lw=0.9, label="anomali zos CMEMS (dipakai tanpa filter)")
    ax[1].plot(t, 100 * comp.fes.isel(index=k), c="0.6", lw=0.8, label="pasut FES2022b")
    ax[1].plot(t, 100 * comp.waterlevel.isel(index=k), c="k", lw=1, label="batas FES + CMEMS")
    for a, title in zip(ax, ["Non-pasut CMEMS (fallback tanpa STOFS)", "Muka air batas"]):
        a.set_ylabel("cm MSL")
        a.set_title(f"{title}, titik batas {k}")
        a.grid(alpha=0.3)
        a.legend(fontsize=8, loc="upper left")
    fig.savefig(out_dir / "komponen_batas.png", dpi=110)
    plt.close(fig)


def check_double_counting(comp, t_model, out_dir, k=None):
    comp = comp.sel(time=slice(t_model, None))
    k = int(len(comp.index) // 2) if k is None else k
    r = lambda a, b: float(np.corrcoef(comp[a].values.ravel(), comp[b].values.ravel())[0, 1])
    sd = lambda a: 100 * float(comp[a].std())
    text = [
        "Cek double counting CMEMS zos vs STOFS swl (semua titik batas, periode simulasi)",
        f"  std (cm): STOFS {sd('stofs'):.1f} | STOFS high-pass {sd('stofs_hp'):.1f} | STOFS low-pass {sd('stofs_lp'):.1f}",
        f"            CMEMS {sd('cmems'):.1f} | CMEMS low-pass {sd('cmems_lp'):.1f} | CMEMS high-pass {sd('cmems_hp'):.1f}",
        f"  korelasi pita lambat  STOFS_lp vs CMEMS_lp = {r('stofs_lp', 'cmems_lp'):.2f}  (yang dipakai cuma CMEMS_lp)",
        f"  korelasi pita cepat   STOFS_hp vs CMEMS_hp = {r('stofs_hp', 'cmems_hp'):.2f}  (yang dipakai cuma STOFS_hp)",
        f"  STOFS_lp maks {100 * float(abs(comp.stofs_lp).max()):.1f} cm (pita ini cuma dari CMEMS di batas hibrid)",
    ]
    print("\n".join(text))
    (out_dir / "cek_double_counting.txt").write_text("\n".join(text), encoding="utf-8")

    t = comp.time.values
    fig, ax = plt.subplots(3, 1, figsize=(13, 9), sharex=True, constrained_layout=True)
    ax[0].plot(t, 100 * comp.stofs.isel(index=k), c="tab:blue", lw=0.8, label="STOFS swl (surge)")
    ax[0].plot(t, 100 * comp.cmems.isel(index=k), c="tab:red", lw=0.8, label="anomali zos CMEMS")
    ax[1].plot(t, 100 * comp.stofs_lp.isel(index=k), c="tab:blue", ls="--", label="STOFS low-pass (dibuang)")
    ax[1].plot(t, 100 * comp.cmems_lp.isel(index=k), c="tab:red", label="CMEMS low-pass (dipakai)")
    ax[1].plot(t, 100 * comp.stofs_hp.isel(index=k), c="tab:blue", label="STOFS high-pass (dipakai)")
    ax[1].plot(t, 100 * comp.cmems_hp.isel(index=k), c="tab:red", ls="--", label="CMEMS high-pass (dibuang)")
    ax[2].plot(t, 100 * comp.fes.isel(index=k), c="0.6", lw=0.8, label="pasut FES2022b")
    ax[2].plot(t, 100 * comp.waterlevel.isel(index=k), c="k", lw=1, label="batas hibrid")
    for a, title in zip(ax, ["Non-pasut mentah", "Pita frekuensi (potong 36 j)", "Muka air batas"]):
        a.set_ylabel("cm MSL")
        a.set_title(f"{title}, titik batas {k}")
        a.grid(alpha=0.3)
        a.legend(fontsize=8, loc="upper left")
    fig.savefig(out_dir / "komponen_batas.png", dpi=110)
    plt.close(fig)


def boundary(run):
    run = Path(run)
    info = read_info(run)
    cfg = load_config(info["lokasi"])
    t0, t_model, t_end, t_pad = run_times(info)
    files = info.get("files", {})
    f_stofs, f_cmems = files.get("stofs"), files.get("cmems")
    f, comp = make_boundary(cfg, f_stofs, f_cmems, t_model, t_pad, t_end, run / "data")
    if f_stofs and f_cmems:
        check_double_counting(comp, t_model, run / "hasil")
    elif f_cmems:
        plot_cmems_only(comp, t_model, run / "hasil")
    info["files"]["boundary"] = str(f)
    info.setdefault("sumber_data", {})["batas"] = ("hibrid" if (f_stofs and f_cmems)
                                                   else "cmems" if f_cmems
                                                   else "stofs" if f_stofs else "pasut")
    write_info(run, info)
    return f


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    boundary(p.parse_args().run)
