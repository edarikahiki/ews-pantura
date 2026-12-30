"""Stage 5: time series plot, thresholds, inundation maps, flood duration and warning status.

hasil/peringatan.json is the only source of the warning status: peringatan.txt, info_run.json and runs.csv are
written from it. Levels per point (warning.points in the location yml, m MSL):
  NORMAL < waspada <= WASPADA < siaga <= SIAGA < awas <= AWAS
plus AWAS when flooded land above HAT >= warning.awas_area_km2. Without warning.points: tide statistics (FES2022b,
waspada = P95 daily high tide, siaga = HAT) and no awas level.
python 05_postprocess.py --run EWS/jakarta/20261220_00      (recompute: also updates info_run.json and runs.csv)
"""
import argparse
import importlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402
from scipy.signal import find_peaks  # noqa: E402

from common import ROOT, add_note, catalog_path, load_config, read_info, write_index, write_info, write_json  # noqa: E402

LEVELS = ["NORMAL", "WASPADA", "SIAGA", "AWAS"]
UNKNOWN = "TIDAK DIKETAHUI"
SCHEMA_VERSION = 2
WIB = pd.Timedelta("7h")
NATURAL_WATER = (80, 90, 95)  # WorldCover: permanent water, herbaceous wetland, mangroves
LEVEL_TEXT = {"NORMAL": "muka air di bawah daratan, tidak ada genangan",
              "WASPADA": "muka air sejajar daratan, berpotensi rob",
              "SIAGA": "muka air diprakirakan melebihi daratan",
              "AWAS": "rob tinggi"}


# water level at points
def true_peak(s):
    i, _ = find_peaks(s.values)
    return s.index[i[np.argmax(s.values[i])]] if len(i) else s.idxmax()


def read_points(root, msl, points=None):
    with xr.open_dataset(root / "sfincs_his.nc") as h:
        names = [s.decode().strip() if isinstance(s, bytes) else str(s).strip() for s in h["station_name"].values]
        points = points or names
        missing = [p for p in points if p not in names]
        if missing:
            print(f"points not in sfincs.obs: {missing}; available: {names}")
        return pd.DataFrame({p: h["point_zs"].isel(stations=names.index(p)).to_series() - msl
                             for p in points if p in names})


def plot_time_series(df, t0, out_dir, title="", thr=None):
    n = df.shape[1]
    fig, ax = plt.subplots(n, 1, figsize=(13, 2.3 * n + 0.8), sharex=True, constrained_layout=True, squeeze=False)
    ax = ax[:, 0]
    for a, p in zip(ax, df.columns):
        s = df[p]
        a.axvspan(s.index[0], t0, color="0.9", lw=0)
        a.plot(s.index, s.values, c="tab:blue", lw=1.3)
        if thr is not None and p in thr.index:
            for (k, c, tc), xf in zip([("waspada", "gold", "goldenrod"), ("siaga", "darkorange", "darkorange"),
                                       ("awas", "red", "red")], [0.2, 0.45, 0.7]):
                v = pd.to_numeric(thr.loc[p].get(k), errors="coerce")
                if pd.notna(v) and v < s.max() + 0.3:
                    a.axhline(float(v), c=c, lw=1.2, ls="-.")
                    a.annotate(f"{k} {float(v):.2f}", (xf, float(v)), xycoords=("axes fraction", "data"), fontsize=7,
                               color=tc, xytext=(0, 2), textcoords="offset points")
        a.axvline(t0, c="k", lw=0.8, ls="--")
        imax = true_peak(s[t0:])
        a.plot(imax, s[imax], "v", c="tab:red")
        a.annotate(f"maks {s[imax]:.2f} m\n{imax + WIB:%d %b %H:%M} WIB", (imax, s[imax]),
                   textcoords="offset points", xytext=(6, -22), fontsize=8, color="tab:red")
        if s.iloc[-1] > s[imax]:
            a.annotate("masih naik di akhir run", (s.index[-1], s.iloc[-1]), textcoords="offset points",
                       xytext=(-120, -12), fontsize=8, color="tab:orange")
        a.set_ylabel("m MSL")
        a.set_title(p.replace("_", " "), fontsize=10, loc="left")
        a.grid(alpha=0.3)
    ax[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
    ax[-1].set_xlabel("waktu (UTC), abu-abu = spin-up, garis putus = jam mulai")
    fig.suptitle(title)
    f = out_dir / "deret_waktu_titik.png"
    fig.savefig(f, dpi=130)
    plt.close(fig)
    return f


def peak_summary(df, t0):
    p = df[t0:]
    tp = pd.Series({c: true_peak(p[c]) for c in p})
    return pd.DataFrame({"maks_m_MSL": pd.Series({c: p[c][tp[c]] for c in p}).round(3),
                         "waktu_maks_UTC": tp.dt.strftime("%Y-%m-%d %H:%M"),
                         "ujung_run_m_MSL": p.iloc[-1].round(3),
                         "min_m_MSL": p.min().round(3)})


# thresholds
def tide_stats(cfg, points, period=("2008-01-01", "2026-12-31 23:00")):
    """FES2022b statistics per point (P95 daily high tide, HAT, mean daily high tide, LAT), cached per location."""
    import geopandas as gpd

    f = ROOT / "data_static" / f"statistik_pasut_{cfg['name']}.csv"
    stats = pd.read_csv(f, index_col=0) if f.exists() else pd.DataFrame()
    todo = [p for p in points if p not in stats.index]
    if todo:
        print(f"computing tide statistics FES 2008-2026 for {todo} ...", flush=True)
        fes_tide = importlib.import_module("02_boundary").fes_tide
        o = gpd.read_file(catalog_path(cfg, cfg["build"]["obs_points"])).to_crs(4326)
        o = o[o["name"].isin(todo)]
        if not o.empty:
            times = pd.date_range(*period, freq="1h")
            df = pd.DataFrame(fes_tide(o.geometry.x.values, o.geometry.y.values, times, cfg), index=times,
                              columns=o["name"].values)
            daily = df.resample("1D").max()
            new = pd.DataFrame({"P95_pasang_harian": daily.quantile(0.95), "HAT": df.max(),
                                "rata_pasang_harian": daily.mean(), "LAT": df.min()}).round(3)
            stats = pd.concat([stats.drop(new.index, errors="ignore"), new])
            stats.to_csv(f)
    return stats


def thresholds(cfg, points, stats):
    """Per point waspada/siaga/awas (m MSL) and their source. With warning.points only those points count."""
    w = cfg.get("warning") or {}
    manual = w.get("points") or {}
    rows = {}
    for p in points:
        if manual:
            if p in manual:
                m = manual[p]
                rows[p] = {"waspada": float(m["waspada"]), "siaga": float(m["siaga"]),
                           "awas": float(m["awas"]) if m.get("awas") is not None else np.nan,
                           "daratan_acuan": float(m["daratan"]) if m.get("daratan") is not None else np.nan,
                           "sumber": m.get("sumber") or w.get("points_source") or "yml"}
        elif p in stats.index:
            rows[p] = {"waspada": float(stats.loc[p, "P95_pasang_harian"]), "siaga": float(stats.loc[p, "HAT"]),
                       "awas": np.nan, "daratan_acuan": np.nan,
                       "sumber": "otomatis: P95 pasang harian / HAT FES2022b 2008-2026"}
    return pd.DataFrame(rows).T


# land / water
def water_mask(cfg, X, Y, crs):
    """True where the map pixel is sea (build.sea polygon) or WorldCover water/wetland/mangrove."""
    import geopandas as gpd
    import rasterio
    import shapely
    from pyproj import Transformer

    water = np.zeros(X.shape, bool)
    b = cfg.get("build") or {}
    try:
        sea = gpd.read_file(catalog_path(cfg, b["sea"])).to_crs(crs).union_all()
        water |= shapely.contains_xy(sea, X, Y)
    except Exception as e:
        print(f"  (no sea polygon: {type(e).__name__}: {e})", flush=True)
    try:
        with rasterio.open(catalog_path(cfg, b["roughness"]["lulc"])) as src:
            lc = src.read(1)
            lon, lat = Transformer.from_crs(crs, src.crs, always_xy=True).transform(X, Y)
            c, r = ~src.transform * (lon, lat)
        c, r = np.floor(c).astype(int), np.floor(r).astype(int)
        ok = (r >= 0) & (r < lc.shape[0]) & (c >= 0) & (c < lc.shape[1])
        cls = np.zeros(X.shape, lc.dtype)
        cls[ok] = lc[r[ok], c[ok]]
        water |= np.isin(cls, NATURAL_WATER)
    except Exception as e:
        print(f"  (no WorldCover: {type(e).__name__}: {e})", flush=True)
    return water


def write_tif(f, bands, names, prof, tags=None):
    import rasterio

    with rasterio.open(f, "w", **dict(prof, count=len(bands))) as dst:
        for i, (b, n) in enumerate(zip(bands, names), 1):
            dst.write(b.astype("float32"), i)
            dst.set_band_description(i, n)
        if tags:
            dst.update_tags(**{k: str(v) for k, v in tags.items()})


# inundation maps and duration
def inundation_map(cfg, root, out_dir, t0, z_hat, region=None):
    """Flood maps for the forecast period (after t0) on land (not sea, not WorldCover water) in cells that got wet:
    genangan_maks.tif = max depth on land at/above HAT (counts for AWAS), genangan_rendah.tif = max depth on low land
    below HAT (often behind sea walls missing in the model), durasi_genangan.tif = longest unbroken hours with depth
    > min_depth_m from the hourly map (band 1), still flooded at the end of the run (band 2). Pixels wet at every hour
    (water bodies, ponds, depressions filled before t0) are left out of all of them and marked in band 3."""
    import rasterio
    import xugrid as xu
    from rasterio.windows import Window

    wcfg = cfg.get("warning") or {}
    res_m = wcfg.get("map_res_m", 25)
    h_min = wcfg.get("min_depth_m", 0.05)
    msl = cfg["msl_egm2008"]

    mp = xu.open_dataset(root / "sfincs_map.nc")
    zb = mp["zb"].values
    times = pd.DatetimeIndex(mp["time"].values)
    sel = np.where(times > t0)[0]
    zs_all = mp["zs"].values
    dt_h = float(np.median(np.diff(times[sel])) / pd.Timedelta("1h")) if len(sel) > 1 else 1.0
    zsm, peak_src = None, "zs per jam setelah t0 (zsmax run ini ikut spin-up)"
    if "timemax" in mp["zsmax"].dims:
        tm = pd.DatetimeIndex(mp["timemax"].values)
        if (tm <= t0).any() and (tm > t0).any():
            zsm = mp["zsmax"].isel(timemax=np.where(tm > t0)[0]).max("timemax").values
            peak_src = "zsmax setelah t0"
    if zsm is None:
        zsm = np.nanmax(zs_all[sel], axis=0)
    grid = xu.open_dataset(root / "sfincs.nc")
    lev = grid["level"].values
    x, y = grid.grid.face_coordinates.T
    grid.close()
    fine = lev >= lev.max() - 2
    win = [x[fine].min() - 2000, y[fine].min() - 2000, x[fine].max() + 2000, y[fine].max() + 2000]

    sub = root / "subgrid" if (root / "subgrid").exists() else Path(cfg["base_model"]) / "subgrid"
    tifs = sorted(sub.glob("dep_subgrid_lev*.tif"))
    if not tifs:
        raise FileNotFoundError(f"no subgrid DEM in {sub}")
    res = {}
    for f in tifs:
        with rasterio.open(f) as r:
            res[f] = abs(r.res[0])
    f_dep = min(res, key=lambda f: abs(res[f] - res_m))
    with rasterio.open(f_dep) as src:
        inv = ~src.transform
        cr = np.array([inv * (xx, yy) for xx in win[::2] for yy in win[1::2]])
        c0, r0 = np.floor(cr.min(0)).astype(int)
        c1, r1 = np.ceil(cr.max(0)).astype(int)
        c0, r0 = max(c0, 0), max(r0, 0)
        c1, r1 = min(c1, src.width), min(r1, src.height)
        w = Window(c0, r0, c1 - c0, r1 - r0)
        dep = src.read(1, window=w, masked=True).filled(np.nan).astype("float64")
        tw = src.window_transform(w)
        crs = src.crs
    px_km2 = res[f_dep] ** 2 / 1e6
    cc, rr = np.meshgrid(np.arange(dep.shape[1]) + 0.5, np.arange(dep.shape[0]) + 0.5)
    X = tw.a * cc + tw.b * rr + tw.c
    Y = tw.d * cc + tw.e * rr + tw.f
    face = mp.ugrid.grid.locate_points(np.c_[X.ravel(), Y.ravel()]).reshape(dep.shape)
    mp.close()
    inside = face >= 0
    wet_cell = np.isfinite(zsm) & ((np.nan_to_num(zsm, nan=-1e9) - zb) > h_min)
    hit = np.zeros(dep.shape, bool)
    hit[inside] = wet_cell[face[inside]]
    zr = np.full(dep.shape, np.nan)
    zr[inside] = zsm[face[inside]]
    land = ~water_mask(cfg, X, Y, crs) & np.isfinite(dep)
    cand = np.where(hit & land & ((zr - dep) > h_min))

    fc, dc = face[cand], dep[cand]
    run_len = np.zeros(fc.size, "int32")
    longest = np.zeros(fc.size, "int32")
    n_wet = np.zeros(fc.size, "int32")
    wet = np.zeros(fc.size, bool)
    for k in sel:
        z = zs_all[k, fc]
        wet = np.isfinite(z) & ((z - zb[fc]) > h_min) & ((z - dc) > h_min)
        n_wet += wet
        run_len = (run_len + 1) * wet
        longest = np.maximum(longest, run_len)
    always = (n_wet == len(sel)) & (len(sel) > 0)
    keep = ~always
    flooded = np.zeros(dep.shape, bool)
    flooded[cand[0][keep], cand[1][keep]] = True
    high = dep >= msl + z_hat
    depth = np.where(flooded & high, zr - dep, np.nan)
    depth_low = np.where(flooded & ~high, zr - dep, np.nan)
    duration, still, perm = (np.full(dep.shape, np.nan) for _ in range(3))
    duration[cand[0][keep], cand[1][keep]] = longest[keep] * dt_h
    still[cand[0][keep], cand[1][keep]] = wet[keep]
    perm[cand[0][always], cand[1][always]] = 1.0

    def stats(d, mask=None, digits=3):
        d = d if mask is None else np.where(mask, d, np.nan)
        n = int(np.isfinite(d).sum())
        return round(n * px_km2, 3), round(float(np.nanmax(d)), digits) if n else 0.0

    area, h_max = stats(depth)
    area_low, h_max_low = stats(depth_low)
    out = {"luas_km2": area, "kedalaman_maks_m": h_max, "luas_rendah_km2": area_low,
           "kedalaman_maks_rendah_m": h_max_low, "durasi_maks_jam": stats(duration, digits=1)[1],
           "luas_masih_tergenang_akhir_km2": round(float((still == 1).sum()) * px_km2, 3),
           "luas_tergenang_terus_km2": round(float(always.sum()) * px_km2, 3),
           "res_peta_m": round(res[f_dep], 1), "HAT_m_MSL": round(z_hat, 3), "ambang_kedalaman_m": h_min,
           "puncak_dari": peak_src}
    if region is not None:
        from rasterio.features import geometry_mask

        region = region.to_crs(crs)
        in_region = geometry_mask(region.geometry, out_shape=dep.shape, transform=tw, invert=True)
        a_r, h_r = stats(depth, in_region)
        out.update({"luas_region_km2": a_r, "kedalaman_maks_region_m": h_r,
                    "luas_rendah_region_km2": stats(depth_low, in_region)[0],
                    "durasi_maks_region_jam": stats(duration, in_region, 1)[1]})

    prof = {"driver": "GTiff", "height": dep.shape[0], "width": dep.shape[1], "dtype": "float32", "crs": crs,
            "transform": tw, "nodata": np.nan, "compress": "deflate"}
    tags = {"satuan": "m", "t0_utc": t0, "HAT_m_MSL": round(z_hat, 3), "ambang_kedalaman_m": h_min,
            "puncak_dari": peak_src}
    write_tif(out_dir / "genangan_maks.tif", [depth], ["kedalaman_maks_m_darat_di_atas_HAT"], prof, tags)
    write_tif(out_dir / "genangan_rendah.tif", [depth_low], ["kedalaman_maks_m_daerah_rendah_di_bawah_HAT"], prof,
              tags)
    write_tif(out_dir / "durasi_genangan.tif", [duration, still, perm],
              ["durasi_maks_jam_tanpa_putus", "masih_tergenang_akhir_run", "tergenang_terus_tidak_dihitung"], prof,
              dict(tags, satuan="band 1 jam; band 2 dan 3: 1 = ya", langkah_jam=dt_h))
    plot_map(cfg, root, out_dir, X, Y, depth, depth_low, out, crs, region)
    print(f"flooded land above HAT {area:.2f} km2 (max {h_max:.2f} m), low land below HAT {area_low:.2f} km2, "
          f"longest {out['durasi_maks_jam']:.0f} h, still flooded at end {out['luas_masih_tergenang_akhir_km2']:.2f} "
          f"km2, wet all run (left out) {out['luas_tergenang_terus_km2']:.2f} km2, peak from {peak_src}", flush=True)
    return out


def plot_map(cfg, root, out_dir, X, Y, depth, depth_low, flood, crs, region=None):
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    bounds = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0]
    colors = ["#00ffff", "#00b3ff", "#0066ff", "#3300cc", "#7a0099"]
    cmap, norm = ListedColormap(colors), BoundaryNorm(bounds, len(colors))
    cmap.set_over("#3f007d")

    fig, ax = plt.subplots(figsize=(12, 7.5), constrained_layout=True)
    ok = np.isfinite(depth) | np.isfinite(depth_low)
    box = [X.min(), Y.min(), X.max(), Y.max()]
    if ok.any() or region is not None:
        parts = [[X[ok].min(), Y[ok].min(), X[ok].max(), Y[ok].max()]] if ok.any() else []
        if region is not None:
            parts.append(list(region.to_crs(crs).total_bounds))
        b = np.array(parts)
        box = [max(b[:, 0].min() - 1500, X.min()), max(b[:, 1].min() - 1500, Y.min()),
               min(b[:, 2].max() + 1500, X.max()), min(b[:, 3].max() + 1500, Y.max())]
    ax.set_xlim(box[0], box[2])
    ax.set_ylim(box[1], box[3])
    ax.set_aspect("equal")
    try:
        import contextily as cx

        cx.add_basemap(ax, crs=crs, source=cx.providers.Esri.WorldImagery, attribution_size=6, zorder=0)
    except Exception as e:
        print(f"  (no basemap: {type(e).__name__})", flush=True)
        ax.set_facecolor("0.92")
    handles = []
    if np.isfinite(depth_low).any():
        ax.pcolormesh(X, Y, np.ma.masked_invalid(np.where(np.isfinite(depth_low), 1.0, np.nan)),
                      cmap=ListedColormap(["#ff9900"]), alpha=0.55, shading="auto", rasterized=True, zorder=2)
        handles.append(Patch(color="#ff9900", alpha=0.55,
                             label=f"daerah rendah di bawah HAT tergenang ({flood['luas_rendah_km2']:.2f} km\u00b2), "
                                   "sebagian terlindung tanggul yang belum ada di model"))
    im = ax.pcolormesh(X, Y, np.ma.masked_invalid(depth), cmap=cmap, norm=norm, shading="auto", rasterized=True,
                       zorder=2)
    if region is not None:
        region.to_crs(crs).boundary.plot(ax=ax, color="red", lw=1.3, ls="--", zorder=3)
        handles.append(plt.Line2D([], [], c="red", lw=1.3, ls="--", label="area yang diminta (region)"))
    try:
        with open(root / "sfincs.obs") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 3:
                    x, y, name = float(parts[0]), float(parts[1]), " ".join(parts[2:]).strip('"')
                    if ax.get_xlim()[0] < x < ax.get_xlim()[1] and ax.get_ylim()[0] < y < ax.get_ylim()[1]:
                        ax.plot(x, y, "^", c="yellow", mec="k", ms=7, zorder=3)
                        ax.annotate(name.replace("_", " "), (x, y), xytext=(5, 4), textcoords="offset points",
                                    fontsize=8, color="w", zorder=3)
    except OSError:
        pass
    if handles:
        ax.legend(handles=handles, loc="lower right", fontsize=8)
    cb = fig.colorbar(im, ax=ax, extend="max", shrink=0.75, ticks=bounds)
    cb.set_label("kedalaman genangan maksimum di darat di atas HAT (m)")
    ax.set_title(f"Genangan rob maksimum {cfg['name'].title()}: darat di atas HAT {flood['luas_km2']:.2f} km\u00b2 "
                 f"(maks {flood['kedalaman_maks_m']:.2f} m), terlama {flood['durasi_maks_jam']:.0f} jam",
                 fontsize=12, loc="left")
    src = "zsmax" if flood["puncak_dari"].startswith("zsmax") else "zs per jam"
    ax.text(0.01, 0.985, f"Muka air puncak setelah t0 ({src}) dikurangi DEM subgrid {flood['res_peta_m']:.0f} m, "
            f"kedalaman > {flood['ambang_kedalaman_m'] * 100:.0f} cm. HAT {flood['HAT_m_MSL']:.2f} m MSL. "
            f"EPSG:{crs.to_epsg()}\nTidak dihitung: laut, badan air WorldCover, piksel yang tergenang terus "
            "sepanjang run.\nTanggul belum ada di model; belum divalidasi ke genangan lapangan.", transform=ax.transAxes,
            fontsize=7, color="w", va="top", bbox=dict(fc="k", alpha=0.4, lw=0))
    if not ok.any():
        ax.text(0.5, 0.5, "tidak ada genangan di darat", transform=ax.transAxes, ha="center", fontsize=14,
                color="w", bbox=dict(fc="k", alpha=0.5, lw=0))
    ax.ticklabel_format(style="plain")
    ax.tick_params(labelsize=7)
    fig.savefig(out_dir / "peta_genangan.png", dpi=130)
    plt.close(fig)


# warning status
def first_above(s, level):
    above = s[s >= level]
    return None if above.empty else above.index[0]


def warning_status(cfg, info, df, t0, thr, flood, out_dir):
    """Build hasil/peringatan.json (the only status source) and peringatan.txt from it."""
    wcfg = cfg.get("warning") or {}
    awas_area = wcfg.get("awas_area_km2", 1.0)
    d = df[t0:]
    dt_hours = (d.index[1] - d.index[0]).total_seconds() / 3600 if len(d) > 1 else 0
    rows, reasons = [], []
    level = 0
    if thr is not None:
        for p in d.columns:
            if p not in thr.index:
                continue
            s = d[p]
            lim = {k: pd.to_numeric(thr.loc[p].get(k), errors="coerce") for k in ["waspada", "siaga", "awas"]}
            mx = float(s.max())
            lv = max([i for i, k in enumerate(["waspada", "siaga", "awas"], 1) if pd.notna(lim[k]) and mx >= lim[k]]
                     + [0])
            level = max(level, lv)
            t_first = {k: first_above(s, lim[k]) if pd.notna(lim[k]) else None for k in lim}
            if lv:
                k = ["waspada", "siaga", "awas"][lv - 1]
                reasons.append(f"{p}: maks {mx:.2f} m MSL >= {k} {lim[k]:.2f} m")
            rows.append({"titik": p, "status": LEVELS[lv], "maks_m_MSL": round(mx, 3),
                         "waktu_maks_WIB": f"{s.idxmax() + WIB:%Y-%m-%d %H:%M}",
                         "batas_waspada": lim["waspada"], "batas_siaga": lim["siaga"], "batas_awas": lim["awas"],
                         "daratan_acuan_m_MSL": pd.to_numeric(thr.loc[p].get("daratan_acuan"), errors="coerce"),
                         "sumber_batas": thr.loc[p, "sumber"],
                         **{f"mulai_{k}_WIB": None if t is None else f"{t + WIB:%Y-%m-%d %H:%M}"
                            for k, t in t_first.items()},
                         "jam_di_atas_waspada": round(float((s >= lim["waspada"]).sum()) * dt_hours, 1),
                         "masih_naik_di_akhir_run": bool(s.iloc[-1] >= mx - 0.005 and s.iloc[-1] > s.iloc[-7])})
    if flood and flood.get("luas_km2", 0) >= awas_area:
        level = 3
        reasons.append(f"genangan darat di atas HAT {flood['luas_km2']:.2f} km2 >= {awas_area} km2")
    status = LEVELS[level] if rows else UNKNOWN
    if not rows:
        reasons.append("ambang per titik gagal dibaca; status tidak bisa ditentukan")
    hasil = Path(out_dir)
    files = {k: f"hasil/{v}" for k, v in {
        "grafik_deret_waktu": "deret_waktu_titik.png", "peta_genangan": "peta_genangan.png",
        "genangan_darat_tif": "genangan_maks.tif", "genangan_rendah_tif": "genangan_rendah.tif",
        "durasi_genangan_tif": "durasi_genangan.tif", "muka_air_titik_csv": "muka_air_titik.csv",
        "ringkasan_puncak_csv": "ringkasan_puncak.csv", "ambang_titik_csv": "threshold_titik.csv"}.items()
        if (hasil / v).exists()}
    result = {
        "versi_skema": SCHEMA_VERSION, "lokasi": cfg["name"], "status": status,
        "arti_status": LEVEL_TEXT.get(status, ""), "alasan": reasons,
        "t0_utc": f"{t0:%Y-%m-%d %H:%M}", "t0_WIB": f"{t0 + WIB:%Y-%m-%d %H:%M}",
        "sampai_WIB": f"{d.index[-1] + WIB:%Y-%m-%d %H:%M}", "dibuat_WIB": f"{pd.Timestamp.now(tz="UTC").tz_localize(None) + WIB:%Y-%m-%d %H:%M}",
        "mode": "replay" if info.get("replay") else "operasional", "titik": rows, "genangan": flood,
        "aturan": {"NORMAL": LEVEL_TEXT["NORMAL"] + " (di bawah batas waspada)",
                   "WASPADA": LEVEL_TEXT["WASPADA"] + " (>= batas waspada di salah satu titik)",
                   "SIAGA": LEVEL_TEXT["SIAGA"] + " (>= batas siaga di salah satu titik)",
                   "AWAS": LEVEL_TEXT["AWAS"] + f" (>= batas awas di salah satu titik, atau genangan darat di atas HAT "
                                                f">= {awas_area} km2)",
                   "ambang": wcfg.get("points_source") or "lihat sumber_batas per titik",
                   "status_ambang": wcfg.get("points_status", "sementara")},
        "catatan_data": list(info.get("catatan") or []), "sumber_data": info.get("sumber_data"), "file": files}
    write_json(hasil / "peringatan.json", result)
    (hasil / "peringatan.txt").write_text(warning_text(result), encoding="utf-8")
    print(warning_text(result), flush=True)
    return result


def warning_text(r):
    lines = [f"PRAKIRAAN ROB {r['lokasi'].upper()} | status: {r['status']} ({r['arti_status']})",
             f"periode {pd.Timestamp(r['t0_WIB']):%d %b %H:%M} - {pd.Timestamp(r['sampai_WIB']):%d %b %Y %H:%M} WIB"]
    for t in r["titik"]:
        lines.append(f"- {t['titik'].replace('_', ' ')}: {t['status']}, maks {t['maks_m_MSL']:.2f} m MSL "
                     f"({pd.Timestamp(t['waktu_maks_WIB']):%d %b %H:%M} WIB)"
                     + (f", lewat waspada mulai {pd.Timestamp(t['mulai_waspada_WIB']):%d %b %H:%M} WIB"
                        if t.get("mulai_waspada_WIB") else ""))
    g = r.get("genangan")
    if g:
        lines.append(f"- genangan darat di atas HAT maks {g['luas_km2']:.2f} km2, kedalaman maks "
                     f"{g['kedalaman_maks_m']:.2f} m; daerah rendah di bawah HAT {g['luas_rendah_km2']:.2f} km2")
        lines.append(f"- genangan terlama {g['durasi_maks_jam']:.0f} jam tanpa putus; masih tergenang di akhir run "
                     f"{g['luas_masih_tergenang_akhir_km2']:.2f} km2")
        if "luas_region_km2" in g:
            lines.append(f"- di dalam area region: darat di atas HAT {g['luas_region_km2']:.2f} km2, daerah rendah "
                         f"{g['luas_rendah_region_km2']:.2f} km2")
    if r["alasan"]:
        lines.append("Alasan status: " + "; ".join(r["alasan"]))
    lines.append(f"Ambang {r['aturan']['status_ambang']}: {r['aturan']['ambang']}")
    if r["catatan_data"]:
        lines.append("CATATAN DATA: " + "; ".join(r["catatan_data"]))
    src = r.get("sumber_data") or {}
    parts = ["pasut FES2022b"]
    missing = []
    if src.get("stofs") is False:
        missing.append("tanpa STOFS")
    else:
        parts.append("surge STOFS")
    parts.append("anomali CMEMS")
    if src.get("angin") is False:
        missing.append("tanpa angin")
    else:
        parts.append("angin (GFS/ERA5)")
    suffix = f" ({', '.join(missing)})" if missing else ""
    lines.append(f"Muka air relatif MSL. Model SFINCS + {' + '.join(parts)}{suffix}.")
    return "\n".join(lines)


def sync_info(run, info, result, summary, f_plot):
    """info_run.json follows hasil/peringatan.json."""
    info["peringatan"] = result["status"]
    info["genangan"] = result["genangan"]
    info["peringatan_json"] = "hasil/peringatan.json"
    info["grafik"] = str(f_plot)
    info["puncak"] = summary.reset_index().to_dict("records")
    write_info(run, info)


def postprocess(run, points=None):
    run = Path(run)
    info = read_info(run)
    cfg = load_config(info["lokasi"])
    t0 = pd.Timestamp(info["t0_utc"])
    root, out = run / "model", run / "hasil"
    df = read_points(root, cfg["msl_egm2008"], points or cfg["plot_points"])
    df.to_csv(out / "muka_air_titik.csv", float_format="%.4f")
    stats, thr = pd.DataFrame(), None
    try:
        stats = tide_stats(cfg, list(df.columns))
        thr = thresholds(cfg, list(df.columns), stats)
        thr.to_csv(out / "threshold_titik.csv")
    except Exception as e:
        add_note(run, info, f"ambang gagal ({type(e).__name__}: {e})")
    f = plot_time_series(df, t0, out, title=f"EWS rob {cfg['name'].title()}, mulai {t0:%Y-%m-%d %H:%M} UTC", thr=thr)
    summary = peak_summary(df, t0)
    summary.to_csv(out / "ringkasan_puncak.csv")
    print(summary.to_string())
    flood = None
    try:
        pts = [p for p in df.columns if p in stats.index]
        z_hat = float(stats.loc[pts, "HAT"].median()) if pts else float(thr["siaga"].astype(float).median())
        region = None
        if (run / "region.geojson").exists():
            import geopandas as gpd

            region = gpd.read_file(run / "region.geojson")
            region = region[region.geom_type.isin(["Polygon", "MultiPolygon"])]
        flood = inundation_map(cfg, root, out, t0, z_hat, region)
    except Exception as e:
        add_note(run, info, f"peta genangan gagal ({type(e).__name__}: {e})")
    result = warning_status(cfg, info, df, t0, thr, flood, out)
    sync_info(run, info, result, summary, f)
    try:
        write_index(run.parent, mark_cut=False)
    except Exception as e:
        print(f"PERINGATAN: runs.csv not updated ({type(e).__name__}: {e})", flush=True)
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    postprocess(p.parse_args().run)
