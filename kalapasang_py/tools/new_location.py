"""New location from an area-of-interest polygon: static data, catalog, config, base model, boundary points.

Ported from kalapasang/ews_rob/lokasi_baru.py (same steps and defaults as the Semarang build).
python tools/new_location.py --region area.geojson --name cirebon --msl 1.05
"""
import argparse
import glob
import json
import math
import os
import shutil
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rioxarray as rxr
import xarray as xr
import yaml
from rasterio import features
from rasterio.enums import Resampling
from scipy import ndimage
from shapely.geometry import LineString, Point, box, shape

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CONFIG_DIR, ROOT, load_config, region_frame  # noqa: E402

URL_COPDEM = "https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_{ns}{la:02d}_00_{ew}{lo:03d}_00_DEM/" \
             "Copernicus_DSM_COG_10_{ns}{la:02d}_00_{ew}{lo:03d}_00_DEM.tif"
URL_WORLDCOVER = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{ns}{la:02d}{ew}{lo:03d}_Map.tif"
URL_GEBCO = "https://s3.us-west-2.amazonaws.com/us-west-2.opendata.source.coop/alexgleith/gebco-2024/GEBCO_2024.tif"
FES_GLOBAL = [r"F:\FES2022b_Ocean Tide"]
RES_DEM = 1 / 3600


# data sources
def global_catalog():
    f = CONFIG_DIR / "data_catalog_global.yml"
    if not f.exists():
        return None
    root = (yaml.safe_load(f.read_text(encoding="utf-8")).get("meta") or {}).get("root")
    if root and not Path(root).exists():
        print(f"  global catalog root {root} not found, using open downloads", flush=True)
        return None
    from hydromt import DataCatalog

    return DataCatalog(data_libs=[str(f)])


def from_global(dc, name, bbox):
    if dc is None or name not in dc.sources:
        return None
    try:
        da = dc.get_rasterdataset(name, bbox=bbox, buffer=2)
        da = da if isinstance(da, xr.DataArray) else da[list(da.data_vars)[0]]
        print(f"  {name}: global catalog {dict(da.sizes)}", flush=True)
        return da.load()
    except Exception as e:
        print(f"  {name}: global catalog failed ({type(e).__name__}: {e})", flush=True)
        return None


def ns(la):
    return ("N" if la >= 0 else "S"), abs(la)


def ew(lo):
    return ("E" if lo >= 0 else "W"), abs(lo)


def mosaic(urls, bbox):
    from rioxarray.merge import merge_arrays

    parts = []
    for u in urls:
        try:
            parts.append(rxr.open_rasterio(u, masked=True).squeeze(drop=True).rio.clip_box(*bbox).load())
        except Exception as e:
            print(f"    skip {u.rsplit('/', 1)[-1]} ({type(e).__name__})", flush=True)
    if not parts:
        return None
    return merge_arrays(parts) if len(parts) > 1 else parts[0]


def copdem_aws(bbox):
    urls = []
    for la in range(math.floor(bbox[1]), math.ceil(bbox[3])):
        for lo in range(math.floor(bbox[0]), math.ceil(bbox[2])):
            (n, a), (e, o) = ns(la), ew(lo)
            urls.append(URL_COPDEM.format(ns=n, la=a, ew=e, lo=o))
    return mosaic(urls, bbox)


def worldcover_aws(bbox):
    urls = []
    for la in range(math.floor(bbox[1] / 3) * 3, math.ceil(bbox[3] / 3) * 3, 3):
        for lo in range(math.floor(bbox[0] / 3) * 3, math.ceil(bbox[2] / 3) * 3, 3):
            (n, a), (e, o) = ns(la), ew(lo)
            urls.append(URL_WORLDCOVER.format(ns=n, la=a, ew=e, lo=o))
    return mosaic(urls, bbox)


def gebco_cog(bbox):
    return rxr.open_rasterio(URL_GEBCO, masked=True).squeeze(drop=True).rio.clip_box(*bbox).load()


def dem_grid(bbox):
    x = np.arange(bbox[0] + RES_DEM / 2, bbox[2], RES_DEM)
    y = np.arange(bbox[3] - RES_DEM / 2, bbox[1], -RES_DEM)
    return xr.DataArray(np.zeros((y.size, x.size), "float32"), coords={"y": y, "x": x}, dims=("y", "x")).rio.write_crs(4326)


def save_tif(da, f, nodata=np.nan):
    f.parent.mkdir(parents=True, exist_ok=True)
    da = da.rio.write_crs(4326)
    da.rio.write_nodata(nodata, encoded=False, inplace=True)
    da.rio.to_raster(f, compress="deflate")
    return f


# geometry
def polygonize(mask, transform):
    polys = [shape(g) for g, v in features.shapes(mask.astype("uint8"), mask=mask, transform=transform) if v == 1]
    return gpd.GeoSeries(polys, crs=4326).union_all() if polys else None


def largest_component(m):
    lab, n = ndimage.label(m)
    return m if n == 0 else lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)


def utm_epsg(bbox):
    lon, lat = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    return (32700 if lat < 0 else 32600) + int((lon + 180) // 6) + 1


def auto_obs_points(sea, focus, crs, n=4, offset_m=500):
    """Points on the coast inside the focus area, moved offset_m seaward, plus one offshore point."""
    sea_m = gpd.GeoSeries([sea], crs=4326).to_crs(crs).iloc[0]
    focus_m = gpd.GeoSeries([focus], crs=4326).to_crs(crs).iloc[0]
    coast = sea_m.boundary.intersection(focus_m)
    pts = {}
    if not coast.is_empty and coast.length > 0:
        lines = [g for g in getattr(coast, "geoms", [coast]) if g.length > 0]
        lengths = np.cumsum([g.length for g in lines])
        for k in range(n):
            target = (k + 0.5) / n * lengths[-1]
            i = int(np.searchsorted(lengths, target))
            p = lines[i].interpolate(target - (lengths[i - 1] if i else 0))
            inner = sea_m.intersection(p.buffer(offset_m * 2))
            q = inner.representative_point() if not inner.is_empty else p
            pts[f"Pantai_{k + 1}"] = q
    c = focus_m.centroid
    off = sea_m.intersection(c.buffer(15000))
    if not off.is_empty:
        far = max(getattr(off, "geoms", [off]), key=lambda g: g.area)
        pts["Lepas_pantai"] = far.representative_point()
    g = gpd.GeoSeries(list(pts.values()), crs=crs).to_crs(4326)
    return {k: [round(p.x, 5), round(p.y, 5)] for k, p in zip(pts, g)}


# steps
def prepare_static_data(p, d):
    dc = global_catalog()
    bd, bf = p["domain_bbox"], p["focus_bbox"]
    m = 0.05
    bdem = [bf[0] - m, bf[1] - m, bf[2] + m, bf[3] + m]
    ref = dem_grid(bdem)

    print("[1] GEBCO bathymetry", flush=True)
    bg = [bd[0] - 0.1, bd[1] - 0.1, bd[2] + 0.1, bd[3] + 0.1]
    gb = from_global(dc, "gebco", bg)
    gb = gb if gb is not None else gebco_cog(bg)
    save_tif(gb.astype("float32"), d / "topobathy" / "gebco.tif")

    print("[2] land elevation", flush=True)
    dems = []
    for name in ["deltadtm", "copdem"]:
        da = from_global(dc, name, bdem)
        if da is None and name == "copdem":
            da = copdem_aws(bdem)
        if da is None:
            print(f"  {name}: not available, skipped", flush=True)
            continue
        dems.append((name, da.rio.reproject_match(ref, resampling=Resampling.bilinear).astype("float32")))
    if not dems:
        raise RuntimeError("no land DEM readable (global catalog / CopDEM AWS)")

    print("[3] WorldCover", flush=True)
    wc = from_global(dc, "esa_worldcover", bdem)
    wc = wc if wc is not None else worldcover_aws(bdem)
    wc10 = wc.fillna(0).astype("uint8")
    save_tif(wc10, d / "landuse" / "worldcover.tif", nodata=0)
    wc30 = wc10.rio.reproject_match(ref, resampling=Resampling.nearest).values

    print("[4] sea polygon, domain, open boundary, obs points", flush=True)
    gb30 = gb.rio.reproject_match(ref, resampling=Resampling.bilinear).values
    water = np.isnan(dems[0][1].values) | (wc30 == 80) | (wc30 == 0)
    lab, _ = ndimage.label(water)
    hit = np.unique(lab[(lab > 0) & (gb30 < -2)])
    sea_hi = np.isin(lab, hit) & (lab > 0)
    for name, da in dems:
        v = da.values.copy()
        v[sea_hi] = np.nan
        save_tif(da.copy(data=v), d / "topobathy" / f"{name}.tif")

    sea = polygonize(largest_component(gb.values < 0), gb.rio.transform())
    dem_box = box(*bdem)
    sea = sea.difference(dem_box).union(polygonize(sea_hi, ref.rio.transform()) or dem_box.buffer(0))
    crs = p["crs"]
    (d / "domain").mkdir(parents=True, exist_ok=True)
    sea_m = gpd.GeoSeries([sea], crs=4326).to_crs(crs).buffer(0).simplify(10)
    gpd.GeoDataFrame(geometry=sea_m, crs=crs).to_file(d / "domain" / "laut.geojson")

    focus = gpd.GeoSeries([p["focus"]], crs=4326).to_crs(crs)
    gpd.GeoDataFrame(geometry=focus, crs=crs).to_file(d / "domain" / "area_fokus.geojson")
    dom = sea_m.union(focus).intersection(gpd.GeoSeries([box(*bd)], crs=4326).to_crs(crs))
    dom = gpd.GeoDataFrame(geometry=dom.buffer(0).simplify(200), crs=crs).explode(index_parts=False)
    dom = dom[dom.area > 1e6]
    dom.to_crs(4326).to_file(d / "domain" / "domain.geojson")

    edge = LineString([(bd[0], bd[1]), (bd[0], bd[3]), (bd[2], bd[3]), (bd[2], bd[1]), (bd[0], bd[1])])
    gpd.GeoDataFrame(geometry=gpd.GeoSeries([edge], crs=4326).to_crs(crs).buffer(3000), crs=crs) \
        .to_crs(4326).to_file(d / "domain" / "batas_terbuka.geojson")

    if not p.get("obs_points"):
        p["obs_points"] = auto_obs_points(sea, p["focus"], crs)
    obs = gpd.GeoDataFrame({"name": list(p["obs_points"])},
                           geometry=[Point(*v) for v in p["obs_points"].values()], crs=4326)
    obs.to_file(d / "domain" / "titik_obs.geojson")
    print(f"  domain {dom.to_crs(crs).area.sum() / 1e6:.0f} km2, sea {sea_m.area.sum() / 1e6:.0f} km2, "
          f"{len(obs)} obs points {list(p['obs_points'])}", flush=True)
    return [n for n, _ in dems]


def cut_fes(p, d):
    print("[5] FES2022b", flush=True)
    candidates = [p.get("fes_global")] + FES_GLOBAL
    files = []
    for c in candidates:
        if c and Path(c).exists():
            files = [f for f in sorted(glob.glob(os.path.join(c, "**", "*_fes2022.nc"), recursive=True))
                     if "load" not in f.lower()]
            if files:
                break
    if not files:
        raise RuntimeError(f"global FES2022b atlas not found in {candidates}")
    bd = p["domain_bbox"]
    lon, lat = (bd[0] - 0.5, bd[2] + 0.5), (bd[1] - 0.5, bd[3] + 0.5)
    out = d / "fes2022b" / "ocean_tide_20241025"
    out.mkdir(parents=True, exist_ok=True)
    for f in files:
        with xr.open_dataset(f) as ds:
            la = ds.lat.values
            sub = ds.sel(lon=slice(*lon), lat=slice(*lat) if la[0] < la[-1] else slice(*lat[::-1])).load()
        sub.to_netcdf(out / os.path.basename(f))


def cmems_reference(p, d):
    import copernicusmarine as cm

    print("[6] CMEMS daily zos reference (copernicusmarine login needed)", flush=True)
    b = p["download_bbox"]
    out = d / "cmems"
    out.mkdir(parents=True, exist_ok=True)
    cm.subset(dataset_id="cmems_mod_glo_phy_anfc_0.083deg_P1D-m", variables=["zos"],
              minimum_longitude=b[0], maximum_longitude=b[2], minimum_latitude=b[1], maximum_latitude=b[3],
              start_datetime="2024-11-01T00:00:00", end_datetime="2026-10-31T00:00:00",
              output_directory=str(out), output_filename="zos_harian_ref.nc", overwrite=True)


def entry(name, uri, dtype, driver, meta=None, rename=None, options=None):
    e = {"data_type": dtype, "uri": uri, "driver": {"name": driver}}
    if options:
        e["driver"]["options"] = options
    if meta:
        e["metadata"] = meta
    if rename:
        e["data_adapter"] = {"rename": {name: rename}}
    return e


def write_catalog(p, dem_names):
    n = p["name"]
    r = f"../data_static/{n}"
    k = {"meta": {"version": "v1.0.0", "name": f"data_static_{n}", "hydromt_version": ">1.0a,<2"}}
    for dn in dem_names:
        k[f"{dn}_{n}"] = entry(f"{dn}_{n}", f"{r}/topobathy/{dn}.tif", "RasterDataset", "rasterio",
                               {"category": "topography", "crs": 4326, "unit": "m+EGM2008"}, "elevtn")
    k[f"gebco_{n}"] = entry(f"gebco_{n}", f"{r}/topobathy/gebco.tif", "RasterDataset", "rasterio",
                            {"category": "bathymetry", "crs": 4326, "unit": "m+MSL"}, "elevtn")
    k[f"esa_worldcover_{n}"] = entry(f"esa_worldcover_{n}", f"{r}/landuse/worldcover.tif", "RasterDataset",
                                     "rasterio", {"category": "landuse", "crs": 4326, "nodata": 0}, "lulc")
    k["esa_worldcover_mapping"] = entry("esa_worldcover_mapping", "../data_static/landuse/esa_worldcover_mapping.csv",
                                        "DataFrame", "pandas", options={"index_col": 0})
    for e, f in [("laut", "domain/laut"), ("domain", "domain/domain"), ("area_fokus", "domain/area_fokus"),
                 ("batas_terbuka", "domain/batas_terbuka"), ("titik_obs", "domain/titik_obs"),
                 ("titik_batas", "batas/bnd_points")]:
        k[f"{e}_{n}"] = entry(f"{e}_{n}", f"{r}/{f}.geojson", "GeoDataFrame", "pyogrio")
    k["fes2022b"] = entry("fes2022b", f"{r}/fes2022b/ocean_tide_20241025/*_fes2022.nc", "Dataset", "dataset_xarray")
    k["cmems_zos_ref"] = entry("cmems_zos_ref", f"{r}/cmems/zos_harian_ref.nc", "RasterDataset", "raster_xarray",
                               {"crs": 4326})
    f = CONFIG_DIR / f"data_catalog_{n}.yml"
    f.write_text("# generated by tools/new_location.py\n" + yaml.safe_dump(k, sort_keys=False), encoding="utf-8")
    return f


def write_config(p, dem_names):
    n = p["name"]
    ref = [{"ref": f"area_fokus_{n}", "buffer_m": 15000, "level": 1},
           {"ref": f"area_fokus_{n}", "buffer_m": 5000, "level": 2},
           {"ref": f"area_fokus_{n}", "buffer_m": 0, "level": 3},
           {"coast_band": True, "level": 4}]
    ref += [{"bbox": b, "level": 5} for b in p.get("fine_bbox", [])]
    cfg = {
        "name": n, "runs_dir": "EWS", "catalog": f"data_catalog_{n}.yml", "catalog_global": "data_catalog_global.yml",
        "base_model": f"base_model/{n}", "sfincs_exe": "sfincs_exe/sfincs.exe",
        "msl_egm2008": p["msl"], "msl_source": p.get("msl_source", ""),
        "region_file": f"data_static/{n}/domain/area_fokus_input.geojson",
        "time": {"spinup_hours": 12, "forecast_hours": 72, "filter_pad_hours": 72},
        "boundary": {"points": f"titik_batas_{n}", "buffer_m": 12000, "cutoff_hours": 36, "order": 4, "dt_minutes": 10},
        "download": {"bbox": p["download_bbox"], "wind_bbox": p["wind_bbox"], "wind_res": 0.25, "wind_source": "auto"},
        "model": {"tspinup": 21600, "dthisout": 600, "dtmapout": 3600, "advection": 1, "alpha": 0.5, "baro": 0},
        "plot_points": list(p["obs_points"]),
        "warning": {"points": {}, "awas_area_km2": 1.0, "min_depth_m": 0.05, "map_res_m": 25},
        "cleanup": {"keep_days": 10},
        "build": {
            "crs": p["crs"], "res": 800, "rotated": True, "region": f"domain_{n}", "open_boundary": f"batas_terbuka_{n}",
            "obs_points": f"titik_obs_{n}", "sea": f"laut_{n}", "boundary_zmax": -3.0,
            "coast_band": {"buffer_m": 400, "ref": f"area_fokus_{n}", "ref_buffer_m": 500, "min_area_m2": 20000},
            "refinement": ref,
            "elevation": [{"elevation": f"{dn}_{n}"} for dn in dem_names] + [{"elevation": f"gebco_{n}", "offset_msl": True}],
            "roughness": {"lulc": f"esa_worldcover_{n}", "reclass_table": "esa_worldcover_mapping",
                          "manning_land": 0.04, "manning_sea": 0.02},
            "subgrid_pixels": 4,
        },
    }
    f = CONFIG_DIR / f"{n}.yml"
    f.write_text(f"# {n}, generated by tools/new_location.py. All times UTC.\n"
                 + yaml.safe_dump(cfg, sort_keys=False, default_flow_style=None), encoding="utf-8")
    return f


def boundary_points(root, f_out, spacing_m=5000):
    g = xr.open_dataset(Path(root) / "sfincs.nc")
    crs = int(g["mesh2d_crs"].attrs.get("epsg", 0)) or None
    b = g.mask.values == 2
    xy = np.c_[g.mesh2d_face_x.values[b], g.mesh2d_face_y.values[b]]
    g.close()
    keep = [0]
    for i in range(1, len(xy)):
        if np.min(np.hypot(*(xy[keep] - xy[i]).T)) >= spacing_m:
            keep.append(i)
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(*xy[keep].T), crs=crs).to_crs(4326)
    pts["index"] = np.arange(len(pts))
    Path(f_out).parent.mkdir(parents=True, exist_ok=True)
    pts.to_file(f_out)
    print(f"[8] boundary points: {len(pts)} (every ~{spacing_m / 1000:g} km)", flush=True)
    return pts


def check_obs_points(cfg, root):
    from hydromt_sfincs import SfincsModel
    from scipy.spatial import cKDTree

    sf = SfincsModel(root=str(root), mode="r")
    sf.read()
    msl = cfg["msl_egm2008"]
    grid, sbg = sf.quadtree_grid.data, sf.quadtree_subgrid.data
    obs = sf.observation_points.data.to_crs(sf.crs)
    _, i = cKDTree(grid.grid.face_coordinates).query(np.c_[obs.geometry.x, obs.geometry.y])
    out = pd.DataFrame({"zmin_m_MSL": np.round(sbg["z_zmin"].values[i] - msl, 2), "active": grid["mask"].values[i] > 0},
                       index=obs["name"].values)
    out["status"] = np.where(~out.active, "outside model", np.where(out.zmin_m_MSL < -0.5, "ok", "shallow/land, check"))
    print("[9] obs points (subgrid zmin):\n" + out.to_string(), flush=True)
    return out


def read_region(region):
    g = region_frame(region)
    polys = g[g.geom_type.isin(["Polygon", "MultiPolygon"])]
    if polys.empty:
        raise ValueError(f"{region}: no polygon (area of interest) found")
    pts = g[g.geom_type == "Point"]
    names = pts["name"] if "name" in pts else [f"Titik_{i + 1}" for i in range(len(pts))]
    obs = {str(n): [round(p.x, 5), round(p.y, 5)] for n, p in zip(names, pts.geometry)}
    return polys.union_all(), obs


def create_location(region, name, msl, msl_source="", offshore_deg=0.5, overwrite=False, skip_cmems=False):
    """Build everything a new location needs from an area-of-interest geojson (polygon; optional named points)."""
    tool = Path(__file__).resolve().parent
    sys.path.insert(0, str(tool))
    from build_base_model import build_base_model

    if msl is None:
        raise ValueError("msl (MSL of the local tide gauge in m EGM2008) is required for a new location")
    focus, obs = read_region(region)
    bf = [round(v, 4) for v in focus.bounds]
    bd = [round(bf[0] - offshore_deg, 2), round(bf[1] - offshore_deg, 2),
          round(bf[2] + offshore_deg, 2), round(bf[3] + offshore_deg, 2)]
    p = {"name": name, "msl": msl, "msl_source": msl_source, "focus": focus, "focus_bbox": bf, "domain_bbox": bd,
         "obs_points": obs, "crs": utm_epsg(bd),
         "download_bbox": [round(bd[0] - 0.2, 2), round(bd[1] - 0.2, 2), round(bd[2] + 0.2, 2), round(bd[3] + 0.2, 2)],
         "wind_bbox": [math.floor(bd[0] * 4) / 4, math.floor(bd[1] * 4) / 4,
                       math.ceil(bd[2] * 4) / 4, math.ceil(bd[3] * 4) / 4]}
    if (CONFIG_DIR / f"{name}.yml").exists() and not overwrite:
        raise FileExistsError(f"location {name} exists (config/{name}.yml), use overwrite")
    d = ROOT / "data_static" / name
    if d.exists() and overwrite:
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)
    print(f"== new location {name} | focus {bf} | domain {bd} | EPSG:{p['crs']} | MSL {msl} m EGM2008", flush=True)
    dem_names = prepare_static_data(p, d)
    gpd.GeoDataFrame(geometry=[focus], crs=4326).to_file(d / "domain" / "area_fokus_input.geojson")
    cut_fes(p, d)
    if not skip_cmems:
        cmems_reference(p, d)
    write_catalog(p, dem_names)
    f_cfg = write_config(p, dem_names)
    print(f"[7] catalog + config/{f_cfg.name} written", flush=True)

    cfg = load_config(name)
    root = Path(cfg["base_model"])
    # titik_batas entry must exist before the build reads the catalog; write a placeholder, replaced in step 8
    f_bnd = d / "batas" / "bnd_points.geojson"
    f_bnd.parent.mkdir(parents=True, exist_ok=True)
    gpd.GeoDataFrame({"index": [0]}, geometry=[Point(bd[0], bd[3])], crs=4326).to_file(f_bnd)
    build_base_model(name, out=root, overwrite=True)
    boundary_points(root, f_bnd)
    check = check_obs_points(cfg, root)
    summary = {"name": name, "base_model": str(root), "data_static": str(d), "config": str(f_cfg),
               "obs_points": check.reset_index().to_dict("records")}
    (d / "ringkasan_lokasi.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"== location {name} ready", flush=True)
    return name


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", required=True, help="geojson with the area-of-interest polygon (+ optional points)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--msl", type=float, required=True, help="local MSL in m EGM2008")
    ap.add_argument("--msl-source", default="")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--skip-cmems", action="store_true")
    a = ap.parse_args()
    create_location(a.region, a.name, a.msl, a.msl_source, overwrite=a.overwrite, skip_cmems=a.skip_cmems)
