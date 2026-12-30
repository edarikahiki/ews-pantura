"""Stage 3: copy the base model and add time, hybrid boundary, wind, settings and initial water level.

Follows notebook 11_hibrid_oktober_2026/01_update_forcing_hibrid.
python 03_setup_model.py --run EWS/jakarta/20261220_00
"""
import argparse
import math
import shutil
from pathlib import Path

import numpy as np
import xarray as xr
import xugrid as xu
from pyproj import Transformer
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from common import hydromt_logging, load_config, read_info, run_times, write_info

# subgrid/ only holds GeoTIFFs for maps (not read by SFINCS); postprocess reads them from the base model
IGNORE = shutil.ignore_patterns("sfincs_his*", "sfincs_map*", "*.rst", "sfincs.log*", "*.asli", "*restart*",
                                "sfincs_run.log", "sfincs_ini.*", "subgrid", "hydromt_sfincs.log")


def write_run_catalog(data_dir, f_boundary, f_wind):
    f = data_dir / "data_catalog_run.yml"
    text = f"""meta:
  version: v1.0.0
  hydromt_version: '>1.0a,<2'
batas_hibrid:
  data_type: GeoDataset
  uri: {Path(f_boundary).as_posix()}
  driver:
    name: geodataset_xarray
  metadata:
    category: ocean
    crs: 4326
    unit: m MSL
"""
    if f_wind:
        text += f"""angin:
  data_type: RasterDataset
  uri: {Path(f_wind).as_posix()}
  driver:
    name: raster_xarray
  metadata:
    category: meteo
    crs: 4326
"""
    f.write_text(text, encoding="utf-8")
    return f


def uv_links(grid):
    mu, mu1, mu2 = grid["mu"].values, grid["mu1"].values - 1, grid["mu2"].values - 1
    nu, nu1, nu2 = grid["nu"].values, grid["nu1"].values - 1, grid["nu2"].values - 1
    nm, nmu = [], []
    for ic in range(mu.size):
        for kind, n1, n2 in ((mu[ic], mu1[ic], mu2[ic]), (nu[ic], nu1[ic], nu2[ic])):
            for t in ((n1,) if kind <= 0 else (n1, n2)):
                if t >= 0:
                    nm.append(ic)
                    nmu.append(t)
    return np.array(nm), np.array(nmu)


def max_window(t0, t_model, t_end):
    """zsmax window (s) with a boundary at t0, so postprocess can leave the spin-up out of the maximum map."""
    spin, fc = int((t0 - t_model).total_seconds()), int((t_end - t0).total_seconds())
    return math.gcd(spin, fc) or spin + fc


def initial_water_level(sf, msl):
    """Sea cells connected to the boundary start at MSL, the rest dry."""
    grid = sf.quadtree_grid.data
    sbg = sf.quadtree_subgrid.data
    nm, nmu = uv_links(grid)
    mask = grid["mask"].values
    open_ = sbg["uv_zmin"].values < msl
    g = coo_matrix((np.ones(open_.sum()), (nm[open_], nmu[open_])), shape=(mask.size, mask.size))
    _, label = connected_components(g, directed=False)
    sea = np.isin(label, label[mask == 2]) & (sbg["z_zmin"].values < msl)
    zs = xu.UgridDataArray(xr.DataArray(np.where(sea, msl, -9999.0), dims=(grid.grid.face_dimension,), name="zs"),
                           grid.grid)
    zs.attrs.update(standard_name="initial water level", unit="m+ref")
    sf.quadtree_grid.set(zs, name="zs")
    sf.config.set("inifile", "sfincs_ini.nc")
    sf.config.set("zsini", msl)
    print(f"initial water level: active {(mask > 0).sum()}, wet {sea.sum()}", flush=True)


def setup_model(run):
    from hydromt_sfincs import SfincsModel

    run = Path(run)
    info = read_info(run)
    cfg = load_config(info["lokasi"])
    t0, t_model, t_end, _ = run_times(info)
    files = info["files"]
    f_catalog = write_run_catalog(run / "data", files["boundary"], files.get("wind"))

    root = run / "model"
    if root.exists():
        shutil.rmtree(root)
    shutil.copytree(cfg["base_model"], root, ignore=IGNORE)
    msl = cfg["msl_egm2008"]

    hydromt_logging(30)
    libs = [k for k in (cfg.get("catalog_global"), cfg["catalog"], str(f_catalog)) if k]
    sf = SfincsModel(data_libs=libs, root=str(root), mode="r+", write_gis=False)
    sf.config.update({"tref": t_model.to_pydatetime(), "tstart": t_model.to_pydatetime(),
                      "tstop": t_end.to_pydatetime()})
    sf.water_level.create(geodataset="batas_hibrid", offset=msl, buffer=cfg["boundary"]["buffer_m"], merge=False)
    if "angin" in sf.data_catalog.sources:
        sf.wind.create(wind="angin")
    else:
        print("PERINGATAN: no wind", flush=True)

    x, y = sf.quadtree_grid.data.grid.face_coordinates.T
    active = sf.quadtree_grid.data["mask"].values > 0
    _, lat = Transformer.from_crs(sf.crs.to_epsg() or 32748, 4326, always_xy=True).transform(x[active], y[active])
    m = cfg["model"]
    sf.config.update({
        "tspinup": m["tspinup"], "dthisout": m["dthisout"], "dtmapout": m["dtmapout"],
        "dtmaxout": max_window(t0, t_model, t_end), "dtrstout": 0,
        "advection": m["advection"], "alpha": m["alpha"], "baro": m["baro"], "latitude": round(float(lat.mean()), 2),
    })
    initial_water_level(sf, msl)
    sf.write()
    sf.quadtree_initial_conditions.write()

    # SFINCS v2.4.0 reads the initial water level from .bin
    with xr.open_dataset(root / "sfincs_ini.nc") as ds:
        ds["zs"].values.astype("float32").tofile(root / "sfincs_ini.bin")
    (root / "sfincs_ini.nc").unlink()
    inp = root / "sfincs.inp"
    inp.write_text(inp.read_text().replace("sfincs_ini.nc", "sfincs_ini.bin"))
    info["files"]["model"] = str(root)
    write_info(run, info)
    return root


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    setup_model(p.parse_args().run)
