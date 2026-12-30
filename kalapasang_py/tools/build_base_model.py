"""Build the quadtree base model of one location (once per location, not every run).

Follows notebook 02_uji_coba/05_skema_murni/01_build_quadtree; settings from `build:` in config/<location>.yml.
python tools/build_base_model.py --location jakarta [--out base_model/jakarta_new] [--overwrite]
"""
import argparse
import shutil
import sys
from pathlib import Path

import geopandas as gpd
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT, load_config  # noqa: E402


def geom(sf, name, crs):
    return sf.data_catalog.get_geodataframe(name).to_crs(crs).union_all()


def refinement_polygons(sf, b, gdf_region, crs):
    band = None
    if "coast_band" in b:
        c = b["coast_band"]
        sea = sf.data_catalog.get_geodataframe(b["sea"], bbox=tuple(gdf_region.to_crs(4326).total_bounds))
        coast = sea.to_crs(crs).boundary.buffer(c["buffer_m"]).union_all()
        if c.get("ref"):
            coast = coast.intersection(geom(sf, c["ref"], crs).buffer(c.get("ref_buffer_m", 0)))
        band = gpd.GeoSeries([coast], crs=crs).explode()
        band = band[band.area > c.get("min_area_m2", 0)].union_all()

    geoms, levels = [], []
    for r in b["refinement"]:
        if r.get("coast_band"):
            g = band
        elif "ref" in r:
            g = geom(sf, r["ref"], crs).buffer(r.get("buffer_m", 0))
        else:
            g = gpd.GeoSeries([box(*r["bbox"])], crs=4326).to_crs(crs).iloc[0]
        for bb in r.get("add_bbox", []):
            g = g.union(gpd.GeoSeries([box(*bb)], crs=4326).to_crs(crs).iloc[0])
        geoms.append(g)
        levels.append(r["level"])
    gdf = gpd.GeoDataFrame({"refinement_level": levels}, geometry=geoms, crs=crs)
    gdf["geometry"] = gdf.intersection(gdf_region.to_crs(crs).union_all().buffer(b.get("region_buffer_m", 1000)))
    return gdf.explode(index_parts=False).reset_index(drop=True)


def elevation_list(b, msl):
    out = []
    for e in b["elevation"]:
        d = {"elevation": e["elevation"]}
        if e.get("offset_msl"):
            d["offset"] = msl
        elif "offset" in e:
            d["offset"] = e["offset"]
        out.append(d)
    return out


def build_base_model(location, out=None, overwrite=False):
    from hydromt import log
    from hydromt_sfincs import SfincsModel

    cfg = load_config(location)
    b = cfg["build"]
    msl = cfg["msl_egm2008"]
    crs = f"EPSG:{b['crs']}"
    root = Path(out) if out else ROOT / "base_model" / f"{cfg['name']}_new"
    if not root.is_absolute():
        root = ROOT / root
    if root.exists():
        if not overwrite:
            raise FileExistsError(f"{root} exists, use --overwrite or another --out")
        shutil.rmtree(root)
    root.mkdir(parents=True)

    log.initialize_logging()
    log.set_log_level(log_level=20)
    log._add_filehandler(root / "hydromt_sfincs.log")
    libs = [k for k in (cfg.get("catalog_global"), cfg["catalog"]) if k]
    sf = SfincsModel(data_libs=libs, root=str(root), mode="w", write_gis=True)

    gdf_region = sf.data_catalog.get_geodataframe(b["region"])
    region_file = root / "gis_input_region.geojson"
    gdf_region.to_file(region_file)
    gdf_ref = refinement_polygons(sf, b, gdf_region, crs)
    print(f"[1/6] quadtree grid res {b['res']} m, {len(gdf_ref)} refinement polygons", flush=True)
    sf.quadtree_grid.create_from_region(region={"geom": str(region_file)}, res=b["res"],
                                        rotated=b.get("rotated", True), crs=b["crs"], refinement_polygons=gdf_ref)

    elev = elevation_list(b, msl)
    print("[2/6] elevation:", [e["elevation"] for e in elev], flush=True)
    sf.quadtree_elevation.create(elevation_list=elev, buffer_cells=1)

    print("[3/6] active mask + open boundary", flush=True)
    sf.quadtree_mask.create_active(include_polygon=str(region_file))
    bnd_file = root / "gis_input_open_boundary.geojson"
    sf.data_catalog.get_geodataframe(b["open_boundary"]).to_file(bnd_file)
    sf.quadtree_mask.create_boundary(btype="waterlevel", zmax=msl + b["boundary_zmax"],
                                     include_polygon=str(bnd_file), reset_bounds=True)
    sf.quadtree_grid.cut_inactive_cells()

    k = b["roughness"]
    rough = [{"lulc": k["lulc"], "reclass_table": k["reclass_table"]}]
    print("[4/6] roughness", flush=True)
    sf.quadtree_roughness.create(roughness_list=rough, manning_land=k["manning_land"],
                                 manning_sea=k["manning_sea"], rgh_lev_land=msl)
    print(f"[5/6] subgrid {b['subgrid_pixels']} pixels/cell", flush=True)
    sf.quadtree_subgrid.create(elevation_list=elev, roughness_list=rough, nr_subgrid_pixels=b["subgrid_pixels"],
                               write_dep_tif=True, write_man_tif=True)

    obs_file = root / "gis_input_obs.geojson"
    sf.data_catalog.get_geodataframe(b["obs_points"]).to_file(obs_file)
    sf.observation_points.create(locations=str(obs_file))
    sf.write()
    for f in root.glob("gis_input_*.geojson"):
        f.unlink()
    mask = sf.quadtree_grid.data["mask"].values
    print(f"[6/6] done -> {root}: active cells {int((mask > 0).sum())}, boundary cells {int((mask == 2).sum())}")
    return root


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--location", default="jakarta")
    p.add_argument("--out", default=None)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    build_base_model(a.location, a.out, a.overwrite)
