#!/usr/bin/env python3
"""Build a display-only local terrain from documented Copernicus GeoTIFF tiles."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
EU_NOTICE = ("© DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, "
             "provided under COPERNICUS by the European Union and ESA; all rights reserved.")
TILES = ("Copernicus_DSM_COG_10_N43_00_E094_00_DEM", "Copernicus_DSM_COG_10_N43_00_E095_00_DEM")


def geopoints(lat, lon, east, north):
    """Convert the site tangent-plane mesh using the WGS 84 ellipsoid."""
    a, f = 6378137., 1. / 298.257223563
    b = a * (1. - f)
    e2 = f * (2 - f)
    phi, lam = np.deg2rad([lat, lon])
    rad = a / np.sqrt(1. - e2 * np.sin(phi)**2)
    origin = np.array([rad * np.cos(phi) * np.cos(lam), rad * np.cos(phi) * np.sin(lam),
                       rad * (1 - e2) * np.sin(phi)])
    u = np.array([-np.sin(lam), np.cos(lam), 0.])
    v = np.array([-np.sin(phi) * np.cos(lam), -np.sin(phi) * np.sin(lam), np.cos(phi)])
    x, y, z = np.moveaxis(origin + east[..., None] * u + north[..., None] * v, -1, 0)
    r = np.hypot(x, y)
    beta = np.arctan2(a * z, b * r)
    latitude = np.arctan2(z + (a*a/b/b - 1) * b * np.sin(beta)**3, r - e2 * a * np.cos(beta)**3)
    longitude = np.arctan2(y, x)
    height = r / np.cos(latitude) - a / np.sqrt(1 - e2 * np.sin(latitude)**2)
    return np.rad2deg(latitude), np.rad2deg(longitude), height


def sample(tiles, lat, lon):
    n = np.floor(lon * 3600).astype(int)
    # RasterPixelIsPoint. Tiepoints are centres of the samples at (0,0).
    y = (44 - lat) * 3600.
    x = (lon * 3600) - n
    y0 = np.floor(y).astype(int)
    result = np.zeros_like(lat)
    if not (y0.min() >= 0 and y0.max() < 3599):
        raise ValueError("DEM latitude lies outside the local cached tiles")
    for dt, weight in ((0, 1-x), (1, x)):
        col = n + dt
        e = col // 3600
        for meridian, v in tiles.items():
            valid = e == meridian
            ix, iy = (col[valid] % 3600), y0[valid]
            blend = y[valid] - iy
            result[valid] += weight[valid] * ((1 - blend) * v[iy, ix] + blend * v[iy + 1, ix])
        if not set(np.unique(e)).issubset(tiles):
            raise ValueError("DEM longitude lies outside the local cached tiles")
    if not np.isfinite(result).all() or np.any(result < -200) or np.any(result > 6500):
        raise ValueError("DEM contains unexpected depths or invalid samples")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tiles", type=Path, default=Path.home() / ".cache/cspaps/cdem-glo30")
    p.add_argument("--out", type=Path, default=ROOT / "src/cspaps/data/twin5/terrain.json")
    ns = p.parse_args()
    case = yaml.safe_load((ROOT / "cases/hami_phase1/case.yaml").read_text(encoding="utf-8"))
    lat, lon = (float(case["site"][key]) for key in ("latitude", "longitude"))
    tiles, sources = {}, []
    for name in TILES:
        file = ns.tiles / (name + ".tif")
        e = int(name.split("_E")[-1][:3])
        with Image.open(file) as im:
            scale, tie, keys = (im.tag_v2[i] for i in (33550, 33922, 34735))
            if (im.mode != "F" or im.size != (3600, 3600) or tie[3:5] != (e, 44.)
                    or (1025, 0, 1, 2) not in tuple(zip(*[iter(keys)]*4)) or not np.isclose(scale[0]*3600, 1)):
                raise ValueError(f"Unexpected Copernicus TIFF geometry in {file.name}")
            tiles[e] = np.asarray(im).copy()
        with file.open("rb") as stream:
            h = hashlib.sha256()
            for part in iter(lambda: stream.read(2**20), b""):
                h.update(part)
        sources.append(dict(tile=name, sha256=h.hexdigest(), url=f"https://copernicus-dem-30m.s3.amazonaws.com/{name}/{file.name}"))
    step, extent = 400, 36000
    axis = np.arange(-extent, extent + 1, step, dtype=float)
    east, north = np.meshgrid(axis, axis)
    lats, lons, curvature = geopoints(lat, lon, east, north)
    point = sample(tiles, lats, lons)
    center = float(point[len(axis)//2, len(axis)//2])
    z = np.asarray(point - center - curvature, dtype="<f4")
    data = dict(schema="hami-visual-terrain-1", source="Copernicus DEM GLO-30", license=EU_NOTICE,
                reference="https://registry.opendata.aws/copernicus-dem/", tiles=sources,
                origin=[lat, lon], verticalOriginM=center, shape=list(z.shape), stepM=step, extentM=extent,
                heights=base64.b64encode(z.tobytes()).decode("ascii"), minM=float(z.min()), maxM=float(z.max()),
                note="远景制图使用，工程镜位、塔基、光学遮挡和受热面网格维持原资料。")
    ns.out.parent.mkdir(parents=True, exist_ok=True)
    ns.out.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":"))+"\n", encoding="utf-8")
    print(f"{z.shape} · DEM centre {center:.2f} m · relative range {z.min():.0f}…{z.max():.0f} m")


if __name__ == "__main__":
    main()
