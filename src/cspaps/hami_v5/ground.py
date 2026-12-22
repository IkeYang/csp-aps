"""Ground DNI in the Hami east/north plane, sampled on the weather clock.

All mirrors see the weather, including withdrawn and unavailable ones. A projected
shadow in the viewer is not a meteorological observation or an optical loss.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

if __package__ == "hami_v5":  # Blender's isolated Python environment
    from hami_v4.exchange import encoded
    from hami_v4.sky import transmission
else:
    from ..hami_v4.exchange import encoded
    from ..hami_v4.sky import transmission

# Tower at (0, 0). Row 0 is north. Endpoints are grid nodes, not cell centres.
WEST, SOUTH, EAST, NORTH = -1000, -620, 1000, 1380
STEP = 10
X, Y = np.meshgrid(np.arange(WEST, EAST + STEP, STEP), np.arange(NORTH, SOUTH - STEP, -STEP))
XY = np.column_stack((X.ravel(), Y.ravel()))
SHADE = .95


@lru_cache(maxsize=48)
def _at(cells):
    """Cache immutable V4 knot fields, never a control mask or a live frame."""
    if not cells:
        return np.ones(X.shape)
    return transmission(XY, [cells])[0].reshape(X.shape)


def _cells(rows):
    return tuple(tuple(map(float, c)) for c in rows if c[3] > 0)


def surface(clear, clouds, phase, stride=1):
    """0.1 W/m² on the wire. A uniform field needs no raster payload."""
    clear = float(clear)
    if (not 0 <= clear <= 6553.5 or not 0 <= phase <= 1 or len(clouds) != 2
            or stride not in (1, 4)):
        raise ValueError("地面 DNI 的时间相位、采样间距或晴空输入无效")
    field = dict(bounds=[WEST, SOUTH, EAST, NORTH], step=STEP * stride, size=200 // stride + 1,
                 scale=.1, unit="W/m²", clear=clear, northUp=True)
    left, right = map(_cells, clouds)
    if clear == 0 or ((not left or phase == 1) and (not right or phase == 0)):
        return dict(field, constant=clear)
    a, b = (_at(group)[::stride, ::stride] for group in (left, right))
    values = clear * (a + float(phase) * (b - a))
    if not np.isfinite(values).all() or values.min() < 0 or values.max() > clear + 1.e-8:
        raise ValueError("地面 DNI 数据超出有效范围")
    if values.min() == values.max():
        return dict(field, constant=float(values.flat[0]))
    return dict(field, raster=encoded(np.rint(values * 10), "<u2"))


def thumbnail(clear, trans, clouds, phase):
    return dict(surface(clear, clouds, phase, stride=4), mean=float(clear * np.mean(trans)))


def distribution(clear, trans, clouds, phase, sectors, on):
    """Use unquantized per-mirror irradiance for all stats, not raster samples."""
    result = surface(clear, clouds, phase)
    values = np.asarray(trans, dtype=float) * clear
    sector = np.asarray(sectors, dtype=int)
    active = np.asarray(on, dtype=bool)
    if (not values.size or values.ndim != 1 or values.shape != sector.shape or values.shape != active.shape
            or not np.isfinite(values).all() or values.min() < 0 or values.max() > clear + 1.e-8
            or sector.min() < 0 or sector.max() >= 16):
        raise ValueError("逐镜 DNI、扇区和在投状态不一致")
    shaded = values < clear * SHADE
    counts = np.bincount(sector, minlength=16)
    totals = np.bincount(sector, weights=values, minlength=16)
    means = [float(t / n) if n else None for t, n in zip(totals, counts)]
    return dict(result, count=len(values), mean=float(values.mean()), minimum=float(values.min()),
                maximum=float(values.max()), shadeBelow=SHADE, shaded=int(shaded.sum()),
                shadedActive=int((shaded & active).sum()), sectorMean=means, sectorCount=counts.tolist())
