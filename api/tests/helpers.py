"""Geometry helpers for building known-answer scenarios.

Known-answer tests need points at *exact* metric offsets ("40 m north of the
pole"). Offsetting in degrees would only be approximate, so ``offset_lonlat``
goes through the same UTM projection the engine uses: project, add meters,
unproject. The engine's measured distance must then match the planted offset
to within centimeters.
"""

from __future__ import annotations

import numpy as np

from app.qa.geo import Projector, utm_epsg_for

#: Somewhere in central Panama City (UTM zone 17N).
BASE_LON = -79.52
BASE_LAT = 8.98


def offset_lonlat(lon: float, lat: float, dx_m: float, dy_m: float) -> tuple[float, float]:
    """Return the WGS84 position ``dx_m`` east and ``dy_m`` north of ``(lon, lat)``."""
    proj = Projector(utm_epsg_for(lon, lat))
    xs, ys = proj.to_meters(np.array([lon]), np.array([lat]))
    lons, lats = proj.to_degrees(xs + dx_m, ys + dy_m)
    return float(lons[0]), float(lats[0])
