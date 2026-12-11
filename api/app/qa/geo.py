"""Coordinate validation and projection to meters.

Why project to UTM instead of using haversine?

* Every threshold in this product is in meters (15 m tolerance, 2 m double
  capture, 30/50 m rings), and the spatial index (Shapely ``STRtree``) works on
  planar coordinates. Feeding it degrees would make "within 2 m" meaningless,
  because one degree of longitude shrinks with latitude.
* Haversine gives great-circle distances but cannot drive an R-tree radius
  query, so we would need a degree-based pre-filter plus a haversine refine
  step: more code, more edge cases.
* Projecting once to the local UTM zone gives true planar meters. Inside a
  zone the UTM scale factor stays within 0.9996-1.0010, i.e. at most ~0.1 %
  error (about 1.5 cm at 15 m). That is two orders of magnitude below
  consumer GPS accuracy (2-5 m), so it never changes a QA verdict.

For Panama City (about 79.5 W, 9.0 N) the zone is 17N, EPSG:32617. The zone is
chosen from the data rather than hard-coded so the engine also works for other
regions. Known limitation: a dataset that spans several zones (hundreds of km)
is measured in the zone of its centroid, which loses accuracy at the far
edges; survey QA jobs are local, so this is acceptable and documented.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray
from pyproj import CRS, Transformer

WGS84_EPSG = 4326
#: Fallback zone when no valid coordinates exist at all (nothing to measure,
#: but the summary still reports a CRS). 17N matches the sample data region.
DEFAULT_EPSG = 32617

FloatArray = NDArray[np.float64]


def is_valid_coordinate(lon: object, lat: object) -> bool:
    """Return ``True`` if ``(lon, lat)`` is a usable WGS84 position.

    Rejected: missing values, non-numbers (including booleans), NaN/inf,
    longitude outside [-180, 180], latitude outside [-90, 90], and exactly
    ``(0, 0)``. "Null Island" is a real place in the Gulf of Guinea, but in
    asset data it is almost always a device or export default, not a pole.
    """
    if isinstance(lon, bool) or isinstance(lat, bool):
        return False
    if not (isinstance(lon, int | float) and isinstance(lat, int | float)):
        return False
    if not (math.isfinite(lon) and math.isfinite(lat)):
        return False
    if not (-180.0 <= lon <= 180.0 and -90.0 <= lat <= 90.0):
        return False
    return not (lon == 0 and lat == 0)


def utm_epsg_for(lon: float, lat: float) -> int:
    """Return the EPSG code of the WGS84 UTM zone containing ``(lon, lat)``.

    Zones are 6 degrees wide starting at 180 W; the northern hemisphere uses
    EPSG 326xx and the southern 327xx. The special zones around Norway and
    Svalbard are ignored: the error from using the regular zone there is small
    and well inside GPS accuracy.
    """
    zone = min(int((lon + 180.0) // 6.0) + 1, 60)
    return (32600 if lat >= 0 else 32700) + zone


def centroid_lonlat(lons: FloatArray, lats: FloatArray) -> tuple[float, float] | None:
    """Arithmetic mean of positions, or ``None`` for empty input.

    A plain mean is enough to pick a UTM zone for a local dataset. It would be
    wrong for data straddling the antimeridian, which is out of scope here.
    """
    if lons.size == 0:
        return None
    return float(np.mean(lons)), float(np.mean(lats))


@lru_cache(maxsize=16)
def _transformers(epsg: int) -> tuple[Transformer, Transformer]:
    """Build (forward, inverse) transformers once per CRS.

    Creating a ``Transformer`` parses CRS definitions and is far slower than
    using one, so they are cached. ``always_xy=True`` keeps (lon, lat) order
    regardless of the axis order declared by EPSG:4326.
    """
    target = CRS.from_epsg(epsg)
    if not target.is_projected:
        raise ValueError(f"EPSG:{epsg} is not a projected CRS; distances need meters")
    forward = Transformer.from_crs(WGS84_EPSG, target, always_xy=True)
    inverse = Transformer.from_crs(target, WGS84_EPSG, always_xy=True)
    return forward, inverse


class Projector:
    """Converts between WGS84 degrees and a projected CRS in meters."""

    def __init__(self, epsg: int) -> None:
        """Create a projector for ``epsg``; raises ``ValueError`` if it is not projected."""
        self.epsg = epsg
        self._forward, self._inverse = _transformers(epsg)

    def to_meters(self, lons: FloatArray, lats: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Project arrays of lon/lat degrees to x/y meters."""
        xs, ys = self._forward.transform(lons, lats)
        return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)

    def to_degrees(self, xs: FloatArray, ys: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Inverse of :meth:`to_meters`."""
        lons, lats = self._inverse.transform(xs, ys)
        return np.asarray(lons, dtype=np.float64), np.asarray(lats, dtype=np.float64)
