import math

import numpy as np
import pytest

from app.qa.geo import Projector, centroid_lonlat, is_valid_coordinate, utm_epsg_for
from tests.helpers import offset_lonlat


@pytest.mark.parametrize(
    ("lon", "lat"),
    [(-79.52, 8.98), (180, 90), (-180, -90), (0, 10), (10, 0)],
)
def test_valid_coordinates(lon: float, lat: float) -> None:
    assert is_valid_coordinate(lon, lat)


@pytest.mark.parametrize(
    ("lon", "lat"),
    [
        (0, 0),
        (0.0, 0.0),
        (None, 8.98),
        (-79.52, None),
        (math.nan, 8.98),
        (math.inf, 8.98),
        (-79.52, 91),
        (181, 8.98),
        ("-79.5", "8.9"),  # strings must be parsed upstream, not guessed here
        (True, 8.98),
    ],
)
def test_invalid_coordinates(lon: object, lat: object) -> None:
    assert not is_valid_coordinate(lon, lat)


@pytest.mark.parametrize(
    ("lon", "lat", "epsg"),
    [
        (-79.52, 8.98, 32617),  # Panama City -> 17N
        (151.21, -33.87, 32756),  # Sydney -> 56S
        (-74.0, 40.7, 32618),  # New York -> 18N
        (-180.0, 10.0, 32601),
        (180.0, 10.0, 32660),  # clamp: 180 E belongs to zone 60
    ],
)
def test_utm_epsg_for(lon: float, lat: float, epsg: int) -> None:
    assert utm_epsg_for(lon, lat) == epsg


def test_centroid() -> None:
    assert centroid_lonlat(np.array([]), np.array([])) is None
    assert centroid_lonlat(np.array([0.0, 2.0]), np.array([4.0, 6.0])) == (1.0, 5.0)


def test_projector_round_trip_is_centimetre_exact() -> None:
    proj = Projector(32617)
    lons, lats = np.array([-79.52]), np.array([8.98])
    xs, ys = proj.to_meters(lons, lats)
    back_lon, back_lat = proj.to_degrees(xs, ys)
    assert back_lon[0] == pytest.approx(-79.52, abs=1e-9)
    assert back_lat[0] == pytest.approx(8.98, abs=1e-9)


def test_offset_helper_produces_exact_metric_distance() -> None:
    lon, lat = offset_lonlat(-79.52, 8.98, 30.0, 40.0)
    proj = Projector(32617)
    xs, ys = proj.to_meters(np.array([-79.52, lon]), np.array([8.98, lat]))
    assert math.hypot(xs[1] - xs[0], ys[1] - ys[0]) == pytest.approx(50.0, abs=1e-6)


def test_projector_rejects_geographic_crs() -> None:
    with pytest.raises(ValueError, match="not a projected CRS"):
        Projector(4326)
