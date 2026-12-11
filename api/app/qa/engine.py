"""Orchestrates a QA run: prepare data once, then apply every rule per point.

Pipeline:

1. Validate coordinates and normalize IDs for both layers.
2. Pick a projected CRS (UTM zone of the reference centroid unless forced)
   and project all valid points to meters once.
3. Build two STRtrees: reference (nearest asset) and survey (double capture).
4. Run the bulk spatial queries in vectorized form.
5. Walk the survey in input order, calling the pure rule functions from
   :mod:`app.qa.checks` with the precomputed facts.

Rule interplay (deliberate short-circuits, so one root cause does not produce
a cascade of misleading issues):

* invalid coordinates -> no spatial rules for that point (distance is unknown);
* missing ID -> no ID rules (nothing to match on);
* ``NOT_IN_REFERENCE`` -> no retired/out-of-position rules (no matched asset).

Spatial rules (double capture, outside buffers) still apply to points with a
missing or unknown ID, because they depend only on position.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence

import numpy as np

from . import checks
from .geo import DEFAULT_EPSG, FloatArray, Projector, centroid_lonlat, utm_epsg_for
from .geo import is_valid_coordinate as _valid
from .ids import normalize_id
from .models import (
    Issue,
    PointResult,
    PointStatus,
    QAReport,
    QASettings,
    QASummary,
    ReferenceAsset,
    Severity,
    SurveyPoint,
)
from .spatial import IntArray, SpatialIndex


class _ProjectedLayer:
    """Valid-coordinate subset of a layer, projected to meters.

    ``xy_by_index`` lets the engine look up any input point's projected
    position in O(1); invalid points are simply absent.
    """

    def __init__(self, lons: list[float | None], lats: list[float | None], proj: Projector):
        valid = [i for i, (lon, lat) in enumerate(zip(lons, lats, strict=True)) if _valid(lon, lat)]
        self.indices: IntArray = np.asarray(valid, dtype=np.intp)
        self.lons: FloatArray = np.asarray([lons[i] for i in valid], dtype=np.float64)
        self.lats: FloatArray = np.asarray([lats[i] for i in valid], dtype=np.float64)
        self.xs, self.ys = proj.to_meters(self.lons, self.lats)
        self.xy_by_index: dict[int, tuple[float, float]] = {
            int(i): (float(x), float(y))
            for i, x, y in zip(self.indices, self.xs, self.ys, strict=True)
        }

    def index(self) -> SpatialIndex:
        return SpatialIndex(self.xs, self.ys, self.indices)


def choose_epsg(
    reference: Sequence[ReferenceAsset], survey: Sequence[SurveyPoint], forced: int | None = None
) -> int:
    """Return the projected CRS for distance math.

    The reference layer drives the choice because it is the authoritative
    extent; the survey is used only if the reference has no valid positions.
    """
    if forced is not None:
        return forced
    for layer in (reference, survey):
        pts = [(p.lon, p.lat) for p in layer if _valid(p.lon, p.lat)]
        if pts:
            arr = np.asarray(pts, dtype=np.float64)
            centre = centroid_lonlat(arr[:, 0], arr[:, 1])
            if centre is not None:
                return utm_epsg_for(*centre)
    return DEFAULT_EPSG


def _status_for(issues: Sequence[Issue]) -> PointStatus:
    if any(i.severity is Severity.ERROR for i in issues):
        return PointStatus.ERROR
    if issues:
        return PointStatus.WARNING
    return PointStatus.OK


def _bbox(
    *layers: _ProjectedLayer,
) -> tuple[float, float, float, float] | None:
    lons = np.concatenate([layer.lons for layer in layers])
    lats = np.concatenate([layer.lats for layer in layers])
    if lons.size == 0:
        return None
    return (float(lons.min()), float(lats.min()), float(lons.max()), float(lats.max()))


def run_qa(
    reference: Sequence[ReferenceAsset],
    survey: Sequence[SurveyPoint],
    settings: QASettings | None = None,
) -> QAReport:
    """Validate ``survey`` against ``reference`` and return one result per survey point.

    Inputs are never modified; results reference the original (read-only)
    attribute mappings. Results are returned in survey input order.
    """
    settings = settings or QASettings()
    projector = Projector(choose_epsg(reference, survey, settings.epsg))
    placeholders = settings.placeholder_ids

    ref_layer = _ProjectedLayer([a.lon for a in reference], [a.lat for a in reference], projector)
    srv_layer = _ProjectedLayer([p.lon for p in survey], [p.lat for p in survey], projector)
    ref_index = ref_layer.index()

    # Reference lookup by normalized ID. A list, because inventories sometimes
    # contain the same ID twice; we then compare with the nearest candidate.
    ref_keys = [normalize_id(a.asset_id, placeholders) for a in reference]
    ref_by_key: dict[str, list[int]] = defaultdict(list)
    for i, key in enumerate(ref_keys):
        if key is not None:
            ref_by_key[key].append(i)

    srv_keys = [normalize_id(p.point_id, placeholders) for p in survey]
    duplicate_ids = checks.find_duplicate_ids(srv_keys)
    spatial_dups = checks.find_spatial_duplicates(
        srv_layer.index().self_pairs_within(settings.spatial_duplicate_m)
    )

    # Nearest reference asset for every valid survey point, in one bulk query.
    nearest = ref_index.nearest(srv_layer.xs, srv_layer.ys)
    nearest_by_index: dict[int, tuple[int, float]] = {
        int(i): (int(j), float(d))
        for i, j, d in zip(srv_layer.indices, nearest.indices, nearest.distances, strict=True)
        if j >= 0
    }

    results: list[PointResult] = []
    for i, point in enumerate(survey):
        issues: list[Issue] = []
        key = srv_keys[i]
        xy = srv_layer.xy_by_index.get(i)

        if (issue := checks.check_invalid_coordinates(point.lon, point.lat)) is not None:
            issues.append(issue)

        nearest_id: str | None = None
        nearest_dist: float | None = None
        if i in nearest_by_index:
            j, nearest_dist = nearest_by_index[i]
            # A reference asset without a usable ID is still a valid neighbour;
            # label it by row so the hint stays actionable.
            nearest_id = ref_keys[j] or f"reference row {j}"

        matched_id: str | None = None
        matched_dist: float | None = None
        if key is None:
            if (issue := checks.check_missing_id(point.point_id, placeholders)) is not None:
                issues.append(issue)
        else:
            if (issue := checks.check_duplicate_id(key, duplicate_ids.get(i, []))) is not None:
                issues.append(issue)
            candidates = ref_by_key.get(key, [])
            issue = checks.check_not_in_reference(key, bool(candidates), nearest_id, nearest_dist)
            if issue is not None:
                issues.append(issue)
            else:
                ref_i, matched_dist = _closest_candidate(candidates, xy, ref_layer)
                matched_id = key
                retired = checks.check_retired(
                    key, reference[ref_i].status, settings.retired_statuses
                )
                if retired is not None:
                    issues.append(retired)
                oop = checks.check_out_of_position(key, matched_dist, settings.tolerance_m)
                if oop is not None:
                    issues.append(oop)

        if xy is not None:
            issue = checks.check_spatial_duplicate(
                spatial_dups.get(i, []), settings.spatial_duplicate_m
            )
            if issue is not None:
                issues.append(issue)
            issue = checks.check_outside_buffers(nearest_id, nearest_dist, settings.buffer_rings_m)
            if issue is not None:
                issues.append(issue)

        results.append(
            PointResult(
                index=i,
                point_id=point.point_id,
                normalized_id=key,
                lon=point.lon,
                lat=point.lat,
                status=_status_for(issues),
                issues=tuple(issues),
                matched_id=matched_id,
                matched_distance_m=matched_dist,
                nearest_id=nearest_id,
                nearest_distance_m=nearest_dist,
                buffer_ring_m=checks.buffer_ring_for(nearest_dist, settings.buffer_rings_m),
                attributes=point.attributes,
            )
        )

    by_status = Counter(r.status for r in results)
    by_code = Counter(issue.code for r in results for issue in r.issues)
    summary = QASummary(
        total_points=len(results),
        reference_count=len(reference),
        by_status={s: by_status.get(s, 0) for s in PointStatus},
        by_code=dict(sorted(by_code.items())),
        bbox=_bbox(ref_layer, srv_layer),
        epsg=projector.epsg,
    )
    return QAReport(results=tuple(results), summary=summary, settings=settings)


def _closest_candidate(
    candidates: list[int], xy: tuple[float, float] | None, ref_layer: _ProjectedLayer
) -> tuple[int, float | None]:
    """Pick the reference candidate to compare with and its distance in meters.

    With a single candidate this is just a lookup. With several (duplicate IDs
    in the reference) the nearest positioned one wins, which gives the survey
    point the benefit of the doubt. Distance is ``None`` when it cannot be
    measured (survey or every candidate lacks valid coordinates).
    """
    if xy is None:
        return candidates[0], None
    best: tuple[int, float | None] = (candidates[0], None)
    for c in candidates:
        cxy = ref_layer.xy_by_index.get(c)
        if cxy is None:
            continue
        d = float(np.hypot(cxy[0] - xy[0], cxy[1] - xy[1]))
        if best[1] is None or d < best[1]:
            best = (c, d)
    return best
