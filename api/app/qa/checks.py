"""The QA rules from PLAN.md section 2, one pure function per rule.

Each function receives exactly the facts it needs (already-computed IDs,
distances, statuses) and returns an :class:`Issue` or ``None``. Nothing here
touches files, projections or the spatial index. That split matters:

* every rule can be unit-tested with literal numbers ("40 m with a 15 m
  tolerance is an error") without building geometries;
* the expensive spatial work is done once, in bulk, by the engine, not
  repeated inside each rule.

The two "layer-wide" rules (duplicate IDs and double captures) cannot be
decided point by point, so they have a ``find_*`` helper that scans the layer
once and returns the affected indices.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Iterable, Sequence

from .geo import is_valid_coordinate
from .ids import canonical_id
from .models import CheckCode, Issue


def _fmt(meters: float) -> str:
    return f"{meters:.1f} m"


def check_invalid_coordinates(lon: object, lat: object) -> Issue | None:
    """INVALID_COORDINATES: position is empty, out of range or exactly (0, 0)."""
    if is_valid_coordinate(lon, lat):
        return None
    return Issue(
        CheckCode.INVALID_COORDINATES,
        "Coordinates are missing, out of range or (0, 0); spatial checks were skipped.",
    )


def check_missing_id(raw_id: object, placeholders: Collection[str]) -> Issue | None:
    """MISSING_ID: ID is blank or a placeholder such as NULL, N/A or ``-``."""
    if canonical_id(raw_id) not in placeholders:
        return None
    return Issue(CheckCode.MISSING_ID, "Asset ID is empty or a placeholder value.")


def find_duplicate_ids(normalized_ids: Sequence[str | None]) -> dict[int, list[int]]:
    """Map each index whose normalized ID repeats to the other indices sharing it.

    Missing IDs (``None``) are ignored here; they are reported as MISSING_ID.
    """
    positions: dict[str, list[int]] = defaultdict(list)
    for i, key in enumerate(normalized_ids):
        if key is not None:
            positions[key].append(i)
    duplicates: dict[int, list[int]] = {}
    for group in positions.values():
        if len(group) > 1:
            for i in group:
                duplicates[i] = [j for j in group if j != i]
    return duplicates


def check_duplicate_id(normalized_id: str, other_indices: Sequence[int]) -> Issue | None:
    """DUPLICATE_ID: the same normalized ID appears elsewhere in the survey."""
    if not other_indices:
        return None
    rows = ", ".join(str(i) for i in other_indices)
    return Issue(
        CheckCode.DUPLICATE_ID,
        f"ID {normalized_id} also appears at survey row(s) {rows}.",
        related_id=normalized_id,
    )


def check_not_in_reference(
    normalized_id: str,
    in_reference: bool,
    nearest_id: str | None,
    nearest_distance_m: float | None,
) -> Issue | None:
    """NOT_IN_REFERENCE: ID has no match; the nearest asset is offered as a hint.

    The hint helps a reviewer spot typos: a point labeled ``PAN-00123`` sitting
    3 m from ``PAN-000123`` is probably a keying error, not a new asset.
    """
    if in_reference:
        return None
    message = f"ID {normalized_id} is not in the reference layer."
    if nearest_id is not None and nearest_distance_m is not None:
        message += f" Nearest asset: {nearest_id} at {_fmt(nearest_distance_m)}."
    return Issue(
        CheckCode.NOT_IN_REFERENCE,
        message,
        related_id=nearest_id,
        distance_m=nearest_distance_m,
    )


def check_retired(
    matched_id: str, reference_status: object, retired_statuses: Collection[str]
) -> Issue | None:
    """RETIRED_IN_REFERENCE: the matched asset is marked retired/removed.

    ``retired_statuses`` must be upper case; the status is compared after the
    same trimming/upper-casing used for IDs.
    """
    status = canonical_id(reference_status)
    if not status or status not in retired_statuses:
        return None
    return Issue(
        CheckCode.RETIRED_IN_REFERENCE,
        f"Asset {matched_id} has status {status} in the reference layer.",
        related_id=matched_id,
    )


def check_out_of_position(
    matched_id: str, distance_m: float | None, tolerance_m: float
) -> Issue | None:
    """OUT_OF_POSITION: the point is farther than ``tolerance_m`` from its own asset.

    ``distance_m`` is ``None`` when either side has no valid coordinates, in
    which case the rule cannot be evaluated and nothing is raised (the
    coordinate problem is reported by its own rule).
    """
    if distance_m is None or distance_m <= tolerance_m:
        return None
    return Issue(
        CheckCode.OUT_OF_POSITION,
        f"Point is {_fmt(distance_m)} from asset {matched_id} (tolerance {_fmt(tolerance_m)}).",
        related_id=matched_id,
        distance_m=distance_m,
    )


def find_spatial_duplicates(pairs: Iterable[tuple[int, int]]) -> dict[int, list[int]]:
    """Turn close pairs ``(a, b)`` into a map index -> sorted neighbouring indices."""
    neighbours: dict[int, set[int]] = defaultdict(set)
    for a, b in pairs:
        neighbours[a].add(b)
        neighbours[b].add(a)
    return {i: sorted(js) for i, js in neighbours.items()}


def check_spatial_duplicate(neighbour_indices: Sequence[int], threshold_m: float) -> Issue | None:
    """SPATIAL_DUPLICATE: another survey point lies within ``threshold_m`` (double capture)."""
    if not neighbour_indices:
        return None
    rows = ", ".join(str(i) for i in neighbour_indices)
    return Issue(
        CheckCode.SPATIAL_DUPLICATE,
        f"Survey row(s) {rows} lie within {_fmt(threshold_m)}; possible double capture.",
    )


def buffer_ring_for(distance_m: float | None, rings_m: Sequence[float]) -> float | None:
    """Return the smallest ring that contains ``distance_m``, or ``None`` if beyond all."""
    if distance_m is None:
        return None
    for ring in rings_m:
        if distance_m <= ring:
            return ring
    return None


def check_outside_buffers(
    nearest_id: str | None, nearest_distance_m: float | None, rings_m: Sequence[float]
) -> Issue | None:
    """OUTSIDE_BUFFERS: the nearest reference asset lies beyond the largest ring.

    Not raised when the distance is unknown (invalid coordinates or an empty
    reference layer): there is nothing meaningful to compare.
    """
    if nearest_distance_m is None or nearest_distance_m <= rings_m[-1]:
        return None
    return Issue(
        CheckCode.OUTSIDE_BUFFERS,
        f"Nearest asset {nearest_id} is {_fmt(nearest_distance_m)} away, "
        f"beyond the {_fmt(rings_m[-1])} ring.",
        related_id=nearest_id,
        distance_m=nearest_distance_m,
    )
