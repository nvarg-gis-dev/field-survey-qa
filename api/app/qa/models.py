"""Data model for the QA engine.

These plain, frozen dataclasses are the engine's whole vocabulary. They have no
dependency on file formats, HTTP or databases, which keeps the engine pure and
easy to test: parsers (Stage 2) convert uploads *into* these types, and the
API layer converts results *out of* them. Freezing the objects guarantees the
engine never mutates the caller's data, which is one of the product rules
("original attributes are never modified").
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any

#: Upper bound on buffer rings. More rings add nothing for QA and would let a
#: client make the response arbitrarily large.
MAX_BUFFER_RINGS = 5

DEFAULT_RETIRED_STATUSES: frozenset[str] = frozenset(
    {"RETIRED", "REMOVED", "ABANDONED", "INACTIVE"}
)
DEFAULT_PLACEHOLDER_IDS: frozenset[str] = frozenset({"", "NULL", "NONE", "N/A", "NA", "-", "?"})

_EMPTY_ATTRIBUTES: Mapping[str, Any] = MappingProxyType({})


class Severity(StrEnum):
    """How serious a single issue is."""

    ERROR = "error"
    WARNING = "warning"


class PointStatus(StrEnum):
    """Overall verdict for one survey point: the worst severity among its issues."""

    OK = "ok"
    WARNING = "warning"
    ERROR = "error"


class CheckCode(StrEnum):
    """Every rule the engine evaluates, as listed in PLAN.md section 2."""

    INVALID_COORDINATES = "INVALID_COORDINATES"
    MISSING_ID = "MISSING_ID"
    DUPLICATE_ID = "DUPLICATE_ID"
    NOT_IN_REFERENCE = "NOT_IN_REFERENCE"
    RETIRED_IN_REFERENCE = "RETIRED_IN_REFERENCE"
    OUT_OF_POSITION = "OUT_OF_POSITION"
    SPATIAL_DUPLICATE = "SPATIAL_DUPLICATE"
    OUTSIDE_BUFFERS = "OUTSIDE_BUFFERS"

    @property
    def severity(self) -> Severity:
        """Severity is fixed per rule so reports are consistent across runs."""
        return _SEVERITY_BY_CODE[self]


_SEVERITY_BY_CODE: dict[CheckCode, Severity] = {
    CheckCode.INVALID_COORDINATES: Severity.ERROR,
    CheckCode.MISSING_ID: Severity.ERROR,
    CheckCode.DUPLICATE_ID: Severity.ERROR,
    CheckCode.NOT_IN_REFERENCE: Severity.ERROR,
    CheckCode.RETIRED_IN_REFERENCE: Severity.ERROR,
    CheckCode.OUT_OF_POSITION: Severity.ERROR,
    CheckCode.SPATIAL_DUPLICATE: Severity.WARNING,
    CheckCode.OUTSIDE_BUFFERS: Severity.WARNING,
}


def _freeze(attributes: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return a read-only view so downstream code cannot alter source attributes."""
    if isinstance(attributes, MappingProxyType):
        return attributes
    return MappingProxyType(dict(attributes))


@dataclass(frozen=True, slots=True)
class ReferenceAsset:
    """One asset from the official inventory (the "truth" layer).

    Coordinates are WGS84 longitude/latitude in degrees. They are typed as
    optional because real inventories contain blanks; such assets are kept for
    ID matching but excluded from spatial queries.
    """

    asset_id: str | None
    lon: float | None
    lat: float | None
    status: str | None = None
    attributes: Mapping[str, Any] = field(default=_EMPTY_ATTRIBUTES)

    def __post_init__(self) -> None:
        """Freeze attributes so the engine cannot mutate caller data."""
        object.__setattr__(self, "attributes", _freeze(self.attributes))


@dataclass(frozen=True, slots=True)
class SurveyPoint:
    """One point captured in the field, in WGS84 longitude/latitude degrees."""

    point_id: str | None
    lon: float | None
    lat: float | None
    attributes: Mapping[str, Any] = field(default=_EMPTY_ATTRIBUTES)

    def __post_init__(self) -> None:
        """Freeze attributes so the engine cannot mutate caller data."""
        object.__setattr__(self, "attributes", _freeze(self.attributes))


def _positive(name: str, value: float) -> None:
    if not (isinstance(value, int | float) and math.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be a positive, finite number of meters")


@dataclass(frozen=True, slots=True)
class QASettings:
    """User-tunable thresholds.

    Validation lives here (not only at the API boundary) so the engine is safe
    to call directly from scripts and tests. The API adds Pydantic validation
    on top in Stage 2.

    Attributes:
        tolerance_m: max distance between a survey point and the reference
            asset with the same ID before it is ``OUT_OF_POSITION``.
        spatial_duplicate_m: two survey points closer than this are treated as
            a double capture.
        buffer_rings_m: increasing distances used to classify how far a point
            is from the nearest asset; beyond the last ring is
            ``OUTSIDE_BUFFERS``.
        retired_statuses: reference status values that mean "no longer in
            service" (compared case-insensitively).
        placeholder_ids: values that count as "no ID" (compared
            case-insensitively after trimming).
        epsg: force a projected CRS for distance math; ``None`` picks the UTM
            zone automatically from the data.

    """

    tolerance_m: float = 15.0
    spatial_duplicate_m: float = 2.0
    buffer_rings_m: tuple[float, ...] = (30.0, 50.0)
    retired_statuses: frozenset[str] = DEFAULT_RETIRED_STATUSES
    placeholder_ids: frozenset[str] = DEFAULT_PLACEHOLDER_IDS
    epsg: int | None = None

    def __post_init__(self) -> None:
        """Reject nonsensical thresholds and normalize lookup sets to upper case."""
        _positive("tolerance_m", self.tolerance_m)
        _positive("spatial_duplicate_m", self.spatial_duplicate_m)
        rings = tuple(self.buffer_rings_m)
        if not 1 <= len(rings) <= MAX_BUFFER_RINGS:
            raise ValueError(f"buffer_rings_m must contain 1 to {MAX_BUFFER_RINGS} distances")
        for ring in rings:
            _positive("buffer_rings_m", ring)
        if any(b <= a for a, b in itertools.pairwise(rings)):
            raise ValueError("buffer_rings_m must be strictly increasing")
        object.__setattr__(self, "buffer_rings_m", rings)
        object.__setattr__(
            self, "retired_statuses", frozenset(s.strip().upper() for s in self.retired_statuses)
        )
        object.__setattr__(
            self, "placeholder_ids", frozenset(p.strip().upper() for p in self.placeholder_ids)
        )

    @property
    def max_ring_m(self) -> float:
        """Largest buffer ring; the ``OUTSIDE_BUFFERS`` threshold."""
        return self.buffer_rings_m[-1]


@dataclass(frozen=True, slots=True)
class Issue:
    """One rule violation on one survey point.

    ``related_id`` and ``distance_m`` give the reviewer the evidence: the asset
    the point was compared with and how far away it is.
    """

    code: CheckCode
    message: str
    related_id: str | None = None
    distance_m: float | None = None

    @property
    def severity(self) -> Severity:
        """Severity derived from the rule, never set ad hoc."""
        return self.code.severity


@dataclass(frozen=True, slots=True)
class PointResult:
    """The engine's verdict for one survey point, in input order.

    Attributes:
        index: position of the point in the survey input.
        point_id: the ID exactly as supplied.
        normalized_id: the ID used for matching, or ``None`` if missing.
        matched_id: reference asset with the same ID (if any).
        matched_distance_m: distance to that asset; ``None`` if either side
            lacks valid coordinates.
        nearest_id / nearest_distance_m: closest reference asset regardless of
            ID; used for hints and for buffer classification.
        buffer_ring_m: smallest ring containing the nearest asset, or ``None``
            if it lies beyond every ring (or cannot be computed).

    """

    index: int
    point_id: str | None
    normalized_id: str | None
    lon: float | None
    lat: float | None
    status: PointStatus
    issues: tuple[Issue, ...]
    matched_id: str | None
    matched_distance_m: float | None
    nearest_id: str | None
    nearest_distance_m: float | None
    buffer_ring_m: float | None
    attributes: Mapping[str, Any]

    @property
    def codes(self) -> frozenset[CheckCode]:
        """Set of rule codes raised on this point."""
        return frozenset(issue.code for issue in self.issues)


@dataclass(frozen=True, slots=True)
class QASummary:
    """Aggregate figures for a run. This is all that Stage 3 persists.

    ``bbox`` is ``(min_lon, min_lat, max_lon, max_lat)`` over all valid points
    of both layers, or ``None`` when no point has valid coordinates.
    """

    total_points: int
    reference_count: int
    by_status: Mapping[PointStatus, int]
    by_code: Mapping[CheckCode, int]
    bbox: tuple[float, float, float, float] | None
    epsg: int


@dataclass(frozen=True, slots=True)
class QAReport:
    """Full output of :func:`app.qa.engine.run_qa`."""

    results: tuple[PointResult, ...]
    summary: QASummary
    settings: QASettings
