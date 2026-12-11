"""Unit tests for each rule function, using literal facts (no geometry)."""

import pytest

from app.qa import checks
from app.qa.models import DEFAULT_PLACEHOLDER_IDS, DEFAULT_RETIRED_STATUSES, CheckCode, Severity

RINGS = (30.0, 50.0)


def test_invalid_coordinates() -> None:
    issue = checks.check_invalid_coordinates(0.0, 0.0)
    assert issue is not None
    assert issue.code is CheckCode.INVALID_COORDINATES
    assert issue.severity is Severity.ERROR
    assert checks.check_invalid_coordinates(-79.52, 8.98) is None


@pytest.mark.parametrize("raw", ["", " null ", "N/A", "-", None])
def test_missing_id(raw: object) -> None:
    issue = checks.check_missing_id(raw, DEFAULT_PLACEHOLDER_IDS)
    assert issue is not None
    assert issue.code is CheckCode.MISSING_ID


def test_missing_id_passes_real_id() -> None:
    assert checks.check_missing_id("PAN-1", DEFAULT_PLACEHOLDER_IDS) is None


def test_find_duplicate_ids() -> None:
    dups = checks.find_duplicate_ids(["P-1", "P-2", None, "P-1", None, "P-1"])
    assert dups == {0: [3, 5], 3: [0, 5], 5: [0, 3]}  # None is never a duplicate


def test_duplicate_id_issue() -> None:
    issue = checks.check_duplicate_id("P-1", [3, 5])
    assert issue is not None
    assert issue.code is CheckCode.DUPLICATE_ID
    assert "3, 5" in issue.message
    assert checks.check_duplicate_id("P-1", []) is None


def test_not_in_reference_with_hint() -> None:
    issue = checks.check_not_in_reference("P-9", False, "P-1", 3.2)
    assert issue is not None
    assert issue.code is CheckCode.NOT_IN_REFERENCE
    assert issue.related_id == "P-1"
    assert "P-1 at 3.2 m" in issue.message


def test_not_in_reference_without_hint() -> None:
    issue = checks.check_not_in_reference("P-9", False, None, None)
    assert issue is not None
    assert "Nearest" not in issue.message
    assert checks.check_not_in_reference("P-1", True, "P-1", 0.5) is None


@pytest.mark.parametrize("status", ["RETIRED", " retired ", "Removed", "ABANDONED", "inactive"])
def test_retired(status: str) -> None:
    issue = checks.check_retired("P-1", status, DEFAULT_RETIRED_STATUSES)
    assert issue is not None
    assert issue.code is CheckCode.RETIRED_IN_REFERENCE


@pytest.mark.parametrize("status", ["ACTIVE", "", None, "PLANNED"])
def test_not_retired(status: object) -> None:
    assert checks.check_retired("P-1", status, DEFAULT_RETIRED_STATUSES) is None


def test_out_of_position_known_answer() -> None:
    issue = checks.check_out_of_position("P-1", 40.0, 15.0)
    assert issue is not None
    assert issue.code is CheckCode.OUT_OF_POSITION
    assert issue.distance_m == 40.0
    assert "40.0 m" in issue.message


@pytest.mark.parametrize("distance", [0.0, 14.0, 15.0, None])
def test_within_tolerance(distance: float | None) -> None:
    # Exactly at the tolerance is still acceptable ("> tolerance" is the rule).
    assert checks.check_out_of_position("P-1", distance, 15.0) is None


def test_find_spatial_duplicates() -> None:
    assert checks.find_spatial_duplicates([(0, 4), (4, 7)]) == {0: [4], 4: [0, 7], 7: [4]}
    assert checks.find_spatial_duplicates([]) == {}


def test_spatial_duplicate_issue() -> None:
    issue = checks.check_spatial_duplicate([4], 2.0)
    assert issue is not None
    assert issue.code is CheckCode.SPATIAL_DUPLICATE
    assert issue.severity is Severity.WARNING
    assert checks.check_spatial_duplicate([], 2.0) is None


@pytest.mark.parametrize(
    ("distance", "ring"),
    [(0.0, 30.0), (30.0, 30.0), (30.1, 50.0), (50.0, 50.0), (50.1, None), (None, None)],
)
def test_buffer_ring_for(distance: float | None, ring: float | None) -> None:
    assert checks.buffer_ring_for(distance, RINGS) == ring


def test_outside_buffers() -> None:
    issue = checks.check_outside_buffers("P-1", 60.0, RINGS)
    assert issue is not None
    assert issue.code is CheckCode.OUTSIDE_BUFFERS
    assert issue.severity is Severity.WARNING
    assert checks.check_outside_buffers("P-1", 45.0, RINGS) is None
    assert checks.check_outside_buffers(None, None, RINGS) is None
