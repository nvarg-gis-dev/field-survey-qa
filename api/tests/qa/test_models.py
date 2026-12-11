import dataclasses
import math

import pytest

from app.qa.models import CheckCode, QASettings, Severity, SurveyPoint


def test_default_settings_match_plan() -> None:
    s = QASettings()
    assert s.tolerance_m == 15.0
    assert s.spatial_duplicate_m == 2.0
    assert s.buffer_rings_m == (30.0, 50.0)
    assert s.max_ring_m == 50.0


def test_lookup_sets_are_upper_cased() -> None:
    s = QASettings(retired_statuses=frozenset({" retired "}), placeholder_ids=frozenset({"tbd"}))
    assert s.retired_statuses == {"RETIRED"}
    assert s.placeholder_ids == {"TBD"}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tolerance_m": 0},
        {"tolerance_m": -5},
        {"tolerance_m": math.nan},
        {"spatial_duplicate_m": math.inf},
        {"buffer_rings_m": ()},
        {"buffer_rings_m": (10, 20, 30, 40, 50, 60)},
        {"buffer_rings_m": (50, 30)},
        {"buffer_rings_m": (30, 30)},
        {"buffer_rings_m": (-1, 30)},
    ],
)
def test_invalid_settings_rejected(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        QASettings(**kwargs)  # type: ignore[arg-type]


def test_severity_mapping_covers_every_code() -> None:
    warnings = {CheckCode.SPATIAL_DUPLICATE, CheckCode.OUTSIDE_BUFFERS}
    for code in CheckCode:
        expected = Severity.WARNING if code in warnings else Severity.ERROR
        assert code.severity is expected


def test_attributes_are_read_only_copies() -> None:
    source = {"crew": "A"}
    point = SurveyPoint("P-1", -79.5, 8.9, source)
    with pytest.raises(TypeError):
        point.attributes["crew"] = "B"  # type: ignore[index]
    source["crew"] = "changed"
    assert point.attributes["crew"] == "A"  # snapshot, not a live view
    with pytest.raises(dataclasses.FrozenInstanceError):
        point.lon = 0.0  # type: ignore[misc]
