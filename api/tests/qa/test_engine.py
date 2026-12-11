"""Known-answer tests for the full engine, built from exact metric offsets."""

import math

import pytest

from app.qa import CheckCode, PointStatus, QASettings, ReferenceAsset, SurveyPoint, run_qa
from tests.helpers import BASE_LAT, BASE_LON, offset_lonlat


def at(dx: float, dy: float) -> tuple[float, float]:
    """Position ``dx`` m east and ``dy`` m north of the base point."""
    return offset_lonlat(BASE_LON, BASE_LAT, dx, dy)


def ref(asset_id: str | None, dx: float, dy: float, status: str = "ACTIVE") -> ReferenceAsset:
    return ReferenceAsset(asset_id, *at(dx, dy), status=status)


def srv(point_id: str | None, dx: float, dy: float) -> SurveyPoint:
    return SurveyPoint(point_id, *at(dx, dy))


# Two poles 200 m apart: far enough that scenarios around one never touch the other.
REFERENCE = [ref("P-1", 0, 0), ref("P-2", 200, 0), ref("P-3", 400, 0, status="Retired")]


def codes(
    points: list[SurveyPoint], reference: list[ReferenceAsset] | None = None
) -> list[set[CheckCode]]:
    report = run_qa(REFERENCE if reference is None else reference, points)
    return [set(r.codes) for r in report.results]


def test_clean_point_is_ok() -> None:
    report = run_qa(REFERENCE, [srv("P-1", 1.0, -1.0)])
    result = report.results[0]
    assert result.status is PointStatus.OK
    assert result.issues == ()
    assert result.matched_id == "P-1"
    assert result.matched_distance_m == pytest.approx(math.sqrt(2), abs=0.01)
    assert result.buffer_ring_m == 30.0


def test_out_of_position_exactly_40m() -> None:
    report = run_qa(REFERENCE, [srv("P-1", 0, 40)], QASettings(tolerance_m=15))
    result = report.results[0]
    assert result.codes == {CheckCode.OUT_OF_POSITION}
    assert result.matched_distance_m == pytest.approx(40.0, abs=0.05)
    assert result.issues[0].distance_m == pytest.approx(40.0, abs=0.05)
    assert result.status is PointStatus.ERROR
    assert result.buffer_ring_m == 50.0  # still inside the outer ring


def test_14m_is_within_tolerance() -> None:
    assert codes([srv("P-1", 14, 0)]) == [set()]


@pytest.mark.parametrize(
    ("lon", "lat"), [(0.0, 0.0), (BASE_LON, 91.0), (math.nan, BASE_LAT), (None, None)]
)
def test_invalid_coordinates_skip_spatial_checks(lon: float | None, lat: float | None) -> None:
    report = run_qa(REFERENCE, [SurveyPoint("P-1", lon, lat)])
    result = report.results[0]
    assert result.codes == {CheckCode.INVALID_COORDINATES}
    assert result.nearest_id is None
    assert result.matched_id == "P-1"  # ID rules still ran
    assert result.matched_distance_m is None


def test_invalid_coordinates_still_report_retired_match() -> None:
    assert codes([SurveyPoint("P-3", None, None)]) == [
        {CheckCode.INVALID_COORDINATES, CheckCode.RETIRED_IN_REFERENCE}
    ]


@pytest.mark.parametrize("raw", [" null ", "N/A", "", None, "-"])
def test_missing_id(raw: str | None) -> None:
    report = run_qa(REFERENCE, [srv(raw, 1, 1)])
    result = report.results[0]
    assert result.codes == {CheckCode.MISSING_ID}
    assert result.normalized_id is None
    assert result.nearest_id == "P-1"  # spatial facts are still computed


def test_duplicate_id_flags_both_points() -> None:
    # Same pole, different visits, 6 m apart: duplicates by ID, not by position.
    assert codes([srv("p-1", 0, 0), srv(" P-1 ", 6, 0)]) == [
        {CheckCode.DUPLICATE_ID},
        {CheckCode.DUPLICATE_ID},
    ]


def test_missing_ids_are_not_duplicates_of_each_other() -> None:
    assert codes([srv("", 0, 0), srv("", 200, 0)]) == [
        {CheckCode.MISSING_ID},
        {CheckCode.MISSING_ID},
    ]


def test_not_in_reference_reports_nearest_asset() -> None:
    report = run_qa(REFERENCE, [srv("P-99", 195, 0)])
    result = report.results[0]
    assert result.codes == {CheckCode.NOT_IN_REFERENCE}
    issue = result.issues[0]
    assert issue.related_id == "P-2"
    assert issue.distance_m == pytest.approx(5.0, abs=0.01)
    assert "P-2" in issue.message
    assert result.matched_id is None


def test_retired_in_reference() -> None:
    assert codes([srv("P-3", 400, 0)]) == [{CheckCode.RETIRED_IN_REFERENCE}]


def test_spatial_duplicate_at_1_5m_flags_both() -> None:
    result = codes([srv("P-1", 0, 0), srv("P-2", 1.5, 0)])
    # The second point carries P-2's ID but sits next to P-1: it is also out of position.
    assert CheckCode.SPATIAL_DUPLICATE in result[0]
    assert CheckCode.SPATIAL_DUPLICATE in result[1]


def test_2_5m_apart_is_not_a_spatial_duplicate() -> None:
    result = codes([srv("P-1", 0, 0), srv("", 2.5, 0)])
    assert CheckCode.SPATIAL_DUPLICATE not in result[0] | result[1]


def test_outside_buffers_at_60m() -> None:
    report = run_qa(REFERENCE, [srv("P-99", 0, 60)])
    result = report.results[0]
    assert result.codes == {CheckCode.NOT_IN_REFERENCE, CheckCode.OUTSIDE_BUFFERS}
    assert result.nearest_distance_m == pytest.approx(60.0, abs=0.05)
    assert result.buffer_ring_m is None


def test_45m_is_inside_outer_ring() -> None:
    report = run_qa(REFERENCE, [srv("", 0, 45)])
    result = report.results[0]
    assert CheckCode.OUTSIDE_BUFFERS not in result.codes
    assert result.buffer_ring_m == 50.0


def test_warning_only_point_has_warning_status() -> None:
    report = run_qa([ref("P-1", 0, 0), ref("P-2", 1.5, 0)], [srv("P-1", 0, 0), srv("P-2", 1.5, 0)])
    assert [r.status for r in report.results] == [PointStatus.WARNING, PointStatus.WARNING]


def test_duplicate_reference_ids_use_nearest_candidate() -> None:
    reference = [ref("P-1", 0, 0), ref("P-1", 100, 0)]
    report = run_qa(reference, [srv("P-1", 98, 0)])
    assert report.results[0].codes == set()
    assert report.results[0].matched_distance_m == pytest.approx(2.0, abs=0.01)


def test_empty_reference_layer() -> None:
    report = run_qa([], [srv("P-1", 0, 0)])
    result = report.results[0]
    assert result.codes == {CheckCode.NOT_IN_REFERENCE}
    assert result.nearest_id is None
    assert report.summary.reference_count == 0


def test_empty_survey() -> None:
    report = run_qa(REFERENCE, [])
    assert report.results == ()
    assert report.summary.total_points == 0
    assert report.summary.by_status == {s: 0 for s in PointStatus}


def test_summary_counts_and_bbox() -> None:
    survey = [srv("P-1", 0, 0), srv("P-1", 0, 40), SurveyPoint("P-2", 0.0, 0.0)]
    report = run_qa(REFERENCE, survey)
    s = report.summary
    assert s.total_points == 3
    assert s.by_status[PointStatus.ERROR] == 3
    assert s.by_code[CheckCode.DUPLICATE_ID] == 2
    assert s.by_code[CheckCode.OUT_OF_POSITION] == 1
    assert s.by_code[CheckCode.INVALID_COORDINATES] == 1
    assert s.epsg == 32617
    assert s.bbox is not None
    min_lon, min_lat, max_lon, max_lat = s.bbox
    assert min_lon == pytest.approx(BASE_LON, abs=1e-9)
    assert max_lon > min_lon and max_lat > min_lat  # (0, 0) was excluded


def test_epsg_override_and_inputs_untouched() -> None:
    survey = [SurveyPoint("P-1", *at(0, 40), attributes={"crew": "A"})]
    before = [(p.point_id, p.lon, p.lat, dict(p.attributes)) for p in survey]
    report = run_qa(REFERENCE, survey, QASettings(epsg=32618))
    assert report.summary.epsg == 32618
    # Forcing the neighbouring zone (4.5 deg from its central meridian) inflates
    # distances by ~0.27 % (40 m reads as ~40.11 m): the reason the engine picks
    # the data's own zone by default.
    distance = report.results[0].matched_distance_m
    assert distance is not None
    assert distance == pytest.approx(40.0, rel=0.005)
    assert distance > 40.05
    assert [(p.point_id, p.lon, p.lat, dict(p.attributes)) for p in survey] == before
    assert report.results[0].attributes == {"crew": "A"}


def test_survey_only_coordinates_choose_zone() -> None:
    report = run_qa([ReferenceAsset("P-1", None, None)], [srv("P-1", 0, 0)])
    assert report.summary.epsg == 32617


def test_no_valid_coordinates_anywhere_uses_default_zone() -> None:
    report = run_qa([ReferenceAsset("P-1", None, None)], [SurveyPoint("P-1", None, None)])
    assert report.summary.epsg == 32617
    assert report.summary.bbox is None


def test_reference_asset_without_id_is_labelled_in_hints() -> None:
    report = run_qa([ref(None, 0, 0)], [srv("P-9", 3, 0)])
    assert report.results[0].nearest_id == "reference row 0"
