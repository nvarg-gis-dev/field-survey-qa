import pytest

from app.qa.ids import canonical_id, is_placeholder_id, normalize_id


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("p-1", "P-1"),
        ("  P-1 ", "P-1"),
        ("pan\t 000123", "PAN 000123"),
        (1234, "1234"),
        (1234.0, "1234"),  # spreadsheet artefact
        (12.5, "12.5"),
        (None, ""),
    ],
)
def test_canonical_id(raw: object, expected: str) -> None:
    assert canonical_id(raw) == expected


def test_leading_zeros_are_kept() -> None:
    # P-012 and P-12 may be different assets; never merge them silently.
    assert normalize_id("P-012") != normalize_id("P-12")


@pytest.mark.parametrize("raw", ["", "   ", None, "null", " NULL ", "N/A", "n/a", "-", "none", "?"])
def test_placeholders(raw: object) -> None:
    assert is_placeholder_id(raw)
    assert normalize_id(raw) is None


def test_real_id_is_not_placeholder() -> None:
    assert not is_placeholder_id("PAN-000001")
    assert normalize_id(" pan-000001 ") == "PAN-000001"


def test_custom_placeholders() -> None:
    assert normalize_id("UNKNOWN", {"UNKNOWN"}) is None
    assert normalize_id("N/A", {"UNKNOWN"}) == "N/A"
