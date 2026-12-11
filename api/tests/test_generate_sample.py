"""End-to-end: the engine must find exactly the errors the generator planted."""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from app.qa import PointStatus, ReferenceAsset, SurveyPoint, run_qa

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "generate_sample.py"


@pytest.fixture(scope="module")
def generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location("generate_sample", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["generate_sample"] = module
    spec.loader.exec_module(module)
    return module


def _coords(feature: dict[str, Any]) -> tuple[Any, Any]:
    geometry = feature["geometry"]
    if geometry is None:
        return None, None
    lon, lat = geometry["coordinates"]
    return lon, lat


def to_reference(fc: dict[str, Any]) -> list[ReferenceAsset]:
    return [
        ReferenceAsset(f["properties"]["pole_id"], *_coords(f), status=f["properties"]["status"])
        for f in fc["features"]
    ]


def to_survey(fc: dict[str, Any]) -> list[SurveyPoint]:
    return [
        SurveyPoint(f["properties"]["pole_id"], *_coords(f), attributes=f["properties"])
        for f in fc["features"]
    ]


@pytest.mark.parametrize("seed", [42, 7, 2026])
def test_engine_finds_exactly_the_planted_errors(generator: ModuleType, seed: int) -> None:
    reference, survey, manifest = generator.build(seed, 500)
    report = run_qa(to_reference(reference), to_survey(survey))

    found: dict[str, list[int]] = {}
    for result in report.results:
        for code in result.codes:
            found.setdefault(code.value, []).append(result.index)
    assert {k: sorted(v) for k, v in found.items()} == manifest["expected"]

    flagged = {i for indices in manifest["expected"].values() for i in indices}
    ok = [r.index for r in report.results if r.status is PointStatus.OK]
    assert len(ok) == len(report.results) - len(flagged)
    assert report.summary.epsg == 32617


def test_every_check_is_planted(generator: ModuleType) -> None:
    from app.qa import CheckCode

    _, _, manifest = generator.build(42, 500)
    assert set(manifest["expected"]) == {c.value for c in CheckCode}


def test_output_is_reproducible(generator: ModuleType, tmp_path: Path) -> None:
    first = generator.write(tmp_path / "a", 42, 120)
    second = generator.write(tmp_path / "b", 42, 120)
    for key in first:
        assert first[key].read_bytes() == second[key].read_bytes()
    manifest = json.loads(first["manifest"].read_text(encoding="utf-8"))
    assert manifest["seed"] == 42
    assert manifest["n_reference"] == 120


def test_different_seeds_differ(generator: ModuleType) -> None:
    assert generator.build(1, 100)[0] != generator.build(2, 100)[0]


def test_too_small_n_rejected(generator: ModuleType) -> None:
    with pytest.raises(ValueError, match="at least 60"):
        generator.build(42, 10)


def test_cli_writes_files(generator: ModuleType, tmp_path: Path) -> None:
    generator.main(["--seed", "3", "--n", "80", "--out", str(tmp_path)])
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "manifest.json",
        "reference.geojson",
        "survey.geojson",
    ]
