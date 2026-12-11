"""Generate the synthetic sample dataset (reference poles + field survey).

Why synthetic: the project must never contain employer or customer data, and a
generated dataset has a known answer. Every error injected here is recorded in
``manifest.json`` together with the exact rule codes the QA engine must raise,
so the end-to-end test can assert "found exactly what was planted".

Layout, chosen to keep injected errors from interfering with each other:

* Poles stand along east-west "streets": 40 m apart along a street (a typical
  distribution span) and 140 m between streets, around Panama City.
* Reference positions get +/-3 m uniform jitter; survey captures add Gaussian
  GPS noise (sigma 1.5 m) clipped at 3 sigma per axis, so a clean capture is
  never more than ~6.4 m from its pole (well inside the 15 m tolerance).
* Displacements go north/south, into the empty block between streets, so a
  displaced point never lands near another pole by accident.

All geometry is built in UTM 17N meters (EPSG:32617) and converted to WGS84
once at the end, so planted distances (exactly 1 m, 40 m, 70 m...) are exact.

Usage::

    python scripts/generate_sample.py --seed 42 --n 500 --out api/app/data/sample
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from pyproj import Transformer

UTM_EPSG = 32617
ORIGIN_LONLAT = (-79.535, 8.975)  # south-west corner of the grid, Panama City
POLE_SPACING_M = 40.0
STREET_SPACING_M = 140.0
POLES_PER_STREET = 25
JITTER_M = 3.0
GPS_SIGMA_M = 1.5
COORD_DECIMALS = 7  # ~1 cm at the equator; keeps files small and diff-stable

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "api" / "app" / "data" / "sample"

# How many points of each kind to plant (scaled down for tiny --n values).
INJECTIONS = {
    "retired_surveyed": 5,
    "invalid_coordinates": 4,
    "missing_id": 4,
    "duplicate_id": 3,
    "not_in_reference": 4,
    "out_of_position": 5,
    "double_capture": 3,
    "far_off": 3,
}
RETIRED_SHARE = 0.03
SKIPPED_SHARE = 0.02  # poles the crew never visited; realistic, raises nothing


@dataclass
class Capture:
    """One survey point under construction, in UTM meters (or raw lon/lat)."""

    pole_id: str
    x: float | None
    y: float | None
    expected: set[str] = field(default_factory=set)
    note: str = ""
    raw_lonlat: tuple[Any, Any] | None = None  # set for deliberately bad coordinates


def _gps_noise(rng: np.random.Generator) -> tuple[float, float]:
    limit = 3 * GPS_SIGMA_M
    dx, dy = np.clip(rng.normal(0.0, GPS_SIGMA_M, 2), -limit, limit)
    return float(dx), float(dy)


def build(seed: int, n: int) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Return (reference GeoJSON, survey GeoJSON, manifest) for ``seed`` and ``n`` poles."""
    if n < 60:
        raise ValueError("n must be at least 60 so every error type can be planted")
    rng = np.random.default_rng(seed)
    to_utm = Transformer.from_crs(4326, UTM_EPSG, always_xy=True)
    to_wgs = Transformer.from_crs(UTM_EPSG, 4326, always_xy=True)
    x0, y0 = to_utm.transform(*ORIGIN_LONLAT)

    # --- Reference layer -------------------------------------------------
    ids = [f"PAN-{i + 1:06d}" for i in range(n)]
    street = np.arange(n) // POLES_PER_STREET
    slot = np.arange(n) % POLES_PER_STREET
    ref_x = x0 + slot * POLE_SPACING_M + rng.uniform(-JITTER_M, JITTER_M, n)
    ref_y = y0 + street * STREET_SPACING_M + rng.uniform(-JITTER_M, JITTER_M, n)
    order = rng.permutation(n)
    n_retired = max(INJECTIONS["retired_surveyed"], round(n * RETIRED_SHARE))
    retired = set(order[:n_retired].tolist())
    status = ["RETIRED" if i in retired else "ACTIVE" for i in range(n)]

    # Disjoint pools of active poles for each injection type, so one pole
    # never carries two planted errors.
    active = [int(i) for i in order[n_retired:]]
    pools: dict[str, list[int]] = {}
    cursor = 0
    for kind, count in INJECTIONS.items():
        if kind == "retired_surveyed":
            continue
        pools[kind] = active[cursor : cursor + count]
        cursor += count
    n_skipped = round(n * SKIPPED_SHARE)
    skipped = set(active[cursor : cursor + n_skipped])
    retired_surveyed = set(sorted(retired)[: INJECTIONS["retired_surveyed"]])
    by_kind = {i: kind for kind, members in pools.items() for i in members}

    # --- Survey layer ----------------------------------------------------
    captures: list[Capture] = []
    bad_coords: list[tuple[Any, Any]] = [(0.0, 0.0), (None, None), (-79.5, 95.0), (200.0, 9.0)]
    placeholders = ["", "NULL", "N/A", "-"]
    for i in range(n):
        if i in skipped or (i in retired and i not in retired_surveyed):
            continue
        dx, dy = _gps_noise(rng)
        cap = Capture(ids[i], float(ref_x[i] + dx), float(ref_y[i] + dy))
        injected = by_kind.get(i)
        extra: Capture | None = None
        if i in retired_surveyed:
            cap.expected = {"RETIRED_IN_REFERENCE"}
            cap.note = "retired pole surveyed"
        elif injected == "invalid_coordinates":
            cap.raw_lonlat = bad_coords.pop(0)
            cap.x = cap.y = None
            cap.expected = {"INVALID_COORDINATES"}
            cap.note = f"bad coordinates {cap.raw_lonlat}"
        elif injected == "missing_id":
            cap.pole_id = placeholders.pop(0)
            cap.expected = {"MISSING_ID"}
            cap.note = "placeholder ID"
        elif injected == "duplicate_id":
            # Same pole captured twice on different visits, 6 m apart: far
            # enough not to be a double capture, close enough to stay in
            # tolerance (6 + 6.4 m max noise < 15 m).
            assert cap.x is not None and cap.y is not None
            extra = Capture(cap.pole_id.lower(), cap.x + 6.0, cap.y, {"DUPLICATE_ID"})
            extra.note = "second capture of the same pole, ID typed in lower case"
            cap.expected = {"DUPLICATE_ID"}
        elif injected == "not_in_reference":
            # Unknown ID halfway to the next pole on the street (~20 m from
            # both), so it stays inside the 30 m ring.
            j = i + 1 if slot[i] < POLES_PER_STREET - 1 and i + 1 < n else i - 1
            cap.pole_id = f"PAN-9{i + 1:05d}"
            cap.x = float((ref_x[i] + ref_x[j]) / 2 + dx)
            cap.y = float((ref_y[i] + ref_y[j]) / 2 + dy)
            cap.expected = {"NOT_IN_REFERENCE"}
            cap.note = "ID not in inventory"
        elif injected == "out_of_position":
            # 40 m into the block: own pole stays the nearest asset (< 50 m).
            assert cap.y is not None
            cap.y += 40.0 if street[i] % 2 == 0 else -40.0
            cap.expected = {"OUT_OF_POSITION"}
            cap.note = "displaced 40 m"
        elif injected == "far_off":
            # 70 m into the block: every asset is beyond the 50 m ring
            # (next street is 70 m away too).
            assert cap.y is not None
            cap.y += 70.0 if street[i] % 2 == 0 else -70.0
            cap.expected = {"OUT_OF_POSITION", "OUTSIDE_BUFFERS"}
            cap.note = "displaced 70 m"
        elif injected == "double_capture":
            # Same pole stored twice by a double tap, exactly 1 m apart.
            assert cap.x is not None and cap.y is not None
            extra = Capture(cap.pole_id, cap.x + 1.0, cap.y)
            extra.note = "double capture"
            cap.expected = extra.expected = {"SPATIAL_DUPLICATE", "DUPLICATE_ID"}
        captures.append(cap)
        if extra is not None:
            captures.append(extra)

    # --- Serialize -------------------------------------------------------
    def lonlat(x: float, y: float) -> list[float]:
        lon, lat = to_wgs.transform(x, y)
        return [round(float(lon), COORD_DECIMALS), round(float(lat), COORD_DECIMALS)]

    materials = ["wood", "concrete", "steel"]
    ref_features = []
    for i in range(n):
        ref_features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": lonlat(ref_x[i], ref_y[i])},
                "properties": {
                    "pole_id": ids[i],
                    "status": status[i],
                    "material": materials[int(rng.integers(0, 3))],
                    "height_m": int(rng.choice([9, 11, 12, 14])),
                    "installed_year": int(rng.integers(1985, 2024)),
                },
            }
        )

    survey_features = []
    expected: dict[str, list[int]] = {}
    for idx, cap in enumerate(captures):
        if cap.raw_lonlat is not None:
            lon_raw, lat_raw = cap.raw_lonlat
            geometry = (
                None if lon_raw is None else {"type": "Point", "coordinates": [lon_raw, lat_raw]}
            )
        else:
            assert cap.x is not None and cap.y is not None
            geometry = {"type": "Point", "coordinates": lonlat(cap.x, cap.y)}
        survey_features.append(
            {
                "type": "Feature",
                "geometry": geometry,
                "properties": {
                    "pole_id": cap.pole_id,
                    "crew": f"CREW-{int(rng.integers(1, 5))}",
                    "captured_on": f"2026-{int(rng.integers(1, 12)):02d}-"
                    f"{int(rng.integers(1, 28)):02d}",
                },
            }
        )
        for code in cap.expected:
            expected.setdefault(code, []).append(idx)

    reference = {"type": "FeatureCollection", "features": ref_features}
    survey = {"type": "FeatureCollection", "features": survey_features}
    manifest = {
        "seed": seed,
        "n_reference": n,
        "n_survey": len(captures),
        "crs_for_distances": f"EPSG:{UTM_EPSG}",
        "id_field": "pole_id",
        "status_field": "status",
        "expected": {code: expected[code] for code in sorted(expected)},
        "notes": {str(i): c.note for i, c in enumerate(captures) if c.note},
        "license": "Synthetic data generated by scripts/generate_sample.py (MIT).",
    }
    return reference, survey, manifest


def _dump(obj: dict[str, Any]) -> str:
    # Fixed formatting so the same seed always yields byte-identical files.
    return json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False) + "\n"


def write(out: Path, seed: int, n: int) -> dict[str, Path]:
    """Generate and write the three sample files; return their paths."""
    reference, survey, manifest = build(seed, n)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "reference": out / "reference.geojson",
        "survey": out / "survey.geojson",
        "manifest": out / "manifest.json",
    }
    for key, obj in (("reference", reference), ("survey", survey), ("manifest", manifest)):
        paths[key].write_text(_dump(obj), encoding="utf-8", newline="\n")
    return paths


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n", type=int, default=500, help="number of reference poles")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    if not 60 <= args.n <= 50_000:
        parser.error("--n must be between 60 and 50000")
    paths = write(args.out, args.seed, args.n)
    for key, path in paths.items():
        print(f"{key:>9}: {path}")


if __name__ == "__main__":
    main()
